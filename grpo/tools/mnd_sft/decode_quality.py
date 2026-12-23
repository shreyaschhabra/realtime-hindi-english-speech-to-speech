"""Independent dev-real decoding against both frozen reference populations."""
import argparse
import csv
import json
import math
from pathlib import Path
import torch
from .runtime import load, identities, digest, user_codes
from .launch import wait_for_card
from .gate_policy import completed
from .evaluate import heldout_ids, generate, generation_metrics
from .adapters import load as load_adapter
from .quality import measurements,screen
from .safety import atomic_json, team_disk_guard, disk_guard, memory_guard


def references(paths, ids):
    if len(paths)!=2 or len({p.resolve() for p in paths})!=2: raise ValueError('both independent reference files required')
    result=[]
    for path in paths:
        indexed={}
        for line in path.read_text().splitlines():
            row=json.loads(line);clip=row['clip_id']
            if clip in indexed: raise ValueError('duplicate reference ID')
            indexed[clip]=row['en_sents']
        subset={i:indexed[i] for i in ids}
        for values in subset.values():
            if not isinstance(values,list) or not values or any(not isinstance(v,str) or not v.strip() for v in values):
                raise ValueError('missing reference sentences')
        result.append(subset)
    return result


def validate_inputs(root,ids_path,reference_paths):
    ids=heldout_ids(ids_path,root/'splits/split_v1.tsv')
    frozen=list(csv.DictReader((root/'splits/codex_dev_real_v1.tsv').open(),delimiter='\t'))
    if len(ids)!=401 or set(ids)!={r['clip_id'] for r in frozen} or len(frozen)!=401:
        raise ValueError('exact frozen dev-real401 required')
    refs=references(reference_paths,ids)
    manifest={json.loads(line)['id']:json.loads(line) for line in (root/'data200/manifest.jsonl').read_text().splitlines()}
    groups={r['clip_id']:r['group_id'] for r in csv.DictReader((root/'splits/split_v1.tsv').open(),delimiter='\t')}
    for clip in ids:
        row=manifest[clip]
        if not math.isfinite(row['duration']) or row['duration']<=0 or not (root/'data200'/row['audio']).is_file():
            raise ValueError('missing/invalid dev-real audio')
    return ids,refs,manifest,groups


def verify_gate(path, training_source):
    gate=json.loads(path.read_text());completed(gate)
    old=training_source/'tools/mnd_sft'
    sources={p.name:digest(p) for p in old.glob('*.py')}
    if not sources or sources!=gate.get('source_hashes'):
        raise ValueError('original training-source gate hashes differ')
    current=Path(__file__).parent
    for name,value in sources.items():
        if name=='quality.py' or name.startswith('test_'): continue
        if not (current/name).is_file() or digest(current/name)!=value:
            raise ValueError('decode dependency differs from pinned gate: '+name)
    return gate


def verify_adapter(saved,a,gate,identity):
    meta=saved.get('metadata',{})
    if saved.get('format')!='mnd-temporal-lora-v1' or meta.get('identities')!=identity:
        raise ValueError('adapter checkpoint identity differs')
    if meta.get('shuffled_targets') is not False or meta.get('list_sha256')!=digest(a.training_ids):
        raise ValueError('matched optimizer population identity differs')
    if meta.get('gate_sha256')!=digest(a.gate) or meta.get('source_sha256')!=gate['source_hashes']:
        raise ValueError('adapter gate/source identity differs')
    if meta.get('split_sha256')!=digest(a.root/'splits/split_v1.tsv'):
        raise ValueError('adapter split identity differs')
    if meta.get('schedule')!=a.schedule or meta.get('audio_input')!=a.audio_input:
        raise ValueError('adapter decode convention differs')
    from .train import assert_locked_train
    assert_locked_train(a.training_ids.read_text().splitlines(),a.root/'splits/split_v1.tsv')


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ('root','gate','ids','out','adapter','training-source','training-ids'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--references',type=Path,nargs=2,required=True)
    p.add_argument('--schedule',default='r11a');p.add_argument('--audio-input',default='silence',choices=['silence','cached'])
    p.add_argument('--claim-gib',type=float,required=True);p.add_argument('--seed',type=int,default=1773)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if a.out.exists() or a.out.with_suffix('.progress.json').exists(): raise ValueError('quality output exists; preserve partial output')
    gate=verify_gate(a.gate,a.training_source);identity=identities(a.root)
    if gate['identities']!=identity: raise ValueError('gate identity differs')
    ids,refs,manifest,groups=validate_inputs(a.root,a.ids,a.references)
    saved=torch.load(a.adapter,map_location='cpu',weights_only=True)
    verify_adapter(saved,a,gate,identity)
    disk=team_disk_guard(a.root.parent)
    if not a.execute:
        print(json.dumps({'status':'CPU_INPUTS_PASS','rows':len(ids),'disk':disk}));return
    wait_for_card(a.claim_gib)
    ci,mimi,lm,tok,conditions=load(a.root,'cuda')
    result={'status':'running','scope':'independent-dev-real-401-two-reference',
            'denominator':401,'ids_sha256':digest(a.ids),'identities':identity,
            'references_sha256':{str(x):digest(x) for x in a.references},
            'gate_sha256':digest(a.gate),'source_sha256':{p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
            'training_source':str(a.training_source),'gate_precision':'float32','decode_precision':'bfloat16','arms':[]}
    for path in (None,a.adapter):
        if path: load_adapter(lm,path,identities=identity,schedule=a.schedule,audio_input=a.audio_input)
        arm={'adapter':str(path) if path else 'BASE','adapter_sha256':digest(path) if path else None,'rows':[]}
        team_disk_guard(a.root.parent)
        for clip in ids:
            disk_guard(a.out.parent);memory_guard(lm.device,a.claim_gib)
            duration=manifest[clip]['duration'];warm=max(lm.delays)
            with torch.no_grad():
                user=user_codes(mimi,a.root/'data200'/manifest[clip]['audio'],math.ceil((duration+10)*12.5),warm,lm.device)
                torch.manual_seed(a.seed)
                tokens=generate(lm,ci,conditions,user,tok.pad_id())
            row=generation_metrics(tokens,tok.pad_id(),tok.eos_id(),tok.decode,duration=duration,warm=warm,delay=lm.delays[0])
            row.update(measurements(row['text'],[ref[clip] for ref in refs]))
            row['per_reference']=[measurements(row['text'],[ref[clip]]) for ref in refs]
            arm['rows'].append({'clip_id':clip,'group_id':groups[clip],**row})
            atomic_json(a.out.with_suffix('.progress.json'),{**result,'active_arm':arm})
        result['arms'].append(arm)
    result['quality_screen']=screen(*[{r['clip_id']:r for r in arm['rows']} for arm in result['arms']])
    result['quality_screen_by_reference']={str(path):screen(*[{r['clip_id']:{**r,**r['per_reference'][index]} for r in arm['rows']} for arm in result['arms']]) for index,path in enumerate(a.references)}
    result['status']='complete';atomic_json(a.out,result)


if __name__=='__main__': main()
