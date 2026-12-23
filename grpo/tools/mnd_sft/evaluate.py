"""Same-population base/adapter teacher loss and greedy PAD-2 evaluation.

Explicit invocation only. All inputs must be dev-real and group-disjoint from
locked train; targets are required for every ID, never silently dropped.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import torch
from .runtime import load, identities, digest, user_codes
from .train import PreparedRows
from .trainer import row_loss
from .populations import heldout_train, adapter_population_identity
from .adapters import load as load_adapter
from .launch import check_gate
from .replay import Eager
from .safety import atomic_json, memory_guard, disk_guard
from .quality import sentences,measurements


def heldout_ids(path, split):
    ids=path.read_text().splitlines()
    if not ids or len(ids)!=len(set(ids)):
        raise ValueError('nonempty unique evaluation IDs required')
    with split.open() as stream:
        rows=list(csv.DictReader(stream,delimiter='\t'))
    indexed={r['clip_id']:r for r in rows}
    if len(indexed)!=len(rows): raise ValueError('duplicate split IDs')
    train_groups={r['group_id'] for r in rows if r['side']=='train'}
    for clip in ids:
        row=indexed.get(clip,{})
        if row.get('side')!='dev' or row.get('corpus') not in {'indicvoices','vaani_transcribed'} or not row.get('group_id') or row['group_id'] in train_groups:
            raise ValueError('evaluation ID not group-safe dev-real: '+clip)
    return ids


def generation_metrics(tokens,pad,eos,decode,*,duration,warm,delay):
    # Raw-clock times are converted by removing warmup and text delay.
    first_end=next((i for i,t in enumerate(tokens) if t==eos),None)
    stop=len(tokens) if first_end is None else first_end
    content=[(i,t) for i,t in enumerate(tokens[:stop]) if t>pad and t!=eos]
    text=decode([t for _,t in content])
    clock=lambda frame:(frame-warm-delay)/12.5-duration
    return {'text':text,'word_count':len(text.split()),'empty':not bool(text.strip()),
            'no_end':first_end is None,'ending_marker_count':tokens.count(eos),
            'end_minus_input_end_s':None if first_end is None else clock(first_end),
            'first_content_minus_input_end_s':None if not content else clock(content[0][0]),
            'last_content_minus_input_end_s':None if not content else clock(content[-1][0])}


@torch.no_grad()
def generate(lm,ci,conditions,user,pad):
    from moshi.models import LMGen
    import moshi.models.lm as module
    original=module.CUDAGraphed
    values=[]
    def hook(logits): logits[...,pad]-=2.
    try:
        module.CUDAGraphed=Eager
        settings=dict(ci.lm_gen_config)
        settings.update(use_sampling=False,cfg_coef=1,on_text_logits_hook=hook,
                        on_text_hook=lambda x:values.append(int(x.item())))
        gen=LMGen(lm,condition_tensors=conditions,**settings)
        with gen.streaming(1):
            for s in range(user.shape[-1]): gen.step(user[...,s:s+1])
        return values
    finally:
        module.CUDAGraphed=original


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ('root','gate','ids','targets','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--adapter',type=Path,action='append',default=[])
    p.add_argument('--schedule',default='fast')
    p.add_argument('--population',choices=['dev-real','heldout-train'],default='dev-real')
    p.add_argument('--training-ids',type=Path,action='append',default=[],help='all optimizer populations, including smoke and control donors')
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,default=1773)
    p.add_argument('--claim-gib',type=float,required=True)
    p.add_argument('--audio-input',choices=['silence','cached'],default='silence')
    p.add_argument('--cache',type=Path)
    a=p.parse_args()
    if a.audio_input=='cached' and a.cache is None: p.error('cached mode needs --cache')
    if a.out.exists(): raise ValueError('evaluation output already exists')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    gate=check_gate(a.gate)
    ids=(heldout_train(a.ids,a.training_ids,a.root/'splits/split_v1.tsv') if a.population=='heldout-train'
         else heldout_ids(a.ids,a.root/'splits/split_v1.tsv'))
    with (a.root/'splits/split_v1.tsv').open() as stream:
        groups={r['clip_id']:r['group_id'] for r in csv.DictReader(stream,delimiter='\t')}
    identity=identities(a.root)
    if gate.get('identities')!=identity: raise ValueError('gate checkpoint identity differs')
    def read(path):
        result={}
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if r['id'] in ids:
                if r['id'] in result: raise ValueError('duplicate input ID')
                result[r['id']]=r
        if set(result)!=set(ids): raise ValueError('missing evaluation inputs: '+str(path))
        return result
    golden=read(a.targets);manifest=read(a.root/'data200/manifest.jsonl')
    ci,mimi,lm,tok,conditions=load(a.root,a.device)
    memory_guard(lm.device,a.claim_gib)
    profile=gate['eos_profiles'][0]
    if profile['eos_id']!=tok.eos_id(): raise ValueError('EOS identity differs')
    rows=PreparedRows(ids,golden,manifest,a.root,mimi,lm,tok,profile,a.audio_input,a.cache,a.schedule)
    rows.cache_identities=identity
    result={'status':'running','identities':identity,'ids_sha256':digest(a.ids),
            'targets_sha256':digest(a.targets),'schedule':a.schedule,'audio_input':a.audio_input,
            'seed':a.seed,'denominator':len(ids),'population':a.population,
            'training_population_sha256':{str(p):digest(p) for p in a.training_ids},'arms':[]}
    for path in [None]+a.adapter:
        if path is not None:
            saved=torch.load(path,map_location='cpu',weights_only=True)
            meta=saved.get('metadata',{})
            if saved.get('format')!='mnd-temporal-lora-v1' or meta.get('identities')!=identity:
                raise ValueError('adapter identity differs')
            if meta.get('schedule')!=a.schedule or meta.get('audio_input')!=a.audio_input:
                raise ValueError('adapter evaluation convention differs')
            if a.population=='heldout-train':
                adapter_population_identity(meta,result['training_population_sha256'].values(),digest(a.ids))
            load_adapter(lm,path,identities=identity,schedule=a.schedule,audio_input=a.audio_input)
        arm={'adapter':str(path) if path else 'BASE','adapter_sha256':digest(path) if path else None,'rows':[]}
        for i,clip in enumerate(ids):
            memory_guard(lm.device,a.claim_gib)
            with torch.no_grad():
                loss,stats=row_loss(lm,rows[i],conditions,pad=tok.pad_id(),report=True)
                if not torch.isfinite(loss): raise ValueError('nonfinite eval loss')
                duration=manifest[clip]['duration'];warm=max(lm.delays)
                user=user_codes(mimi,a.root/'data200'/manifest[clip]['audio'],math.ceil((duration+10)*12.5),warm,lm.device)
                torch.manual_seed(a.seed)
                memory_guard(lm.device,a.claim_gib)
                tokens=generate(lm,ci,conditions,user,tok.pad_id())
                memory_guard(lm.device,a.claim_gib)
            metrics=generation_metrics(tokens,tok.pad_id(),tok.eos_id(),tok.decode,duration=duration,warm=warm,delay=lm.delays[0])
            metrics.update(measurements(metrics['text'],[sentences(golden[clip],a.schedule)]))
            disk_guard(a.out.parent)
            arm['rows'].append({'clip_id':clip,'group_id':groups[clip],'loss':float(loss),**stats,**metrics})
        for name in ('pad','nonpad'):
            count=sum(r[name+'_count'] for r in arm['rows'])
            total=sum(r[name+'_nll_sum'] for r in arm['rows'])
            arm[name+'_count']=count;arm[name+'_nll_sum']=total
            arm[name+'_mean_nll']=total/count if count else None
        for key in ('empty','no_end'):
            arm[key+'_rate']=sum(r[key] for r in arm['rows'])/len(ids)
        arm['ending_rate']=1-arm['no_end_rate']
        result['arms'].append(arm)
        atomic_json(a.out,result)
    result['status']='complete';atomic_json(a.out,result)


if __name__=='__main__': main()
