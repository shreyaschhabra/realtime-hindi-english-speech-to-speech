"""Explicit pilot launcher for the GPU claim holder; never auto-launches.

Requires matching five-clip V-K1 PASS receipt and observed base EOS profile.
Default smoke portion is trial (221 rows), 100 optimizer steps.
"""
import argparse
import csv
import json
import math
import random
import subprocess
from pathlib import Path
import torch
from .runtime import load, identities, digest, checked_user_codes
from .core import temporal_inputs
from .targets import content_schedule, text_stream, CONTRACT, schedule_encoder
from .audit_targets import audit
from .trainer import train_prepared
from .populations import group_disjoint, unique_ids


class PreparedRows:
    def __init__(self, ids, golden, manifest, root, mimi, lm, tok, profile, audio_input, cache, schedule="fast", target_ids=None):
        self.ids,self.golden,self.manifest=ids,golden,manifest
        self.root,self.mimi,self.lm,self.tok=root,mimi,lm,tok
        self.profile,self.audio_input,self.cache=profile,audio_input,cache
        self.schedule=schedule
        self.target_ids=target_ids or {clip:clip for clip in ids}

    def __len__(self):
        return len(self.ids)

    @torch.no_grad()
    def __getitem__(self,index):
        clip=self.ids[index]
        row=self.manifest[clip]
        donor=self.target_ids[clip]
        frames,_=content_schedule(self.golden[donor],self.manifest[donor],schedule_encoder(self.tok),self.schedule)
        physical=text_stream(frames,self.tok.pad_id(),self.profile)
        lm=self.lm
        delay=lm.delays[0]
        warm=max(lm.delays)
        n=max(math.ceil((row['duration']+10)*12.5),len(physical)+delay+max(lm.delays)+1)
        user,input_identity=checked_user_codes(self.mimi,self.root/'data200'/row['audio'],n,warm,lm.device,math.ceil((row['duration']+10)*12.5))
        total=user.shape[-1]
        generated=torch.zeros(1,1+lm.dep_q,total,dtype=torch.long,device=lm.device)
        generated[:,0]=self.tok.pad_id()
        generated[0,0,delay:delay+len(physical)]=torch.tensor(physical,device=lm.device)
        if self.audio_input=='silence':
            fs=int(self.mimi.sample_rate/12.5)
            silence=self.mimi.encode(torch.zeros(1,1,fs*total,device=lm.device))
            if silence.shape[1]<lm.dep_q or silence.shape[-1]!=total:
                raise ValueError('silence code shape mismatch')
            # Physical audio-code index = raw prediction index - codebook delay.
            for k in range(lm.dep_q):
                d=lm.delays[k+1]
                positions=(torch.arange(total,device=lm.device)-d).clamp_min(0)
                generated[:,k+1]=silence[:,k,positions]
        else:
            path=self.cache/(clip+'.pt')
            cached=torch.load(path,map_location=lm.device,weights_only=True)
            if cached.get('clip_id')!=clip or cached.get('identities')!=self.cache_identities:
                raise ValueError('cached codes have no matching clip/model identity')
            values=cached['generated_raw_clock']
            if values.shape[1]!=1+lm.dep_q or values.shape[-1]<total:
                raise ValueError('cached own-code stream too short or wrong shape')
            generated[:,1:]=values[:,1:,:total]
        inputs=temporal_inputs(lm._get_initial_token(),lm.delays,generated,user)
        mask=torch.zeros_like(generated[:,:1],dtype=torch.bool)
        # PAD is supervised before/between chunks; exclude post-EOS tail.
        mask[:,:,delay:delay+len(physical)]=True
        return {'inputs':inputs.cpu(),'targets':generated[:,:1].cpu(),'mask':mask.cpu(),'input_identity':input_identity}


def git_head(root):
    result=subprocess.run(['git','-C',str(root),'rev-parse','HEAD'],capture_output=True,text=True)
    return result.stdout.strip() if result.returncode==0 else 'UNKNOWN (not a git checkout)'


def shuffled_targets(ids, seed):
    """Fixed seeded cycle: every recipient gets a different training target.

    A single random cycle avoids fixed points without rejection loops. This is
    a deranged control, not a uniform sample from all possible derangements.
    Audio and train/eval membership remain attached to the recipient ID.
    """
    if len(ids)<2 or len(ids)!=len(set(ids)):
        raise ValueError('control needs at least two unique train IDs')
    order=list(ids)
    random.Random(seed).shuffle(order)
    return {clip:order[(i+1)%len(order)] for i,clip in enumerate(order)}


def assert_locked_train(ids, split):
    with split.open() as stream:
        rows=list(csv.DictReader(stream,delimiter='\t'))
    seen={}
    for row in rows:
        clip=row['clip_id']
        if clip in seen:
            raise ValueError('duplicate split ID: '+clip)
        seen[clip]=row['side']
    invalid=[clip for clip in ids if seen.get(clip)!='train']
    if invalid:
        raise ValueError('IDs outside locked train split: '+','.join(invalid))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--gate',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--loss-window',type=int,default=20)
    p.add_argument('--rise-percent',type=float,default=0.)
    p.add_argument('--claim-gib',type=float)
    p.add_argument('--targets',type=Path,help='target JSONL; default root/golden/golden_v1_1.jsonl')
    p.add_argument('--schedule',default='fast',help='alignment key in target rows')
    p.add_argument('--seed',type=int,default=1773)
    p.add_argument('--save-every',type=int,default=10)
    p.add_argument('--portion',choices=['trial','pilot'],default='trial')
    p.add_argument('--ids',type=Path,help='explicit locked-train list, including full SFT or 20-row diagnostic')
    p.add_argument('--exclude-ids',type=Path,action='append',default=[],help='frozen held-out IDs; reject group overlap before model load')
    p.add_argument('--shuffled-targets',action='store_true',help='separately train fixed deranged-target control')
    p.add_argument('--audio-input',choices=['silence','cached'],default='silence')
    p.add_argument('--cache',type=Path)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--grad-accum',type=int,default=8)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    if a.audio_input=='cached' and a.cache is None:
        p.error('--cache required for cached own-code mode')
    from .launch import check_gate
    gate=check_gate(a.gate)
    id_path=a.ids or a.root/'golden'/f'{a.portion}.txt'
    ids=id_path.read_text().splitlines()
    if len(ids)!=len(set(ids)) or not ids:
        raise ValueError('empty/duplicate portion IDs')
    assert_locked_train(ids,a.root/'splits/split_v1.tsv')
    for excluded in a.exclude_ids:
        group_disjoint(ids,unique_ids(excluded),a.root/'splits/split_v1.tsv')
    target_path=a.targets or a.root/'golden/golden_v1_1.jsonl'
    identity=identities(a.root)
    if gate.get('identities')!=identity:
        raise ValueError('V-K1 identities differ from current checkpoint/config/tokenizer')
    for filename,key in [('replay.py','replay_source_sha256'),('core.py','core_source_sha256')]:
        if gate.get(key)!=digest(Path(__file__).with_name(filename)):
            raise ValueError('V-K1 code changed: '+filename)
    def read(path):
        result={}
        for line in path.open():
            r=json.loads(line)
            if r['id'] in wanted:
                if r['id'] in result:
                    raise ValueError('duplicate input ID')
                result[r['id']]=r
        return result
    wanted=set(ids)
    golden=read(target_path)
    manifest=read(a.root/'data200/manifest.jsonl')
    ci,mimi,lm,tok,conditions=load(a.root,a.device)
    report=audit(golden,manifest,ids,schedule_encoder(tok),a.schedule)
    print(json.dumps({'target_audit':report}),flush=True)
    if report['failed']:
        raise ValueError('target audit contains failures; no training')
    profile=gate['eos_profiles'][0]
    if profile['eos_id']!=tok.eos_id():
        raise ValueError('EOS identity differs')
    mapping_receipt=None
    if a.shuffled_targets:
        from .constrained_mapping import prepare
        target_ids,mapping_receipt=prepare(ids,golden,manifest,tok,profile,lm.delays,a.schedule,a.seed)
        # Freeze and expose the complete mapping before encoding or optimization.
        mapping_path=a.out.parent/(a.out.name+'-target-mapping.json')
        from .safety import atomic_json
        a.out.parent.mkdir(parents=True,exist_ok=True)
        if mapping_path.exists():
            if json.loads(mapping_path.read_text())!=mapping_receipt: raise ValueError('frozen mapping differs')
        else: atomic_json(mapping_path,mapping_receipt)
    else: target_ids={clip:clip for clip in ids}
    rows=PreparedRows(ids,golden,manifest,a.root,mimi,lm,tok,profile,a.audio_input,a.cache,a.schedule,target_ids)
    rows.cache_identities=identity
    # Check the entire population before optimization, including rows not visited in 100 steps.
    input_identity_rows={clip:rows[i]['input_identity'] for i,clip in enumerate(ids)}
    metadata={'gate_precision':gate.get('dtype','bfloat16'),'training_precision':'bfloat16','vk1_status':'PASS','gate_sha256':digest(a.gate),'identities':identity,
              'constrained_mapping':mapping_receipt,'controls_policy':gate.get('controls_policy',gate.get('policy')),'input_identity_rows':input_identity_rows,
              'timing_contract':CONTRACT,'target_audit':report,'eos_profile':profile,
              'portion':a.portion,'shuffled_targets':a.shuffled_targets,'target_mapping':target_ids,'audio_input':a.audio_input,'dtype':'bfloat16',
              'golden_sha256':digest(target_path),'target_file':str(target_path),
              'schedule':a.schedule,'seed':a.seed,'pad_id':tok.pad_id(),
              'split_sha256':digest(a.root/'splits/split_v1.tsv'),
              'manifest_sha256':digest(a.root/'data200/manifest.jsonl'),
              'list_sha256':digest(id_path),'exclusion_sha256':{str(p):digest(p) for p in a.exclude_ids},
              'source_sha256':{p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
              'git_head':git_head(a.root)}
    train_prepared(lm,rows,conditions,a.out,metadata,lr=a.lr,steps=a.steps,accum=a.grad_accum,seed=a.seed,save_every=a.save_every,resume=a.resume,loss_window=a.loss_window,rise_percent=a.rise_percent,claim_gib=a.claim_gib)


if __name__=='__main__':
    main()
