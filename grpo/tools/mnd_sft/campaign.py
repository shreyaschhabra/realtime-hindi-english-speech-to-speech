"""Plan by default; --execute runs matched training, control and heldout evaluation.

The GPU holder must obtain a current claim separately. This tool never claims a
card, signals holders, or relaxes V-K1. --detach preserves the invoking Python.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from .launch import check_gate,wait_for_card
from .runtime import digest
from .train import assert_locked_train
from .evaluate import heldout_ids
from .populations import heldout_train
from .safety import atomic_json,disk_guard,team_disk_guard


def commands(a):
    ids=a.train_ids.read_text().splitlines()
    if len(ids)<2 or len(ids)!=len(set(ids)): raise ValueError('at least two unique train IDs required for matched control')
    assert_locked_train(ids,a.root/'splits/split_v1.tsv')
    optimizer_paths=[a.train_ids]+list(getattr(a,'optimizer_ids',[]))
    is_train=getattr(a,'eval_population','dev-real')=='heldout-train'
    if is_train: heldout_train(a.eval_ids,optimizer_paths,a.root/'splits/split_v1.tsv')
    else: heldout_ids(a.eval_ids,a.root/'splits/split_v1.tsv')
    steps=a.steps if a.steps is not None else math.ceil(len(ids)*a.epochs/a.grad_accum)
    if steps<1: raise ValueError('positive training duration required')
    shared=['--root',str(a.root),'--gate',str(a.gate),'--targets',str(a.targets),
            '--schedule',a.schedule,'--seed',str(a.seed),'--audio-input',a.audio_input,
            '--claim-gib',str(a.claim_gib)]
    if a.cache: shared+=['--cache',str(a.cache)]
    result=[]
    for name in ('matched','shuffled'):
        out=a.out/name
        cmd=[sys.executable,'-m','tools.mnd_sft.train',*shared,'--ids',str(a.train_ids),
             '--out',str(out),'--steps',str(steps),'--grad-accum',str(a.grad_accum),
             '--lr',str(a.lr),'--save-every',str(a.save_every),
             '--loss-window',str(a.loss_window),'--rise-percent',str(a.rise_percent)]
        if is_train: cmd+=['--exclude-ids',str(a.eval_ids)]
        if name=='shuffled': cmd+=['--shuffled-targets']
        result.append((name,cmd))
    eval_shared=shared.copy()
    eval_shared[eval_shared.index('--targets')+1]=str(getattr(a,'eval_targets',None) or a.targets)
    if getattr(a,'eval_schedule',None): eval_shared[eval_shared.index('--schedule')+1]=a.eval_schedule
    if is_train:
        eval_shared+=['--population','heldout-train']
        for path in optimizer_paths: eval_shared+=['--training-ids',str(path)]
    result.append(('evaluation',[sys.executable,'-m','tools.mnd_sft.evaluate',*eval_shared,
                  '--ids',str(a.eval_ids),'--out',str(a.out/'evaluation.json'),
                  '--adapter',str(a.out/'matched/adapter.pt'),
                  '--adapter',str(a.out/'shuffled/adapter.pt')]))
    result.append(('decision',[sys.executable,'-m','tools.mnd_sft.decision','--evaluation',str(a.out/'evaluation.json'),'--out',str(a.out/'decision.json')]))
    exclusions=getattr(a,'heldout_exclusions',None)
    if exclusions:
        heldout_train(exclusions,optimizer_paths,a.root/'splits/split_v1.tsv')
        for _,cmd in result[:2]: cmd.extend(['--exclude-ids',str(exclusions)])
    return result[:2] if getattr(a,'training_only',False) else result


def validate_inputs(a):
    """Reject missing/malformed timed references before either training arm.

    The actual tokenizer audit still runs at model load; this checks schema and
    boundaries with a one-token placeholder encoder, not linguistic validity.
    """
    from .targets import content_schedule
    encode=lambda text:[1] if text.strip() else []
    train=a.train_ids.read_text().splitlines();dev=a.eval_ids.read_text().splitlines()
    def read(path,ids):
        result={}
        with path.open() as stream:
            for line in stream:
                row=json.loads(line)
                if row['id'] in ids:
                    if row['id'] in result: raise ValueError('duplicate input ID')
                    result[row['id']]=row
        if set(result)!=set(ids): raise ValueError('missing timed input: '+str(path))
        return result
    manifest=read(a.root/'data200/manifest.jsonl',train+dev)
    for ids,path,schedule in [(train,a.targets,a.schedule),(dev,a.eval_targets or a.targets,getattr(a,'eval_schedule',None) or a.schedule)]:
        targets=read(path,ids)
        for clip in ids:
            duration=manifest[clip].get('duration')
            if not isinstance(duration,(int,float)) or not math.isfinite(duration) or duration<=0:
                raise ValueError('invalid audio duration: '+clip)
            content_schedule(targets[clip],manifest[clip],encode,schedule)
            if not (a.root/'data200'/manifest[clip]['audio']).is_file():
                raise ValueError('missing audio: '+clip)


def main():
    p=argparse.ArgumentParser(__doc__)
    for key in ('root','gate','targets','train-ids','eval-ids','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--eval-population',choices=['dev-real','heldout-train'],default='dev-real')
    p.add_argument('--optimizer-ids',type=Path,action='append',default=[],help='additional optimizer populations such as preceding smoke')
    p.add_argument('--heldout-exclusions',type=Path)
    p.add_argument('--eval-schedule',help='independent heldout target timing schedule')
    p.add_argument('--eval-targets',type=Path,help='held-out references with required timed alignment; defaults to --targets')
    p.add_argument('--claim-gib',type=float,required=True)
    duration=p.add_mutually_exclusive_group(required=True)
    duration.add_argument('--steps',type=int);duration.add_argument('--epochs',type=float)
    p.add_argument('--grad-accum',type=int,default=8)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--seed',type=int,default=1773)
    p.add_argument('--save-every',type=int,default=10)
    p.add_argument('--schedule',default='fast')
    p.add_argument('--audio-input',choices=['silence','cached'],default='silence')
    p.add_argument('--cache',type=Path)
    p.add_argument('--loss-window',type=int,default=20)
    p.add_argument('--rise-percent',type=float,default=0.)
    p.add_argument('--wait-for-free',action='store_true')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--detach',action='store_true')
    p.add_argument('--training-only',action='store_true',help='stop after matched/shuffled, no quality decision')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.grad_accum<1 or a.save_every<1 or a.loss_window<1 or not math.isfinite(a.claim_gib) or a.claim_gib<=0:
        p.error('positive finite capacity and positive counts required')
    if not math.isfinite(a.lr) or a.lr<=0 or not math.isfinite(a.rise_percent) or a.rise_percent<0:
        p.error('finite positive learning rate and nonnegative loss rise required')
    if a.epochs is not None and (not math.isfinite(a.epochs) or a.epochs<=0): p.error('positive finite epochs required')
    if a.audio_input=='cached' and not a.cache: p.error('cached mode requires --cache')
    plan=commands(a)
    print(json.dumps(plan,indent=2),flush=True)
    if not a.execute:
        if a.detach: p.error('--detach requires --execute')
        return
    check_gate(a.gate) # before detach, polling, or loading
    validate_inputs(a)
    if a.detach:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        argv=[arg for arg in sys.argv[1:] if arg!='--detach']
        log=a.out.with_name(a.out.name+'.launch.log')
        with log.open('a') as stream:
            child=subprocess.Popen([sys.executable,'-m','tools.mnd_sft.campaign',*argv],stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps({'pid':child.pid,'log':str(log)}));return
    config={k:str(v) if isinstance(v,Path) else [str(x) for x in v] if isinstance(v,list) else v for k,v in vars(a).items() if k not in ('resume','detach','wait_for_free')}
    config['hashes']={key:digest(getattr(a,key)) for key in ('gate','targets','train_ids','eval_ids')}
    if a.heldout_exclusions: config['heldout_exclusions_sha256']=digest(a.heldout_exclusions)
    config['optimizer_population_sha256']={str(p):digest(p) for p in a.optimizer_ids}
    config['eval_targets_sha256']=digest(a.eval_targets or a.targets)
    config['source_hashes']={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    config['split_sha256']=digest(a.root/'splits/split_v1.tsv')
    config['manifest_sha256']=digest(a.root/'data200/manifest.jsonl')
    a.out.mkdir(parents=True,exist_ok=a.resume)
    contract=a.out/'campaign.json'
    if a.resume:
        if json.loads(contract.read_text())!=config: raise ValueError('campaign resume configuration differs')
    else: atomic_json(contract,config)
    state={'training_only':a.training_only,'status':'running','phase':None,'unix_time':time.time()}
    try:
        for name,command in plan:
            if a.resume:
                if name=='decision':
                    if (a.out/'decision.json').exists(): continue
                elif name=='evaluation':
                    if (a.out/'evaluation.json').exists():
                        if json.loads((a.out/'evaluation.json').read_text()).get('status')=='complete': continue
                        raise ValueError('partial evaluation exists: preserve it and rerun evaluation to a new output')
                else:
                    if (a.out/name/'training.json').exists(): continue
                    checkpoint=a.out/name/'resume.pt'
                    if checkpoint.exists(): command+=['--resume',str(checkpoint)]
            team_disk_guard(a.root.parent)
            disk_guard(a.out)
            if name!='decision': wait_for_card(a.claim_gib,wait=a.wait_for_free)
            state.update(phase=name,unix_time=time.time());atomic_json(a.out/'status.json',state)
            with (a.out/(name+'.log')).open('a') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        state.update(status='complete',unix_time=time.time());atomic_json(a.out/'status.json',state)
    except BaseException as error:
        state.update(status='failed',error=str(error),unix_time=time.time());atomic_json(a.out/'status.json',state)
        raise


if __name__=='__main__': main()
