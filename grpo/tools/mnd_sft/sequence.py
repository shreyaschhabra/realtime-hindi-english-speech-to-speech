"""Whole-card diagnostic -> smoke -> pilot/control/evaluation sequence.

Prints commands unless --execute is supplied. Never overrides a failed gate.
Explicit r11A and timed dev targets are required; identity is pinned by hash, not
inferred from a filename. GPU execution belongs to the current claim holder.
"""
import argparse
import json
import subprocess
import sys
import time
import shutil
from pathlib import Path
from .launch import wait_for_card,check_gate
from .runtime import digest
from .safety import atomic_json,disk_guard,team_disk_guard
from .gate_policy import numerical as verify_numerical
from .replay_ids import WORST_TWO
from .campaign import validate_inputs


def plan(a):
    root=str(a.root);out=a.out
    common=['--root',root,'--targets',str(a.r11a_targets),'--schedule',a.schedule,
            '--seed',str(a.seed),'--audio-input',a.audio_input,'--claim-gib',str(a.claim_gib)]
    if a.cache: common+=['--cache',str(a.cache)]
    replay=[sys.executable,'-m','tools.mnd_sft.replay','--root',root,'--seed',str(a.seed)]
    numerical=out/'controls/gate.json'
    stages=[('fp32',replay+['--dtype','float32','--clips','2','--clip-ids',*WORST_TWO,'--text-gate-only','--out',str(out/'fp32')]),
            ('controls',[sys.executable,'-m','tools.mnd_sft.replay_controls','--root',root,'--replay',str(out/'fp32'),'--out',str(out/'controls')]),
            ('smoke',[sys.executable,'-m','tools.mnd_sft.train',*common,'--gate',str(numerical),
                      '--ids',str(a.smoke_ids),'--out',str(out/'smoke'),'--steps','100',
                      '--grad-accum',str(a.grad_accum),'--lr',str(a.lr),'--save-every','10',
                      '--loss-window',str(a.loss_window),'--rise-percent',str(a.rise_percent)]),
            ('pilot',[sys.executable,'-m','tools.mnd_sft.campaign',*common,'--gate',str(numerical),
                      '--train-ids',str(a.pilot_ids),'--eval-ids',str(a.eval_ids),
                      '--eval-targets',str(a.eval_targets),'--out',str(out/'pilot'),
                      '--steps',str(a.pilot_steps),'--grad-accum',str(a.grad_accum),'--lr',str(a.lr),
                      '--save-every','10','--loss-window',str(a.loss_window),
                      '--rise-percent',str(a.rise_percent),'--execute'])]
    if getattr(a,'eval_schedule',None): stages[3][1].extend(['--eval-schedule',a.eval_schedule])
    if getattr(a,'eval_population','dev-real')=='heldout-train':
        stages[2][1].extend(['--exclude-ids',str(a.eval_ids)])
        stages[3][1].extend(['--eval-population','heldout-train','--optimizer-ids',str(a.smoke_ids)])
    if getattr(a,'training_only',False): stages[3][1].append('--training-only')
    if getattr(a,'heldout_exclusions',None):
        stages[2][1].extend(['--exclude-ids',str(a.heldout_exclusions)])
        stages[3][1].extend(['--heldout-exclusions',str(a.heldout_exclusions)])
    return stages


def verify_stage(name,out,training_only=False):
    if name=='fp32':
        gate=json.loads((out/name/'gate.json').read_text())
        verify_numerical(gate)
        if gate.get('status')!='PASS': raise ValueError('fp32 TEXT gate failed')
    elif name=='controls':
        check_gate(out/'controls/gate.json')
    elif name=='smoke':
        report=json.loads((out/'smoke/training.json').read_text())
        if report.get('steps')!=100 or len(report.get('history',[]))!=101:
            raise ValueError('smoke did not finish 100 steps')
    else:
        status=json.loads((out/'pilot/status.json').read_text())
        if status.get('status')!='complete': raise ValueError('pilot campaign incomplete')
        if training_only:
            for arm in ('matched','shuffled'):
                if not (out/'pilot'/arm/'training.json').is_file(): raise ValueError('training arm incomplete')
            return
        decision=json.loads((out/'pilot/decision.json').read_text())
        if decision.get('decision')!='ELIGIBLE_FOR_REVIEW': raise ValueError('pilot decision HOLD; no scale-up')


def validate_population_inputs(a):
    exclusions=getattr(a,'heldout_exclusions',None)
    if exclusions and a.schedule!='aligned-v0':
        if digest(exclusions)!='94393e07f169afe8e2d4a439658ab55975dfa1626dc61b0ca9a2422cedebe3cb': raise ValueError('full881 exclusion identity differs')
        from .populations import heldout_train
        heldout_train(exclusions,[a.smoke_ids,a.pilot_ids],a.root/'splits/split_v1.tsv')
        if not set(a.eval_ids.read_text().splitlines())<=set(exclusions.read_text().splitlines()): raise ValueError('eval outside full heldout')
    if a.schedule=='aligned-v0':
        path=getattr(a,'population_report',None)
        if path is None: raise ValueError('aligned-v0 requires frozen population report')
        report=json.loads(path.read_text())
        if report.get('status')!='PASS' or report.get('schedule')!='aligned-v0': raise ValueError('aligned population failed')
        if not report.get('timestamp_identity',{}).get('source_aggregate_verified'): raise ValueError('timestamp source aggregate not verified')
        for file,key in ((a.pilot_ids,'ids.txt'),(a.r11a_targets,'targets.jsonl')):
            if digest(file)!=report.get('output_sha256',{}).get(key): raise ValueError('aligned frozen input differs: '+key)
        exclusions=getattr(a,'heldout_exclusions',None)
        if exclusions is None or str(exclusions)!=report.get('full_heldout_ids_path') or digest(exclusions)!=report.get('full_heldout_ids_sha256'):
            raise ValueError('full heldout exclusion identity required')
        for source in (a.root/'splits/split_v1.tsv',a.root/'data200/manifest.jsonl'):
            if digest(source)!=report.get('input_sha256',{}).get(str(source)): raise ValueError('aligned source changed: '+str(source))
        from .populations import heldout_train
        heldout_train(exclusions,[a.smoke_ids,a.pilot_ids],a.root/'splits/split_v1.tsv')
        if not set(a.smoke_ids.read_text().splitlines())<=set(a.pilot_ids.read_text().splitlines()): raise ValueError('smoke IDs must be retained pilot subset')
        return
    if digest(a.pilot_ids)!='a7fcc8cbffa84da8e8e9b8225d69385bd7d19a57075f1460c6ce15947b5eff1b':
        raise ValueError('pilot IDs differ from frozen retained r11A population')
    if digest(a.r11a_targets)!='7eba1695dc067c3afda2a705e55517cb12ce7e3fa7eefd164d45e925761d745e':
        raise ValueError('targets differ from frozen retained r11A conversion')
    if not set(a.smoke_ids.read_text().splitlines())<=set(a.pilot_ids.read_text().splitlines()):
        raise ValueError('smoke IDs must be retained pilot subset')

def reuse_fp32(source,destination,sources):
    gate=json.loads((source/'gate.json').read_text())
    verify_numerical(gate)
    if gate.get('status')!='PASS': raise ValueError('reusable numerical gate must pass')
    if gate.get('source_hashes')!=sources:
        print('fp32 source hashes differ: rerunning fp32',flush=True)
        return False
    for clip in WORST_TWO:
        if digest(source/(clip+'.pt'))!=gate.get('artifacts',{}).get(clip):
            raise ValueError('reusable fp32 artifact differs')
    shutil.copytree(source,destination)
    return True


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ('root','out','r11a-targets','eval-targets','smoke-ids','pilot-ids','eval-ids'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--eval-population',choices=['dev-real','heldout-train'],default='dev-real')
    p.add_argument('--population-report',type=Path)
    p.add_argument('--heldout-exclusions',type=Path)
    p.add_argument('--eval-schedule',help='explicit independent heldout schedule, defaults to training schedule')
    p.add_argument('--pilot-steps',required=True,type=int)
    p.add_argument('--claim-gib',required=True,type=float)
    p.add_argument('--schedule',default='r11a');p.add_argument('--seed',type=int,default=1773)
    p.add_argument('--audio-input',choices=['silence','cached'],default='silence');p.add_argument('--cache',type=Path)
    p.add_argument('--grad-accum',type=int,default=8);p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--loss-window',type=int,default=20);p.add_argument('--rise-percent',type=float,default=0.)
    p.add_argument('--training-only',action='store_true',help='no evaluation/decision; requires later independent quality stage')
    p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--wait-for-free',action='store_true')
    p.add_argument('--reuse-fp32',type=Path,help='reuse only if exact source and artifact hashes match; otherwise rerun')
    a=p.parse_args()
    if a.pilot_steps<1: p.error('positive pilot steps required')
    stages=plan(a);print(json.dumps(stages,indent=2),flush=True)
    if not a.execute: return
    contract={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('resume','wait_for_free','train_ids','targets')}
    contract['inputs']={str(path):digest(path) for path in [a.r11a_targets,a.eval_targets,a.smoke_ids,a.pilot_ids,a.eval_ids,a.root/'splits/split_v1.tsv',a.root/'data200/manifest.jsonl']}
    for path in (a.population_report,a.heldout_exclusions):
        if path: contract['inputs'][str(path)]=digest(path)
    contract['sources']={path.name:digest(path) for path in Path(__file__).parent.glob('*.py')}
    a.out.mkdir(parents=True,exist_ok=a.resume);(a.out/'stages').mkdir(exist_ok=True)
    if a.resume:
        if json.loads((a.out/'sequence.json').read_text())!=contract: raise ValueError('sequence resume contract differs')
    else: atomic_json(a.out/'sequence.json',contract)
    if a.reuse_fp32 and not a.resume:
        reuse_fp32(a.reuse_fp32,a.out/'fp32',contract['sources'])
    name='preflight'
    def status(value,**fields):
        row={'stage':name,'status':value,'unix_time':time.time(),**fields}
        atomic_json(a.out/'status.json',row);atomic_json(a.out/'stages'/(name+'.json'),row)
    try:
        status('running')
        team_disk_guard(a.root.parent)
        disk_guard(a.out)
        validate_population_inputs(a)
        a.targets=a.r11a_targets
        for ids in (a.smoke_ids,a.pilot_ids):
            a.train_ids=ids
            from .train import assert_locked_train
            from .evaluate import heldout_ids
            train=ids.read_text().splitlines()
            if len(train)<2 or len(train)!=len(set(train)): raise ValueError('unique nontrivial train population required')
            assert_locked_train(train,a.root/'splits/split_v1.tsv')
            if a.eval_population=='heldout-train':
                from .populations import heldout_train
                heldout_train(a.eval_ids,[a.smoke_ids,a.pilot_ids],a.root/'splits/split_v1.tsv')
            else: heldout_ids(a.eval_ids,a.root/'splits/split_v1.tsv')
            validate_inputs(a)
        wait_for_card(a.claim_gib,wait=a.wait_for_free);status('PASS')
        for name,command in stages:
            receipt=a.out/'stages'/(name+'.json')
            if not a.resume and name=='fp32' and (a.out/'fp32/gate.json').exists():
                verify_stage(name,a.out,a.training_only);status('PASS',reused=True);continue
            if a.resume and receipt.exists() and json.loads(receipt.read_text()).get('status')=='PASS':
                verify_stage(name,a.out,a.training_only);continue
            if a.resume and (a.out/name).exists():
                if name=='smoke' and (a.out/'smoke/resume.pt').exists():
                    command+=['--resume',str(a.out/'smoke/resume.pt')]
                elif name=='pilot': command+=['--resume']
                else: raise ValueError('partial diagnostic/smoke output: preserve and use a fresh sequence output directory')
            team_disk_guard(a.root.parent)
            disk_guard(a.out)
            status('running');wait_for_card(a.claim_gib,wait=a.wait_for_free)
            with (a.out/(name+'.log')).open('a') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
            verify_stage(name,a.out,a.training_only);status('PASS')
        name='sequence';status('complete')
    except BaseException as error:
        status('FAIL',error=str(error));raise


if __name__=='__main__': main()
