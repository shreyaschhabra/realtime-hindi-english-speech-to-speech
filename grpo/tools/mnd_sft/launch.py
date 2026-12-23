"""CPU preflight and full-card availability waiter. Never signals processes."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import time


def gpu_snapshot(run=subprocess.check_output):
    cards=list(csv.reader(io.StringIO(run(['nvidia-smi','--query-gpu=index,memory.total,memory.free','--format=csv,noheader,nounits'],text=True))))
    if len(cards)!=1:
        raise ValueError('exactly one visible GPU required; refusing ambiguous card selection')
    index,total,free=cards[0]
    processes=run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).strip()
    holders=[]
    for row in csv.reader(io.StringIO(processes)):
        if not row: continue
        pid=int(row[0]); user=run(['ps','-o','user=','-p',str(pid)],text=True).strip()
        holders.append({'pid':pid,'user':user,'memory_mib':row[1].strip()})
    return {'index':int(index),'total_gib':float(total)/1024,'free_gib':float(free)/1024,'holders':holders}


def wait_for_card(claim_gib, *, wait=False, consecutive=3, interval=30., snapshot=gpu_snapshot, sleep=time.sleep):
    if not math.isfinite(claim_gib) or claim_gib<=0 or consecutive<1 or not math.isfinite(interval) or interval<=0:
        raise ValueError('positive finite claim, consecutive count and interval required')
    good=0
    while True:
        state=snapshot()
        print(json.dumps(state),flush=True)
        if claim_gib>state['total_gib']:
            raise ValueError('claim exceeds physical card capacity')
        available=not state['holders'] and state['free_gib']>=claim_gib
        good=good+1 if available else 0
        if available and (not wait or good>=consecutive): return state
        if not wait: raise ValueError('whole card not free at declared claim; no process was signalled')
        sleep(interval)


def check_gate(path):
    gate=json.loads(Path(path).read_text())
    if gate.get('policy')=='fp32-text-two-input-controls-v1':
        from .gate_policy import completed
        from .runtime import digest
        completed(gate)
        sources=gate.get('source_hashes',{})
        current={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
        if sources!=current: raise ValueError('gate source hashes differ')
        return gate
    if gate.get('status')!='PASS' or len(gate.get('clips',[]))!=5 or not gate.get('eos_profiles') or gate.get('diagnostic_only'):
        raise ValueError('five-clip nondiagnostic V-K1 PASS required')
    return gate


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--gate',required=True,type=Path)
    p.add_argument('--claim-gib',type=float,required=True)
    p.add_argument('--wait-for-free',action='store_true')
    p.add_argument('--consecutive',type=int,default=3)
    p.add_argument('--poll-seconds',type=float,default=30.)
    a=p.parse_args()
    check_gate(a.gate)  # fail before polling; this command does not launch training
    wait_for_card(a.claim_gib,wait=a.wait_for_free,consecutive=a.consecutive,interval=a.poll_seconds)


if __name__=='__main__': main()
