"""Run actual input controls only after the explicit fp32 numerical gate passes."""
import argparse
import json
from pathlib import Path
import torch
from .gate_policy import numerical,completed
from .runtime import load,identities,digest
from .input_controls import evaluate,policy_v2
from .gate_policy import POLICY_V2
from .safety import atomic_json


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--replay',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    if a.out.exists(): raise ValueError('fresh controls output required')
    path=a.replay/'gate.json';gate=numerical(json.loads(path.read_text()))
    if gate.get('status')!='PASS' or gate['identities']!=identities(a.root):
        raise ValueError('current checkpoint numerical PASS required before controls')
    sources={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    if sources!=gate.get('source_hashes'): raise ValueError('source changed since numerical gate')
    for row in gate['clips']:
        if gate.get('artifacts',{}).get(row['clip_id'])!=digest(a.replay/(row['clip_id']+'.pt')):
            raise ValueError('captured artifact hash differs')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    ci,mimi,lm,tok,conditions=load(a.root,'cuda',dtype=torch.float32)
    if any(p.is_floating_point() and p.dtype!=torch.float32 for p in lm.parameters()):
        raise ValueError('full fp32 LM required')
    a.out.mkdir(parents=True)
    gate['numerical_receipt_sha256']=digest(path)
    gate['controls_policy']=POLICY_V2
    gate['input_identity_policy']='exact-every-prepared-row-v1'
    gate['controls_status']='FAIL';gate['status']='FAIL'
    for row in gate['clips']:
        saved=torch.load(a.replay/(row['clip_id']+'.pt'),map_location='cpu',weights_only=True)
        if saved['identities']!=gate['identities'] or saved['clip_id']!=row['clip_id']:
            raise ValueError('capture identity differs')
        row['input_alignment_controls']=policy_v2(evaluate(lm,saved['generated_raw_clock'],saved['user_raw_clock'],saved['unmarked_raw_clock'],mimi.cardinality,conditions,tok.pad_id()))
        atomic_json(a.out/'progress.json',gate)
    gate['controls_status']='PASS' if all(r['input_alignment_controls']['status']=='PASS' for r in gate['clips']) else 'FAIL'
    gate['status']=gate['controls_status']
    gate['diagnostic_only']=False
    atomic_json(a.out/'gate.json',gate)
    completed(gate)


if __name__=='__main__': main()
