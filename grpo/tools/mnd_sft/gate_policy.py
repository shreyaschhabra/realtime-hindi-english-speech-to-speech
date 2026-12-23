"""Explicit two-clip fp32 TEXT policy; old bf16 receipts retain old meaning."""
import math
from .replay_ids import WORST_TWO

POLICY='fp32-text-two-input-controls-v1'
POLICY_V2='input-controls-v2-after-observed-fail'

def numerical(gate):
    if gate.get('policy')!=POLICY or gate.get('dtype')!='float32' or gate.get('atol')!=.05 or gate.get('tf32') is not False:
        raise ValueError('explicit fp32 TEXT policy at .05 with TF32 disabled required')
    rows=gate.get('clips',[])
    if [r.get('clip_id') for r in rows]!=list(WORST_TWO) or not gate.get('identities') or not gate.get('eos_profiles'):
        raise ValueError('both explicit worst clips, identities and observed EOS required')
    for row in rows:
        if row.get('input_reconstruction_exact') is not True:
            raise ValueError('input reconstruction differs')
        precision=row.get('precision',{})
        if precision.get('weights')!='float32' or precision.get('streaming_hidden')!='torch.float32' or precision.get('autocast') is not False:
            raise ValueError('full fp32 activation/weight receipt required')
        for key in ('text_raw','text_pad2'):
            item=row.get(key,{})
            value=item.get('max_abs_logp_delta',float('nan'))
            if item.get('status')!='PASS' or not math.isfinite(value) or value>.05 or item.get('nonfinite')!=0:
                raise ValueError('fp32 TEXT numerical gate failed')
        repeat=row.get('live_repeat_control',{})
        if repeat.get('generated_token_disagreements')!=0 or repeat.get('inputs_exact') is not True or repeat.get('text',{}).get('status')!='PASS':
            raise ValueError('live-repeat control failed')
    return gate


def completed(gate):
    numerical(gate)
    if gate.get('status')!='PASS' or gate.get('controls_status')!='PASS':
        raise ValueError('real input controls have not passed')
    for row in gate['clips']:
        controls=row.get('input_alignment_controls',{})
        expected={'input_end_removed','input_end_one_frame_late','input_shift_one_frame'}
        v2=gate.get('controls_policy')==POLICY_V2
        if v2 and gate.get('input_identity_policy')!='exact-every-prepared-row-v1':
            raise ValueError('v2 requires exact per-row decoding input assertion')
        items=controls.get('controls',{})
        if controls.get('status')!='PASS' or set(items)!=expected:
            raise ValueError('all three actual input controls required on both clips')
        for name,item in items.items():
            if v2 and name=='input_end_one_frame_late': continue
            delta=item.get('comparison',{}).get('max_abs_logp_delta',float('nan'))
            if item.get('detected') is not True or not math.isfinite(delta) or delta<=.5:
                raise ValueError('input corruption not detected above .5')
    return gate
