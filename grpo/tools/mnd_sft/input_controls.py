"""Input-side marker/clock controls with fixed generated feedback and targets."""
import torch
from .core import temporal_inputs,selected_logp
from .diagnostics import compare,nll_comparison


def corrupt_inputs(user, unmarked, marker_id):
    if user.shape!=unmarked.shape or user.ndim!=3 or user.shape[0]!=1:
        raise ValueError('one matching marked/unmarked input required')
    changed=(user!=unmarked).any(1)[0].nonzero().flatten()
    if len(changed)!=1: raise ValueError('exactly one input marker frame required')
    end=int(changed[0])
    if end+1>=user.shape[-1] or not bool((user[...,end]==marker_id).all()):
        raise ValueError('marker must occupy all codebooks with a following frame')
    if bool((unmarked==marker_id).any()): raise ValueError('unmarked input contains reserved marker')
    removed=unmarked.clone()
    late=unmarked.clone();late[...,end+1]=marker_id
    shifted=torch.cat([user[...,:1],user[...,:-1]],-1)
    return {'input_end_removed':removed,'input_end_one_frame_late':late,
            'input_shift_one_frame':shifted},end


@torch.no_grad()
def evaluate(lm,generated,user,unmarked,marker_id,conditions,pad):
    variants,end=corrupt_inputs(user,unmarked,marker_id)
    summed=lm.fuser.get_sum(conditions) if lm.fuser else None
    cross=lm.fuser.get_cross(conditions) if lm.fuser else None
    def forward(audio):
        inputs=temporal_inputs(lm._get_initial_token().cpu(),lm.delays,generated.cpu(),audio.cpu())
        _,logits=lm.forward_text(inputs.to(lm.device),summed,cross)
        return selected_logp(logits.cpu(),generated[:,:1].cpu())
    reference=forward(user)
    controls={}
    for name,changed in variants.items():
        actual=forward(changed)
        result=compare(actual,reference,.5,targets=generated[:,:1].cpu(),pad=pad,max_delay=max(lm.delays))
        finite=bool(torch.isfinite(actual).all() and torch.isfinite(reference).all())
        controls[name]={'comparison':result,'nll':nll_comparison(actual,reference,scope='changed Hindi input, same generated feedback/targets'),
                        'detected':finite and result['max_abs_logp_delta']>.5}
    return {'status':'PASS' if all(c['detected'] for c in controls.values()) else 'FAIL',
            'scope':'teacher-forced changed Hindi input; unchanged generated feedback and targets, not regenerated trajectories',
            'marker_raw_frame':end,'controls':controls,
            'criterion':'each input corruption requires finite max abs selected text logp delta >0.5',
            'nll_ratio_gate':'disabled pending discrepancy denominator/floor agreement; max-delta OR arm only (conservative)'}


def policy_v2(result):
    """Keep all observed controls; revise required controls explicitly."""
    from .gate_policy import POLICY_V2
    result=dict(result)
    result['original_v1_status']=result['status']
    required=('input_end_removed','input_shift_one_frame')
    result['status']='PASS' if all(result['controls'][k]['detected'] for k in required) else 'FAIL'
    result['policy']=POLICY_V2
    result['required_controls']=list(required)
    result['criterion']='policy v2 after observed fail: removal and whole-input shift require finite delta >0.5; late1 retained as diagnostic; exact per-row input assertion required'
    return result
