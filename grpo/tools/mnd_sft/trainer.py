"""Text-only optimization kernel; data/timing preparation is a separate gate.

Rows contain temporal-clock teacher-forced inputs [1,K,T], text targets
[1,1,T], and valid mask [1,1,T]. Audio outputs never enter this loss.
No model loading or training occurs on import. The explicit launcher is train.py.
"""
import json
import random
from pathlib import Path
import torch
from .adapters import attach, save, adapter_state
from .safety import noise_loss_guard, LOSS_POLICY, memory_guard, heartbeat
from .core import text_loss, selected_logp


def row_loss(lm, row, conditions, *, pad=None, report=False):
    inputs, targets, mask = (row[k].to(lm.device) for k in ('inputs','targets','mask'))
    if inputs.ndim != 3 or inputs.shape[0] != 1 or targets.shape != mask.shape or targets.shape != (1,1,inputs.shape[-1]):
        raise ValueError('expected batch 1, compatible temporal-clock shapes')
    if mask.dtype != torch.bool:
        raise ValueError('mask must be boolean')
    summed = lm.fuser.get_sum(conditions) if lm.fuser else None
    cross = lm.fuser.get_cross(conditions) if lm.fuser else None
    _, logits = lm.forward_text(inputs, summed, cross)
    loss=text_loss(logits, targets, mask)
    if not report:
        return loss
    values=-selected_logp(logits,targets).detach()
    stats={}
    for name,subset in [('pad',mask & (targets==pad)),('nonpad',mask & (targets!=pad))]:
        stats[name+'_count']=int(subset.sum())
        stats[name+'_nll_sum']=float(values[subset].sum())
    return loss,stats


def train_prepared(lm, rows, conditions, out, metadata, *, lr=1e-5,
                   steps=100, accum=8, rank=16, alpha=16, seed=1773, save_every=10, resume=None, loss_window=20, rise_percent=0., claim_gib=None):
    """Optimize adapter-only weights; caller owns loading, schema and GPU claim.

    Caller must supply verified V-K1 receipt metadata. The step-0 comparison
    uses the very same row and raw text-logit loss on base and zero adapters;
    it is distinct from the inference versus teacher-forcing V-K1 gate.
    """
    if metadata.get('vk1_status') != 'PASS' or not metadata.get('timing_contract'):
        raise ValueError('V-K1 PASS and explicit timing contract required')
    if not rows or steps < 1 or accum < 1 or lr <= 0 or save_every < 1:
        raise ValueError('nonempty rows and positive optimization settings required')
    out=Path(out)
    out.mkdir(parents=True,exist_ok=resume is not None)
    if loss_window < 1 or rise_percent < 0:
        raise ValueError("invalid loss guard")
    memory_guard(lm.device,claim_gib)
    lm.eval()  # no stochastic dropout; gradients remain enabled
    if lm.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(lm.device)
    with torch.no_grad():
        base=float(row_loss(lm,rows[0],conditions))
    torch.manual_seed(seed)
    modules=attach(lm,rank,alpha)
    params=[p for p in lm.parameters() if p.requires_grad]
    adapter_bytes=sum(p.numel()*p.element_size() for p in params)
    if adapter_bytes > 2*1024**3:
        raise ValueError('adapter exceeds 2 GiB safety cap; refusing checkpoint')
    with torch.no_grad():
        step0=float(row_loss(lm,rows[0],conditions))
    if abs(base-step0)>1e-6:
        raise ValueError(f'zero-adapter step-0 mismatch: {base} vs {step0}')
    optimizer=torch.optim.AdamW(params,lr=lr)
    history=[{'step':0,'base_loss':base,'loss':step0}]
    pad=metadata.get('pad_id',getattr(lm,'text_padding_token_id',None))
    if pad is None:
        raise ValueError('pad_id required for loss diagnostics')
    rng=random.Random(seed)
    order=list(range(len(rows)))
    rng.shuffle(order)
    orders=[order.copy()]
    cursor=0
    contract={'metadata':metadata,'lr':lr,'accum':accum,'rank':rank,'alpha':alpha,
              'seed':seed,'row_count':len(rows),'loss_window':loss_window,
              'rise_percent':rise_percent,'claim_gib':claim_gib,'loss_policy':LOSS_POLICY}
    start=1
    if resume is not None:
        state=torch.load(resume,map_location=lm.device,weights_only=True)
        if state.get('format')!='mnd-training-resume-v1' or state['contract']!=contract:
            raise ValueError('resume contract differs')
        named=dict(lm.named_parameters())
        if set(state['adapters'])!={name for name,p in named.items() if p.requires_grad}:
            raise ValueError('resume adapter keys differ')
        with torch.no_grad():
            for name,value in state['adapters'].items(): named[name].copy_(value)
        optimizer.load_state_dict(state['optimizer'])
        history=state['history'];base=history[0]['base_loss']
        order=state['order'];orders=state['orders'];cursor=state['cursor']
        rng.setstate(state['shuffle_rng'])
        random.setstate(state['python_rng'])
        torch.set_rng_state(state['torch_rng'].cpu())
        if lm.device.type=='cuda': torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
        start=state['step']+1
        if state['step']>steps:
            raise ValueError('resume is beyond requested final step')
    def checkpoint(step):
        state={'format':'mnd-training-resume-v1','contract':contract,
               'adapters':adapter_state(lm),'optimizer':optimizer.state_dict(),
               'history':history,'order':order,'orders':orders,'cursor':cursor,
               'shuffle_rng':rng.getstate(),'python_rng':random.getstate(),
               'torch_rng':torch.get_rng_state(),
               'cuda_rng':torch.cuda.get_rng_state_all() if lm.device.type=='cuda' else [],'step':step}
        tmp=out/'resume.tmp'
        torch.save(state,tmp)
        tmp.replace(out/'resume.pt')
    heartbeat(out/'heartbeat.json',start-1)
    for step in range(start,steps+1):
        memory_guard(lm.device,claim_gib)
        optimizer.zero_grad(set_to_none=True)
        total=0.
        stats={'pad_count':0,'nonpad_count':0,'pad_nll_sum':0.,'nonpad_nll_sum':0.}
        for _ in range(accum):
            if cursor and cursor % len(rows)==0:
                rng.shuffle(order)
                orders.append(order.copy())
            loss,parts=row_loss(lm,rows[order[cursor % len(rows)]],conditions,pad=pad,report=True)
            for key,value in parts.items():
                stats[key]+=value
            if not torch.isfinite(loss):
                raise ValueError('nonfinite text loss')
            memory_guard(lm.device,claim_gib)
            (loss/accum).backward()
            memory_guard(lm.device,claim_gib)
            total+=float(loss.detach())/accum
            cursor+=1
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        guard=noise_loss_guard([r['loss'] for r in history[1:]]+[total],loss_window,rise_percent)
        optimizer.step()
        memory_guard(lm.device,claim_gib)
        record={'step':step,'loss':total,'loss_guard':guard,'grad_norm_before_clip':float(norm),**stats}
        for name in ('pad','nonpad'):
            record[name+'_mean_nll']=stats[name+'_nll_sum']/stats[name+'_count'] if stats[name+'_count'] else None
        history.append(record)
        print(json.dumps(record),flush=True)
        heartbeat(out/'heartbeat.json',step)
        if step % save_every==0:
            checkpoint(step)
            save(lm,out/f'adapter-step-{step:06d}.pt',{**metadata,'rank':rank,'alpha':alpha,'step':step,'seed':seed,'save_every':save_every,'row_orders':orders,'history':history})
    adapter_bytes=sum(p.numel()*p.element_size() for p in params)
    if adapter_bytes > 2*1024**3:
        raise ValueError('adapter exceeds 2 GiB safety cap; refusing checkpoint')
    checkpoint(steps)
    heartbeat(out/'heartbeat.json',steps,'complete')
    receipt={**metadata,'rank':rank,'alpha':alpha,'lr':lr,'steps':steps,
             'resume_contract':contract,'grad_accum':accum,'seed':seed,'save_every':save_every,'row_orders':orders,'audio_loss_weight':0,'grad_clip':1,
             'modules':modules,'history':history,'adapter_tensor_bytes':adapter_bytes,
             'peak_allocated_bytes':torch.cuda.max_memory_allocated(lm.device) if lm.device.type=='cuda' else 0}
    save(lm,out/'adapter.pt',receipt)
    (out/'training.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'peak_allocated_bytes':receipt['peak_allocated_bytes']}),flush=True)
    return receipt
