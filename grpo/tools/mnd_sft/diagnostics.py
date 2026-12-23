"""Selected-token diagnostics; these are not full-distribution distances."""
import torch
import torch.nn.functional as F


def compare(actual, expected, atol, *, targets=None, pad=None, max_delay=0):
    a,e=actual.detach().float().cpu(),expected.detach().float().cpu()
    delta=(a-e).abs()
    finite=torch.isfinite(delta)
    flat=delta.flatten()
    maximum=int(torch.nan_to_num(flat,nan=float('inf')).argmax())
    position=[]
    remainder=maximum
    for size in reversed(delta.shape):
        position.insert(0,remainder%size)
        remainder//=size
    p=e.exp()
    def group(mask):
        values=delta[mask]
        return {'count':values.numel(),'max':float(values.max()) if values.numel() else None,
                'mean':float(values.mean()) if values.numel() else None,
                'exceed_0_05':int((values>.05).sum()),'exceed_0_02':int((values>.02).sum())}
    result={'status':'PASS' if bool(finite.all()) and float(flat.max())<=atol else 'FAIL',
            'count':flat.numel(),'max_abs_logp_delta':float(flat.max()),
            'mean_abs_logp_delta':float(flat.mean()),'p99_abs_logp_delta':float(torch.quantile(flat,.99)),
            'max_position':position,'max_frame':position[-1],
            'expected_logp_at_max':float(e[tuple(position)]),
            'expected_probability_at_max':float(p[tuple(position)]),
            'actual_logp_at_max':float(a[tuple(position)]),
            'exceed_0_05':int((delta>.05).sum()),'exceed_0_02':int((delta>.02).sum()),
            'nonfinite':int((~finite).sum()),'tolerance':atol,
            'selected_token_probability_weighted_sum':float((p*delta).sum()),
            'selected_token_probability_weighted_mean':float((p*delta).sum()/p.sum()),
            'weighting':'exp(reference selected-token logp); not full-distribution distance'}
    clock=torch.arange(delta.shape[-1]).expand_as(delta)
    x=clock.float().flatten(); y=flat
    xc=x-x.mean(); yc=y-y.mean()
    denom=(xc.square().sum()*yc.square().sum()).sqrt()
    result['abs_delta_frame_pearson']=float((xc*yc).sum()/denom) if bool(denom>0) and bool(finite.all()) else None
    groups={'delay_warmup':clock<=max_delay,'post_warmup':clock>max_delay,
            'reference_probability_lt_0_01':p<.01,'reference_probability_ge_0_01':p>=.01}
    if targets is not None and pad is not None:
        t=targets.cpu().expand_as(delta)
        ispad=t==pad
        boundary=torch.zeros_like(ispad)
        boundary[...,1:] |= ispad[...,1:]!=ispad[...,:-1]
        boundary[...,:-1] |= ispad[...,1:]!=ispad[...,:-1]
        groups.update(pad=ispad,nonpad=~ispad,pad_transition_adjacent=boundary)
        result['target_id_at_max']=int(t[tuple(position)])
        result['max_at_pad_transition']=bool(boundary[tuple(position)])
    result['exceedances_0_05']=[{'position':pos.tolist(),'frame':int(pos[-1]),
        'expected_probability':float(p[tuple(pos)]),'actual_logp':float(a[tuple(pos)]),
        'expected_logp':float(e[tuple(pos)]),'abs_logp_delta':float(delta[tuple(pos)]),
        'token_id':int(t[tuple(pos)]) if targets is not None and pad is not None else None,
        'is_pad':bool(ispad[tuple(pos)]) if targets is not None and pad is not None else None}
        for pos in (delta>.05).nonzero()]
    result['groups']={name:group(mask) for name,mask in groups.items()}
    return result


@torch.no_grad()
def fp32_head_logp(lm, hidden, targets):
    """Only output projection and softmax fp32; trunk remains bf16. Bounded chunks."""
    weight=lm.text_linear.weight.detach().float()
    bias=lm.text_linear.bias
    bias=None if bias is None else bias.detach().float()
    result=[]
    for start in range(0,hidden.shape[1],16):
        h=hidden[:,start:start+16].to(device=weight.device,dtype=torch.float32)
        logits=F.linear(h,weight,bias)[:,None]
        ids=targets[...,start:start+16].to(weight.device)
        result.append(F.log_softmax(logits,-1).gather(-1,ids.unsqueeze(-1)).squeeze(-1).cpu())
    return torch.cat(result,-1)


def nll_comparison(actual_logp, reference_logp, *, scope):
    """Aggregate arithmetic diagnostic only; never promotes replay FAIL to PASS."""
    delta=(actual_logp.detach().float().cpu()-reference_logp.detach().float().cpu()).abs().flatten()
    actual=-actual_logp.detach().float().cpu().mean()
    reference=-reference_logp.detach().float().cpu().mean()
    gap=(actual-reference).abs()
    valid=bool(torch.isfinite(actual) and torch.isfinite(reference) and reference>0)
    relative=float(gap/reference) if valid else None
    return {'scope':scope,'count':actual_logp.numel(),
            'max_abs_logp_delta':float(delta.max()),'p99_abs_logp_delta':float(torch.quantile(delta,.99)),
            'mean_abs_logp_delta':float(delta.mean()),'actual_mean_nll':float(actual),
            'reference_mean_nll':float(reference),'absolute_mean_nll_gap':float(gap),
            'relative_mean_nll_gap':relative,'reference_positive_finite':valid,
            'proposed_threshold_relative':.005,
            'below_proposed_0_5_percent':relative<.005 if valid else False,
            'threshold_sensitivity':{str(t):relative<t if valid else False for t in (.001,.0025,.005,.01)},
            'gate_effect':'none; aggregate diagnostic can hide localized errors'}


def independent_ce_nll(logits, targets, selected):
    """Separate CE entry point in fp32 on SAME logits; not independent model output."""
    ce=F.cross_entropy(logits.detach().float().reshape(-1,logits.shape[-1]),targets.reshape(-1).to(logits.device),reduction='none')
    return nll_comparison(selected,-ce.reshape_as(selected),scope='selected-logsoftmax NLL versus separate fp32 cross_entropy on the same teacher-forced bf16-head logits; own generated targets including warmup, not golden step-0 training')


@torch.no_grad()
def alignment_controls(logits, targets, *, pad, eos, atol=.05):
    """Real supplied logits, fixed history; corrupt scored target alignment only.

    These are not new autoregressive trajectories or trained-model ablations.
    Controls must be detected on the fixed .05 tokenwise criterion; aggregate
    NLL is reported, not used to relax the numerical replay prerequisite.
    """
    reference=selected_logp_local(logits,targets)
    positive=compare(reference,reference,atol,targets=targets,pad=pad)
    positions=(targets[0,0]==eos).nonzero().flatten()
    if not len(positions):
        return {'status':'FAIL','reason':'no observed end marker; controls unavailable','positive':positive}
    end=int(positions[0])
    if end+1>=targets.shape[-1] or int(targets[0,0,end+1])!=pad:
        return {'status':'FAIL','reason':'end marker lacks following PAD frame','positive':positive}
    shifted=torch.full_like(targets,pad);shifted[...,1:]=targets[...,:-1]
    removed=targets.clone();removed[...,end]=pad
    late=removed.clone();late[...,end+1]=eos
    controls={}
    for name,changed in [('shift_one_frame',shifted),('end_removed',removed),('end_one_frame_late',late)]:
        logp=selected_logp_local(logits,changed)
        controls[name]={'comparison':compare(logp,reference,atol,targets=changed,pad=pad),
                        'nll':nll_comparison(logp,reference,scope='same logits/history; corrupted scored target alignment')}
    return {'status':'PASS' if positive['status']=='PASS' and all(c['comparison']['status']=='FAIL' for c in controls.values()) else 'FAIL',
            'scope':'fixed-logit target corruption; no changed feedback trajectory','positive':positive,'controls':controls}


def selected_logp_local(logits,targets):
    return F.log_softmax(logits.float(),-1).gather(-1,targets.to(logits.device).unsqueeze(-1)).squeeze(-1).cpu()
