"""CPU inspection of saved LoRA deltas; does not modify a training model."""
import torch


def blended_deltas(saved, fraction, *, mode='delta'):
    """Blend saved adapter against zero delta. Factor mode uses zero A AND B.

    The factor baseline is explicit: it is not the random-A/zero-B training
    initialization. Linear factor scaling gives fraction**2 times delta-W.
    """
    if not 0 <= fraction <= 1 or mode not in ('delta','factors'):
        raise ValueError('fraction in [0,1] and mode delta/factors required')
    if saved['format']!='mnd-temporal-lora-v1':
        raise ValueError('unsupported adapter format')
    metadata=saved['metadata']
    scale=metadata['alpha']/metadata['rank']
    state=saved['adapters']
    if not state or any(not k.endswith(('.a','.b')) for k in state):
        raise ValueError('unexpected adapter keys')
    result={}
    for key,a in state.items():
        if not key.endswith('.a'): continue
        b=state[key[:-1]+'b']
        if a.shape[0]!=metadata['rank'] or b.shape[1]!=metadata['rank']:
            raise ValueError('rank mismatch')
        a,b=a.detach().float().cpu(),b.detach().float().cpu()
        result[key[:-2]]=(b@a)*scale*(fraction if mode=='delta' else fraction**2)
    if len(result)*2!=len(state):
        raise ValueError('unpaired adapter factors')
    return result
