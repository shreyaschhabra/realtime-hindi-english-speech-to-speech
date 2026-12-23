"""Adapter-only temporal-transformer LoRA, preserving Moshi's Linear type checks."""
import math
import torch
from torch import nn
from torch.nn.utils import parametrize


class LowRankWeight(nn.Module):
    def __init__(self, weight, rank=16, alpha=16):
        super().__init__()
        if rank < 1 or alpha <= 0:
            raise ValueError('positive rank and alpha required')
        self.scale = alpha / rank
        self.a = nn.Parameter(torch.empty(rank, weight.shape[1], device=weight.device))
        self.b = nn.Parameter(torch.zeros(weight.shape[0], rank, device=weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, base):
        return base + (self.b @ self.a).to(base.dtype) * self.scale


def attach(lm, rank=16, alpha=16):
    """Freeze everything; adapt only Linear weights below lm.transformer."""
    lm.requires_grad_(False)
    names = []
    for name, module in list(lm.transformer.named_modules()):
        if isinstance(module, nn.Linear):
            if parametrize.is_parametrized(module):
                raise ValueError(f'already parametrized: {name}')
            parametrize.register_parametrization(module, 'weight', LowRankWeight(module.weight, rank, alpha))
            names.append(name)
    if not names:
        raise ValueError('no temporal transformer Linear modules found')
    return names


def adapter_state(lm):
    return {k: v.detach().cpu().clone() for k, v in lm.named_parameters() if v.requires_grad}


def save(lm, path, metadata):
    state = adapter_state(lm)
    if not state or any(not k.startswith('transformer.') or '.parametrizations.weight.0.' not in k for k in state):
        raise ValueError('unexpected trainable parameter outside adapters')
    torch.save({'format': 'mnd-temporal-lora-v1', 'metadata': metadata, 'adapters': state}, path)


def load(lm, path, *, identities, schedule, audio_input):
    """Load adapter-only weights, validating the entire payload before mutation.

    Identity/convention checks are mandatory. Population-exclusion checks remain
    the evaluator's responsibility. This does not certify checkpoint parity.
    """
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(saved, dict) or saved.get('format') != 'mnd-temporal-lora-v1':
        raise ValueError('unsupported adapter format')
    meta = saved.get('metadata', {})
    if meta.get('identities') != identities:
        raise ValueError('adapter identity differs')
    if meta.get('schedule') != schedule or meta.get('audio_input') != audio_input:
        raise ValueError('adapter evaluation convention differs')
    rank, alpha = meta.get('rank'), meta.get('alpha')
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError('positive integer adapter rank required')
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('positive finite adapter alpha required')
    modules = [(name, module) for name, module in lm.transformer.named_modules() if isinstance(module, nn.Linear)]
    expected = {}
    for name, module in modules:
        if parametrize.is_parametrized(module, 'weight'):
            layers = module.parametrizations.weight
            if len(layers) != 1 or not isinstance(layers[0], LowRankWeight):
                raise ValueError('unrecognized existing weight parametrization')
        prefix = 'transformer.' + (name + '.' if name else '') + 'parametrizations.weight.0.'
        expected[prefix+'a'] = (rank, module.in_features)
        expected[prefix+'b'] = (module.out_features, rank)
    state = saved.get('adapters')
    if not expected or not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError('adapter keys differ')
    for name, shape in expected.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError('adapter shape differs: ' + name)
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError('nonfinite or nonfloating adapter: ' + name)
        if not torch.isfinite(value.float()).all():
            raise ValueError('adapter overflows float32: ' + name)
    for _, module in modules:
        if parametrize.is_parametrized(module, 'weight'):
            parametrize.remove_parametrizations(module, 'weight', leave_parametrized=False)
    attach(lm, rank, alpha)
    named = dict(lm.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            named[name].copy_(value)
    return meta
