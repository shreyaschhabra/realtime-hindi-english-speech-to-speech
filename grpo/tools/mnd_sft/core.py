"""Temporal-clock replay helpers. Targets use raw LMGen prediction order.

The generated streams already carry the delay pattern on this clock. Hindi
codes enter at t-delay; generated feedback enters at t-1. LMGen substitutes
initial tokens through t <= delay, including during silent warmup.
"""
import torch
import torch.nn.functional as F


def temporal_inputs(initial, delays, generated, user):
    b, kg, t = generated.shape
    if user.shape[0] != b or user.shape[-1] != t or len(delays) != kg + user.shape[1]:
        raise ValueError('incompatible stream shapes')
    result = initial.expand(b, -1, t).clone()
    for k, delay in enumerate(delays):
        for s in range(delay + 1, t):
            result[:, k, s] = generated[:, k, s-1] if k < kg else user[:, k-kg, s-delay]
    return result


def selected_logp(logits, targets):
    return F.log_softmax(logits.float(), -1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def text_loss(logits, targets, valid=None):
    values = -selected_logp(logits, targets)
    if valid is not None:
        values = values[valid]
    if not values.numel():
        raise ValueError('no supervised text positions')
    return values.mean()


def check_logp(actual, expected, atol):
    delta = (actual.detach().float() - expected.detach().float()).abs()
    if not torch.isfinite(delta).all() or float(delta.max()) > atol:
        raise ValueError(f'replay mismatch: max abs logp delta={float(delta.max())}, tolerance={atol}')
    return {'count': delta.numel(), 'max_abs_logp_delta': float(delta.max()), 'mean_abs_logp_delta': float(delta.mean())}
