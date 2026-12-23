"""Why does longer text-only training break free decoding? Diagnosis only; selects nothing.

Variants of the greedy PAD-2 decode on dev-real clips:
  normal  as in capture.generate_capture (the model hears its own generated audio)
  silent  the model's own audio is forced to silence codes, exactly as in training
Control (shuffled-target) adapters are allowed. For silent runs the generated
text is re-scored by a teacher forward pass built like a training row; the share
of steps whose greedy choice agrees checks that the two paths really match.

Many workers may share one --out: each job is claimed with an exclusive lock file.
"""
import argparse
import json
import math
import os
from pathlib import Path

import torch

from .adapters import load as load_adapter
from .core import temporal_inputs
from .decode_quality import validate_inputs, verify_gate
from .evaluate import generation_metrics
from .quality import measurements
from .replay import Eager
from .runtime import load, identities, digest, user_codes
from .safety import atomic_json, disk_guard, memory_guard

TAIL_SECONDS = 10


def own_silence(silence, delays, dep_q, step):
    """Own-audio codes training fed for raw step `step`: [1, dep_q, 1]."""
    return torch.stack([silence[:, k, max(step - delays[k + 1], 0)] for k in range(dep_q)], 1)[..., None]


@torch.no_grad()
def generate(lm, ci, conditions, user, pad, silence=None):
    from moshi.models import LMGen
    import moshi.models.lm as module
    original = module.CUDAGraphed
    raw = []

    def hook(logits):
        logits[..., pad] -= 2.
    try:
        module.CUDAGraphed = Eager
        settings = dict(ci.lm_gen_config)
        settings.update(use_sampling=False, cfg_coef=1, on_text_logits_hook=hook,
                        on_text_hook=lambda x: raw.append(int(x.item())))
        gen = LMGen(lm, condition_tensors=conditions, **settings)
        with gen.streaming(1):
            for s in range(user.shape[-1]):
                replace = None if silence is None else own_silence(silence, lm.delays, lm.dep_q, s)
                gen.step(user[..., s:s + 1], replace)
        return raw
    finally:
        module.CUDAGraphed = original


@torch.no_grad()
def teacher_agreement(lm, conditions, user, silence, raw, pad):
    """Share of steps where a training-style forward pass picks the generated token."""
    total = user.shape[-1]
    generated = torch.zeros(1, 1 + lm.dep_q, total, dtype=torch.long, device=user.device)
    generated[0, 0] = torch.tensor(raw, device=user.device)
    for k in range(lm.dep_q):
        positions = (torch.arange(total, device=user.device) - lm.delays[k + 1]).clamp_min(0)
        generated[:, k + 1] = silence[:, k, positions]
    inputs = temporal_inputs(lm._get_initial_token(), lm.delays, generated, user)
    summed = lm.fuser.get_sum(conditions) if lm.fuser else None
    cross = lm.fuser.get_cross(conditions) if lm.fuser else None
    _, logits = lm.forward_text(inputs, summed, cross)
    logits = logits[0, 0].float().clone()
    logits[:, pad] -= 2.
    return float((logits.argmax(-1) == generated[0, 0]).float().mean())


def claim(path):
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def parse_variant(text):
    """name=mode or name=mode=adapter_path"""
    parts = text.split('=')
    if len(parts) not in (2, 3) or parts[1] not in ('normal', 'silent') or '/' in parts[0]:
        raise ValueError('variant must be name=normal|silent[=adapter]')
    return parts[0], parts[1], Path(parts[2]) if len(parts) == 3 else None


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ('root', 'gate', 'training-source', 'ids', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--references', type=Path, nargs=2, required=True)
    p.add_argument('--variant', action='append', required=True)
    p.add_argument('--limit', type=int, default=20)
    p.add_argument('--claim-gib', type=float, default=14.)
    p.add_argument('--seed', type=int, default=1773)
    a = p.parse_args()
    variants = [parse_variant(v) for v in a.variant]
    if len({v[0] for v in variants}) != len(variants):
        raise ValueError('variant names must differ')
    gate = verify_gate(a.gate, a.training_source)
    identity = identities(a.root)
    if gate['identities'] != identity:
        raise ValueError('gate identity differs')
    ids, refs, manifest, groups = validate_inputs(a.root, a.ids, a.references)
    ids = ids[:a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(clip, v) for clip in ids for v in variants]  # every variant gets the first clips first
    if all((a.out / f'{v[0]}__{c}.lock').exists() for c, v in jobs):
        return
    ci, mimi, lm, tok, conditions = load(a.root, 'cuda')
    pad, eos = tok.pad_id(), tok.eos_id()
    warm, delay = max(lm.delays), lm.delays[0]
    from torch.nn.utils import parametrize
    current = None
    for clip, (name, mode, adapter) in jobs:
        if not claim(a.out / f'{name}__{clip}.lock'):
            continue
        memory_guard(lm.device, a.claim_gib)
        disk_guard(a.out)
        if adapter != current:
            if adapter is None:
                for module in list(lm.transformer.modules()):
                    if parametrize.is_parametrized(module, 'weight'):
                        parametrize.remove_parametrizations(module, 'weight', leave_parametrized=False)
            else:
                load_adapter(lm, adapter, identities=identity, schedule='r11a', audio_input='silence')
            current = adapter
        entry = manifest[clip]
        frames = math.ceil((entry['duration'] + TAIL_SECONDS) * 12.5)
        with torch.no_grad():
            user = user_codes(mimi, a.root / 'data200' / entry['audio'], frames, warm, lm.device)
            silence = None
            if mode == 'silent':
                size = int(mimi.sample_rate / mimi.frame_rate)
                silence = mimi.encode(torch.zeros(1, 1, size * user.shape[-1], device=lm.device))
        torch.manual_seed(a.seed)
        raw = generate(lm, ci, conditions, user, pad, silence)
        row = generation_metrics(raw, pad, eos, tok.decode, duration=entry['duration'], warm=warm, delay=delay)
        row.update(measurements(row['text'], [ref[clip] for ref in refs]))
        end = next((i for i, t in enumerate(raw) if t == eos), None)
        content = [i for i, t in enumerate(raw[:len(raw) if end is None else end]) if t > pad]
        row.update(variant=name, mode=mode, adapter=str(adapter) if adapter else 'BASE',
                   adapter_sha256=digest(adapter) if adapter else None, clip_id=clip, group_id=groups[clip],
                   raw_text_tokens=raw, eos_raw_frame=end, first_content_frame=content[0] if content else None,
                   last_content_frame=content[-1] if content else None, input_seconds=entry['duration'],
                   teacher_agreement=None if silence is None else
                   teacher_agreement(lm, conditions, user, silence, raw, pad))
        atomic_json(a.out / f'{name}__{clip}.json', row)
        print(json.dumps({'done': name, 'clip': clip[-8:], 'words': row['word_count']}), flush=True)


if __name__ == '__main__':
    main()
