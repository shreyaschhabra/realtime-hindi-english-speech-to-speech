"""Sampled decodes for best-of-N and for reward training, and the replay bias measurement (V-K1).

Each row keeps what a later update needs: the sampled text tokens on the raw clock,
the model's own audio codes on the same clock, and per-step log-probabilities as the
generator saw them ("live"). Replay feeds those same codes through a training-style
teacher forward and compares.

  live_full / teacher_full          log p(token), temperature 1, no PAD penalty
  live_behaviour / teacher_behaviour  log q(token) under the distribution sampled from:
                                    PAD penalty, then text temperature, then top-k

For reward training, old log-probabilities are to be taken from the TEACHER forward
(ratio exactly 1 at step 0); the bias that leaves is live minus teacher, reported here.

Many workers may share --out: each (clip, sample) is claimed with a lock file.
--parity N checks that top-1 sampling reproduces the greedy decoder before anything else.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .adapters import load as load_adapter
from .capture import generate_capture
from .core import temporal_inputs
from .decode_quality import validate_inputs
from .evaluate import generation_metrics
from .quality import measurements
from .replay import Eager
from .runtime import load, identities, digest, user_codes
from .safety import atomic_json, disk_guard, memory_guard

TAIL_SECONDS = 10
FORMAT = 'mnd-rollout-v1'


def row_seed(seed, clip, index):
    """Different for every clip and sample, independent of processing order."""
    return int(hashlib.sha256(f'{seed}:{clip}:{index}'.encode()).hexdigest()[:15], 16)


def behaviour_logp(logits, tokens, pad, penalty, temperature, top_k):
    """logits [T, V] before any change; returns log q(token), -inf if outside the top-k."""
    x = logits.float().clone()
    x[:, pad] -= penalty
    x /= temperature
    if top_k > 0 and top_k < x.shape[-1]:
        floor = torch.topk(x, top_k, dim=-1).values[:, -1:]
        x = x.masked_fill(x < floor, float('-inf'))
    return F.log_softmax(x, -1).gather(-1, tokens[:, None])[:, 0]


def full_logp(logits, tokens):
    return F.log_softmax(logits.float(), -1).gather(-1, tokens[:, None])[:, 0]


@torch.no_grad()
def rollout(lm, ci, conditions, user, pad, *, temp, temp_text, top_k, top_k_text, penalty=2.):
    """Returns raw text [T], own audio codes [dep_q, T], live log-probabilities."""
    from moshi.models import LMGen
    import moshi.models.lm as module
    original = module.CUDAGraphed
    raw, audio, full, behaviour, pending = [], [], [], [], []

    def logits_hook(logits):
        pending.append(logits[:, 0, 0].detach().float().clone())  # before the penalty
        logits[..., pad] -= penalty

    def text_hook(token):
        t = token.reshape(1).long()
        scores = pending.pop()
        full.append(full_logp(scores, t))
        behaviour.append(behaviour_logp(scores, t, pad, penalty, temp_text, top_k_text))
        raw.append(t)

    try:
        module.CUDAGraphed = Eager
        settings = dict(ci.lm_gen_config)
        settings.update(use_sampling=True, temp=temp, temp_text=temp_text, top_k=top_k, top_k_text=top_k_text,
                        cfg_coef=1, on_text_logits_hook=logits_hook, on_text_hook=text_hook,
                        on_audio_hook=lambda x: audio.append(x.detach().clone()))
        gen = LMGen(lm, condition_tensors=conditions, **settings)
        with gen.streaming(1):
            for s in range(user.shape[-1]):
                gen.step(user[..., s:s + 1])
    finally:
        module.CUDAGraphed = original
    codes = torch.cat(audio, 0).T
    if codes.shape != (lm.dep_q, user.shape[-1]) or bool((codes < 0).any()):
        raise ValueError('own audio codes do not cover every step')
    return torch.cat(raw), codes, {'full': torch.cat(full), 'behaviour': torch.cat(behaviour)}


@torch.no_grad()
def teacher_logits(lm, conditions, user, raw, codes):
    """Training-style forward on the rollout's own text and audio: [T, V]."""
    generated = torch.cat([raw[None], codes], 0)[None]
    inputs = temporal_inputs(lm._get_initial_token(), lm.delays, generated, user)
    summed = lm.fuser.get_sum(conditions) if lm.fuser else None
    cross = lm.fuser.get_cross(conditions) if lm.fuser else None
    _, logits = lm.forward_text(inputs, summed, cross)
    return logits[0, 0].float()


def bias_stats(live, teacher, nonpad):
    """Summary of live minus teacher log-probability, all steps and spoken steps only."""
    out = {}
    delta = (live - teacher).double()
    for name, values in (('all', delta), ('nonpad', delta[nonpad])):
        if not values.numel():
            out[name] = {'n': 0}
            continue
        if not torch.isfinite(values).all():
            raise ValueError('nonfinite log-probability difference')
        a = values.abs().sort().values
        out[name] = {'n': a.numel(), 'mean_signed': float(values.mean()), 'mean_abs': float(a.mean()),
                     'p99_abs': float(a[min(a.numel() - 1, math.ceil(.99 * a.numel()) - 1)]),
                     'max_abs': float(a[-1]), 'share_above_0.05': float((a > .05).float().mean())}
    return out


def claim(path):
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def finished(out, name):
    """A row counts only if it parses and its codes file is intact."""
    path = out / 'rows' / (name + '.json')
    if not path.exists():
        return False
    row = json.loads(path.read_text())
    codes = out / row['codes_file']
    if not codes.is_file() or digest(codes) != row['codes_sha256']:
        raise ValueError('saved codes changed or missing: ' + name)
    return True


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ('root', 'ids', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--references', type=Path, nargs=2, required=True)
    p.add_argument('--adapter', type=Path)
    p.add_argument('--limit', type=int, default=50)
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--seed', type=int, default=1773)
    p.add_argument('--temp', type=float, default=.8)
    p.add_argument('--temp-text', type=float, default=.7)
    p.add_argument('--top-k', type=int, default=250)
    p.add_argument('--top-k-text', type=int, default=25)
    p.add_argument('--parity', type=int, default=2)
    p.add_argument('--pad-penalty', type=float, required=True, help='text PAD logit penalty; no default, must equal the shipped decode (2 or 3)')
    p.add_argument('--adapter-schedule', default='r11a', help="schedule tag stored in the adapter: 'r11a' for the text-only pilots, 'grpo' for GRPO adapters")
    p.add_argument('--adapter-audio-input', default='silence', help="'silence' for the pilots, 'own' for GRPO adapters")
    p.add_argument('--claim-gib', type=float, default=14.)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if a.samples < 1 or a.limit < 1 or a.parity < 1 or a.temp <= 0 or a.temp_text <= 0:
        raise ValueError('positive samples, limit, parity and temperatures required')
    identity = identities(a.root)
    ids, refs, manifest, groups = validate_inputs(a.root, a.ids, a.references)
    ids = ids[:a.limit]
    sampling = {'temp': a.temp, 'temp_text': a.temp_text, 'top_k': a.top_k, 'top_k_text': a.top_k_text,
                'pad_penalty': a.pad_penalty, 'adapter_schedule': a.adapter_schedule, 'adapter_audio_input': a.adapter_audio_input}
    expected = {'format': FORMAT, 'identities': identity, 'ids_sha256': digest(a.ids), 'limit': a.limit,
                'references_sha256': [digest(x) for x in a.references], 'samples': a.samples, 'seed': a.seed,
                'sampling': sampling, 'adapter_sha256': digest(a.adapter) if a.adapter else None,
                'source_sha256': {x.name: digest(x) for x in Path(__file__).parent.glob('*.py')}}
    (a.out / 'rows').mkdir(parents=True, exist_ok=True)
    (a.out / 'codes').mkdir(exist_ok=True)
    run = a.out / 'run.json'
    if claim(a.out / 'run.lock'):
        atomic_json(run, expected)
    for _ in range(600):
        if run.exists():
            break
        import time
        time.sleep(.5)
    if json.loads(run.read_text()) != expected:
        raise ValueError('output belongs to a different run; use a new --out')
    ci, mimi, lm, tok, conditions = load(a.root, a.device)
    pad, eos = tok.pad_id(), tok.eos_id()
    warm, delay = max(lm.delays), lm.delays[0]
    if a.adapter:
        load_adapter(lm, a.adapter, identities=identity, schedule=a.adapter_schedule, audio_input=a.adapter_audio_input)

    def prepare(clip):
        frames = math.ceil((manifest[clip]['duration'] + TAIL_SECONDS) * 12.5)
        return user_codes(mimi, a.root / 'data200' / manifest[clip]['audio'], frames, warm, lm.device)

    for clip in ids[:a.parity]:
        user = prepare(clip)
        greedy = generate_capture(lm, ci, conditions, user, pad, a.pad_penalty)[0]
        top1 = rollout(lm, ci, conditions, user, pad, temp=a.temp, temp_text=a.temp_text, top_k=1, top_k_text=1,
                       penalty=a.pad_penalty)[0]
        if greedy != top1.tolist():
            raise ValueError('top-1 sampling differs from the greedy decoder: ' + clip)
    atomic_json(a.out / f'parity-{os.getpid()}.json', {'status': 'PASS', 'clips': ids[:a.parity]})

    for index in range(a.samples):  # every clip gets sample k before any clip gets k+1
        for clip in ids:
            name = f'{clip}__{index}'
            if not claim(a.out / 'rows' / (name + '.lock')):
                continue
            memory_guard(lm.device, a.claim_gib)
            disk_guard(a.out)
            user = prepare(clip)
            seed = row_seed(a.seed, clip, index)
            torch.manual_seed(seed)
            raw, codes, live = rollout(lm, ci, conditions, user, pad, temp=a.temp, temp_text=a.temp_text,
                                       top_k=a.top_k, top_k_text=a.top_k_text, penalty=a.pad_penalty)
            logits = teacher_logits(lm, conditions, user, raw, codes)
            teacher = {'full': full_logp(logits, raw),
                       'behaviour': behaviour_logp(logits, raw, pad, a.pad_penalty, a.temp_text, a.top_k_text)}
            tokens = raw.tolist()
            row = generation_metrics(tokens, pad, eos, tok.decode, duration=manifest[clip]['duration'],
                                     warm=warm, delay=delay)
            row.update(measurements(row['text'], [r[clip] for r in refs]))
            row['per_reference'] = [measurements(row['text'], [r[clip]]) for r in refs]
            end = tokens.index(eos) if eos in tokens else None
            used = slice(0, len(tokens) if end is None else end + 1)
            nonpad = raw[used] != pad
            inside = torch.isfinite(teacher['behaviour'][used])
            codes_path = a.out / 'codes' / (name + '.pt')
            torch.save(codes.cpu().to(torch.int16), codes_path)
            row.update(clip_id=clip, group_id=groups[clip], sample=index, seed=seed, sampling=sampling,
                       raw_text_tokens=tokens, eos_raw_frame=end,
                       codes_file='codes/' + codes_path.name, codes_sha256=digest(codes_path),
                       logp={k: [round(float(v), 6) for v in live[k][used]] for k in live},
                       teacher_logp={k: [float(v) if math.isfinite(float(v)) else None for v in teacher[k][used]]
                                     for k in teacher},
                       tokens_outside_teacher_top_k=int((~inside).sum()),
                       bias={'full': bias_stats(live['full'][used], teacher['full'][used], nonpad),
                             'behaviour': bias_stats(live['behaviour'][used][inside],
                                                     teacher['behaviour'][used][inside], nonpad[inside])})
            atomic_json(a.out / 'rows' / (name + '.json'), row)
            print(json.dumps({'done': name, 'words': row['word_count']}), flush=True)
    done = sum(finished(a.out, f'{c}__{i}') for c in ids for i in range(a.samples))
    print(json.dumps({'rows': done, 'of': len(ids) * a.samples}), flush=True)


if __name__ == '__main__':
    main()
