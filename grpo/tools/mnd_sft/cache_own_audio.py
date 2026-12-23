"""Cache the model's own audio for training, replacing silence (train.py --audio-input cached).

  forced  the base model is made to say the TRAINING TARGET text (same tokens, same
          raw frames as the training row); its audio codes for that text are saved.
          Own-audio history and text history then agree.
  free    the base model decodes greedily (PAD-2); its audio goes with its own text,
          which differs from the targets. For comparison only.

One file per clip: {clip_id, identities, generated_raw_clock [1, 1+dep_q, T]}, the
format train.PreparedRows reads. Workers may share --out (exclusive lock per clip).
No audio loss is trained by this; it only changes what the model hears as itself.
"""
import argparse
import json
import math
import os
from pathlib import Path

import torch

from .populations import unique_ids
from .replay import Eager
from .runtime import load, identities, digest, user_codes
from .safety import atomic_json, disk_guard, memory_guard, team_disk_guard
from .targets import content_schedule, schedule_encoder, text_stream
from .train import assert_locked_train
from .gate_policy import completed


@torch.no_grad()
def own_audio(lm, ci, conditions, user, pad, forced=None, eager=True):
    """Greedy PAD-2 decode; forced is [T] text tokens to impose step by step.

    Returns [1, 1+dep_q, T]: text and own audio on the raw clock.
    """
    from moshi.models import LMGen
    import moshi.models.lm as module
    original = module.CUDAGraphed
    text, audio, step = [], [], [0]

    def logits_hook(logits):
        if forced is None:
            logits[..., pad] -= 2.
        else:
            token = int(forced[step[0]])
            logits.fill_(float('-inf'))
            logits[..., token] = 0.
        step[0] += 1

    try:
        if eager:
            module.CUDAGraphed = Eager
        settings = dict(ci.lm_gen_config)
        settings.update(use_sampling=False, cfg_coef=1, on_text_logits_hook=logits_hook,
                        on_text_hook=lambda x: text.append(x.detach().reshape(1).clone()),
                        on_audio_hook=lambda x: audio.append(x.detach().clone()))
        gen = LMGen(lm, condition_tensors=conditions, **settings)
        with gen.streaming(1):
            for s in range(user.shape[-1]):
                gen.step(user[..., s:s + 1])
    finally:
        module.CUDAGraphed = original
    tokens = torch.cat(text)
    codes = torch.cat(audio, 0).T
    if tokens.numel() != user.shape[-1] or codes.shape != (lm.dep_q, user.shape[-1]) or bool((codes < 0).any()):
        raise ValueError('own audio does not cover every step')
    if forced is not None and not torch.equal(tokens.cpu(), forced.cpu()):
        raise ValueError('forced text was not followed')
    return torch.cat([tokens[None], codes], 0)[None]


def forced_text(physical, delay, total, pad):
    """The text row exactly as PreparedRows places it: PAD, then the target stream."""
    stream = torch.full((total,), pad, dtype=torch.long)
    stream[delay:delay + len(physical)] = torch.tensor(physical, dtype=torch.long)
    return stream


def row_frames(duration, physical_length, delay, max_delay):
    return max(math.ceil((duration + 10) * 12.5), physical_length + delay + max_delay + 1)


def claim(path):
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ('root', 'gate', 'ids', 'targets', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--mode', choices=['forced', 'free'], required=True)
    p.add_argument('--schedule', default='r11a')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--claim-gib', type=float, default=14.)
    p.add_argument('--graphs', action='store_true', help='keep CUDA graphs (faster; compare a few clips with eager first)')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    gate = completed(json.loads(a.gate.read_text()))
    identity = identities(a.root)
    if gate['identities'] != identity:
        raise ValueError('gate identity differs')
    ids = unique_ids(a.ids)
    assert_locked_train(ids, a.root / 'splits/split_v1.tsv')
    if a.limit:
        ids = ids[:a.limit]
    wanted = set(ids)

    def read(path):
        out = {}
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                if r['id'] in wanted:
                    if r['id'] in out:
                        raise ValueError('duplicate input ID')
                    out[r['id']] = r
        if set(out) != wanted:
            raise ValueError('missing inputs: ' + str(path))
        return out
    targets, manifest = read(a.targets), read(a.root / 'data200/manifest.jsonl')
    team_disk_guard(a.root.parent)
    a.out.mkdir(parents=True, exist_ok=True)
    run = {'mode': a.mode, 'schedule': a.schedule, 'identities': identity, 'targets_sha256': digest(a.targets),
           'ids_sha256': digest(a.ids), 'limit': a.limit, 'graphs': a.graphs, 'source_sha256': digest(Path(__file__))}
    run_path = a.out / 'run.json'
    if run_path.exists():
        if json.loads(run_path.read_text()) != run:
            raise ValueError('cache belongs to a different run; use a new --out')
    else:
        atomic_json(run_path.with_name(f'run-{os.getpid()}.json'), run)
        os.replace(run_path.with_name(f'run-{os.getpid()}.json'), run_path)
    ci, mimi, lm, tok, conditions = load(a.root, a.device)
    warm, delay, pad = max(lm.delays), lm.delays[0], tok.pad_id()
    encode = schedule_encoder(tok)
    for clip in ids:
        if not claim(a.out / (clip + '.lock')):
            continue
        memory_guard(lm.device, a.claim_gib)
        disk_guard(a.out)
        frames, _ = content_schedule(targets[clip], manifest[clip], encode, a.schedule)
        physical = text_stream(frames, pad, gate['eos_profiles'][0])
        total_input = row_frames(manifest[clip]['duration'], len(physical), delay, warm)
        user = user_codes(mimi, a.root / 'data200' / manifest[clip]['audio'], total_input, warm, lm.device)
        forced = forced_text(physical, delay, user.shape[-1], pad) if a.mode == 'forced' else None
        generated = own_audio(lm, ci, conditions, user, pad, forced, eager=not a.graphs)
        tmp = a.out / f'{clip}.{os.getpid()}.tmp'
        torch.save({'clip_id': clip, 'identities': identity, 'mode': a.mode,
                    'generated_raw_clock': generated.cpu().clone()}, tmp)
        os.replace(tmp, a.out / (clip + '.pt'))
        print(json.dumps({'done': clip, 'frames': generated.shape[-1]}), flush=True)
    have = sum((a.out / (c + '.pt')).is_file() for c in ids)
    print(json.dumps({'cached': have, 'of': len(ids)}), flush=True)


if __name__ == '__main__':
    main()
