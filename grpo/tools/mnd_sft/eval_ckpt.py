"""Decode a checkpoint on a clip list with the shipped decoding; write Ajitesh-format rows plus output WAVs.

Decoding (the shipped setting): greedy, text PAD logit lowered by 2, cfg 1, input end marker at the real Hindi end,
10 s tail, bf16, one clip at a time. CUDA graphs by default (identical tokens to eager, graphs_check.json); --eager
turns them off. A finished clip is kept (OUT/rows_<tag>/<id>.json), so the same command resumes. Several processes
may split the list with --shard i/n; then run --merge once.

    python -m tools.mnd_sft.eval_ckpt --root R --ids ids.txt --out OUT --tag t75 \\
        --references refs_luna.jsonl refs_grok.jsonl [--shard 0/2] [--limit 5]
    python -m tools.mnd_sft.eval_ckpt --root R --ids ids.txt --out OUT --tag t75 --references ... --merge

R holds ckpt/model.safetensors (the checkpoint under test) with ckpt/_upstream/ (codec, tokenizer, config), data200/
and splits/split_v1.tsv. To test another checkpoint make a root whose ckpt/model.safetensors points at it (symlinks
are fine). --references may be left out for clips without references (chrF fields are then omitted).

Row fields follow Ajitesh's results_*.jsonl: id, corpus, group_id, in_dur, raw_text_ids, step_tokens, eos_step,
first_word_step, first_word_t, eos_t, finish_offset_s, text, n_words, chrf_luna, chrf_grok, audio_rms, audio_clipped,
wav_file. first_word_t, eos_t and finish_offset_s use Ajitesh's convention (raw step x 80 ms, so about 0.16 s late);
the *_input fields remove the 2 warmup frames and the text delay and are the physical times since the input started. The WAV keeps the
audio up to the end token plus --tail-after-eos seconds (default 2.0), so the last word is never cut.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from .capture import decode_audio, write_wav, output_frames
from .decode_quality import references
from .grpo_train import words_and_times  # noqa: F401  (kept for callers that want word times)
from .quality import chrf
from .replay import Eager
from .runtime import load, user_codes
from .safety import atomic_json, disk_guard, memory_guard

TAIL_SECONDS = 10
FRAME_RATE = 12.5


@torch.no_grad()
def generate(lm, ci, conditions, user, pad, eager, penalty=2.):
    """Greedy PAD-2 decode keeping the raw text tokens and the output frames (text + audio codes)."""
    from moshi.models import LMGen
    import moshi.models.lm as module
    original = module.CUDAGraphed
    raw, frames = [], []

    def hook(logits):
        logits[..., pad] -= penalty

    try:
        if eager:
            module.CUDAGraphed = Eager
        settings = dict(ci.lm_gen_config)
        settings.update(use_sampling=False, cfg_coef=1, on_text_logits_hook=hook,
                        on_text_hook=lambda x: raw.append(int(x.item())))
        gen = LMGen(lm, condition_tensors=conditions, **settings)
        with gen.streaming(1):
            for s in range(user.shape[-1]):
                out = gen.step(user[..., s:s + 1])
                if out is not None:
                    frames.append(out.detach().cpu())
    finally:
        module.CUDAGraphed = original
    if not frames:
        return raw, None
    joined = torch.cat(frames, -1)
    if joined.shape[1] != 1 + lm.dep_q or bool((joined[:, 1:] < 0).any()):
        raise ValueError('invalid generated audio codes')
    return raw, joined


def make_row(clip, entry, meta, raw, frames, tok, mimi, lm, refs, wav_dir, tail_after_eos):
    pad, eos = tok.pad_id(), tok.eos_id()
    warm, delay = max(lm.delays), lm.delays[0]
    first_end = raw.index(eos) if eos in raw else None
    stop = len(raw) if first_end is None else first_end
    content = [(i, t) for i, t in enumerate(raw[:stop]) if t > pad and t != eos]
    at = lambda step: step / FRAME_RATE                       # Ajitesh's convention (raw step x 80 ms)
    at_in = lambda step: (step - warm - delay) / FRAME_RATE   # physical: warmup frames and text delay removed
    text = tok.decode([t for _, t in content])
    out_end = output_frames(frames, pad, eos)['eos_output_frame']
    keep = None if out_end is None else out_end + int(round(tail_after_eos * FRAME_RATE))
    pcm, rate = decode_audio(mimi, frames, keep, lm.device)
    wav_name = clip + '.wav'
    clipped = write_wav(wav_dir / wav_name, pcm, rate)
    in_dur = entry['duration']
    row = {'id': clip, 'corpus': meta.get('corpus'), 'group_id': meta.get('group_id'), 'in_dur': in_dur,
           'raw_text_ids': raw, 'step_tokens': [[i, t] for i, t in content], 'eos_step': first_end,
           'first_word_step': content[0][0] if content else None,
           'first_word_t': at(content[0][0]) if content else None,
           'eos_t': None if first_end is None else at(first_end),
           'finish_offset_s': None if first_end is None else at(first_end) - in_dur,
           'first_word_t_input': at_in(content[0][0]) if content else None,
           'eos_t_input': None if first_end is None else at_in(first_end),
           'finish_offset_input_s': None if first_end is None else at_in(first_end) - in_dur,
           'text': text, 'n_words': len(text.split()),
           'audio_rms': float(pcm.pow(2).mean().sqrt()) if pcm.numel() else 0., 'audio_clipped': clipped,
           'wav_file': wav_dir.name + '/' + wav_name}
    for name, ref in zip(('luna', 'grok'), refs):
        row['chrf_' + name] = chrf(text, ' '.join(ref[clip])) if text.strip() else 0.
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--ids', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tag', required=True)
    p.add_argument('--references', type=Path, nargs='*', default=[])
    p.add_argument('--shard', default='0/1')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--claim-gib', type=float, default=30.)
    p.add_argument('--tail-after-eos', type=float, default=2.0)
    p.add_argument('--pad-penalty', type=float, default=2.0, help='text PAD logit is lowered by this (shipped: 2)')
    p.add_argument('--eager', action='store_true', help='no CUDA graphs (slow; parity checks only)')
    p.add_argument('--merge', action='store_true', help='merge rows into results_<tag>.jsonl and exit')
    a = p.parse_args()
    rows_dir = a.out / f'rows_{a.tag}'
    ids = [l.split()[0] for l in a.ids.read_text().splitlines() if l.strip()]
    if a.merge:
        rows = [json.loads((rows_dir / (c + '.json')).read_text()) for c in ids if (rows_dir / (c + '.json')).exists()]
        (a.out / f'results_{a.tag}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        print(len(rows), 'of', len(ids), 'rows merged')
        return
    rows_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = a.out / f'wav_{a.tag}'
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for line in (a.root / 'data200/manifest.jsonl').read_text().splitlines():
        r = json.loads(line)
        manifest[r['id']] = r
    meta = {r['clip_id']: r for r in csv.DictReader((a.root / 'splits/split_v1.tsv').open(), delimiter='\t')}
    missing = [c for c in ids if c not in manifest]
    if missing:
        raise ValueError(f'{len(missing)} ids are not in the manifest, e.g. {missing[:3]}')
    refs = references(a.references, ids) if a.references else []
    k, n = map(int, a.shard.split('/'))
    ids = [c for i, c in enumerate(ids) if i % n == k]
    if a.limit:
        ids = ids[:a.limit]
    ci, mimi, lm, tok, conditions = load(a.root, 'cuda')
    pad, warm = tok.pad_id(), max(lm.delays)
    done, t0 = 0, time.time()
    for clip in ids:
        target = rows_dir / (clip + '.json')
        if target.exists():
            continue
        memory_guard(lm.device, a.claim_gib)
        disk_guard(a.out)
        entry = manifest[clip]
        user = user_codes(mimi, a.root / 'data200' / entry['audio'], math.ceil((entry['duration'] + TAIL_SECONDS) * 12.5),
                          warm, lm.device)
        raw, frames = generate(lm, ci, conditions, user, pad, a.eager, a.pad_penalty)
        row = make_row(clip, entry, meta.get(clip, {}), raw, frames, tok, mimi, lm, refs, wav_dir, a.tail_after_eos)
        atomic_json(target, row)
        done += 1
        if done % 10 == 0:
            print(json.dumps({'done': done, 'of': len(ids), 'seconds': round(time.time() - t0)}), flush=True)
    print(json.dumps({'finished': done, 'seconds': round(time.time() - t0)}), flush=True)


if __name__ == '__main__':
    main()
