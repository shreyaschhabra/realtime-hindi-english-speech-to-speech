"""Dev-real 401 decode, base vs matched adapter, keeping everything for later scoring.

Same checks, generator settings and quality screen as decode_quality. In addition
each clip saves its text tokens (raw clock), output-clock text frames, end-token
step, all output codes and the output wav. Finished clips are kept, so an
interrupted run continues with the same command. Requires a passing retention
positive-control receipt before the model is loaded.

Without --execute only the CPU preflight runs. --limit N is a smoke on the first
N clips and gives no quality verdict.
"""
import argparse
import json
import math
from pathlib import Path

import torch

from .adapters import attach, load as load_adapter
from .capture import generate_capture, output_frames, decode_audio, write_wav
from .decode_quality import validate_inputs, verify_gate, verify_adapter
from .evaluate import generation_metrics
from .launch import wait_for_card
from .positive_control import check as check_control
from .quality import measurements, screen
from .runtime import load, identities, digest, user_codes
from .safety import atomic_json, team_disk_guard, disk_guard, memory_guard

FORMAT = 'mnd-decode-capture-v1'
TAIL_SECONDS = 10


def contract(a, identity):
    return {'format': FORMAT, 'identities': identity, 'gate_sha256': digest(a.gate),
            'adapter_sha256': digest(a.adapter), 'ids_sha256': digest(a.ids),
            'references_sha256': [digest(p) for p in a.references],
            'control_receipt_sha256': digest(a.control_receipt),
            'source_sha256': {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
            'schedule': a.schedule, 'audio_input': a.audio_input, 'seed': a.seed,
            'limit': a.limit, 'decode': 'greedy, PAD logit -2, cfg 1, bf16, batch 1',
            'tail_seconds': TAIL_SECONDS}


def open_run(out, expected):
    """Create the run directory, or resume it only if nothing that matters changed."""
    path = out / 'run.json'
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError('output belongs to a different run; use a new --out')
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError('output directory is not empty')
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(path, expected)


def finished(arm_dir, clip):
    path = arm_dir / 'rows' / (clip + '.json')
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    for key in ('wav', 'codes'):
        file = arm_dir / row[key + '_file']
        if not file.is_file() or digest(file) != row[key + '_sha256']:
            raise ValueError('saved output changed or missing: ' + clip)
    return row


def prepare(mimi, a, entry, warm, device):
    frames = math.ceil((entry['duration'] + TAIL_SECONDS) * 12.5)
    return user_codes(mimi, a.root / 'data200' / entry['audio'], frames, warm, device)


def decode_clip(lm, ci, mimi, conditions, tok, a, clip, entry, refs, group, arm_dir):
    warm, delay = max(lm.delays), lm.delays[0]
    pad, eos = tok.pad_id(), tok.eos_id()
    user = prepare(mimi, a, entry, warm, lm.device)
    torch.manual_seed(a.seed)
    raw, frames = generate_capture(lm, ci, conditions, user, pad)
    # Output frame j must carry raw token j; otherwise audio and token times cannot be related.
    if frames is not None and frames[0, 0].tolist() != raw[:frames.shape[-1]]:
        raise ValueError('output text frames do not line up with sampled tokens: ' + clip)
    out = output_frames(frames, pad, eos)
    pcm, rate = decode_audio(mimi, frames, out['eos_output_frame'], lm.device)
    for sub in ('rows', 'wav', 'codes'):
        (arm_dir / sub).mkdir(parents=True, exist_ok=True)
    wav_path = arm_dir / 'wav' / (clip + '.wav')
    clipped = write_wav(wav_path, pcm, rate)
    codes_path = arm_dir / 'codes' / (clip + '.pt')
    torch.save(None if frames is None else frames.to(torch.int16), codes_path)
    row = generation_metrics(raw, pad, eos, tok.decode, duration=entry['duration'], warm=warm, delay=delay)
    row.update(measurements(row['text'], [ref[clip] for ref in refs]))
    row['per_reference'] = [measurements(row['text'], [ref[clip]]) for ref in refs]
    raw_end = next((i for i, t in enumerate(raw) if t == eos), None)
    stop = len(raw) if raw_end is None else raw_end
    content = [i for i, t in enumerate(raw[:stop]) if t > pad and t != eos]
    row.update(
        clip_id=clip, group_id=group, input_seconds=entry['duration'],
        raw_text_tokens=raw, warm_frames=warm, text_delay_frames=delay,
        eos_raw_frame=raw_end,
        eos_minus_last_content_frames=None if raw_end is None or not content else raw_end - content[-1],
        first_output_input_step=len(raw) - out['frame_count'],
        **out,
        wav_file='wav/' + wav_path.name, wav_sha256=digest(wav_path), wav_sample_rate=rate,
        wav_seconds=pcm.numel() / rate, wav_clipped_share=clipped,
        codes_file='codes/' + codes_path.name, codes_sha256=digest(codes_path))
    atomic_json(arm_dir / 'rows' / (clip + '.json'), row)
    return row


def zero_adapter_parity(lm, ci, mimi, conditions, tok, a, clips, manifest, rank, alpha):
    """An untrained adapter must change nothing: same text tokens and same codes."""
    from torch.nn.utils import parametrize
    pad, warm = tok.pad_id(), max(lm.delays)

    def one(clip):
        user = prepare(mimi, a, manifest[clip], warm, lm.device)
        torch.manual_seed(a.seed)
        return generate_capture(lm, ci, conditions, user, pad)
    base = [one(c) for c in clips]
    names = attach(lm, rank, alpha)
    try:
        zero = [one(c) for c in clips]
    finally:
        modules = dict(lm.transformer.named_modules())
        for name in names:
            parametrize.remove_parametrizations(modules[name], 'weight', leave_parametrized=False)
    for clip, (t0, f0), (t1, f1) in zip(clips, base, zero):
        same = t0 == t1 and ((f0 is None and f1 is None) or (f0 is not None and f1 is not None and torch.equal(f0, f1)))
        if not same:
            raise ValueError('zero adapter changed the output: ' + clip)
    return {'status': 'PASS', 'clips': clips, 'rank': rank, 'alpha': alpha}


def summarise(arms, ids, references, smoke):
    result = {'status': 'smoke' if smoke else 'complete', 'rows_per_arm': len(ids)}
    for name, rows in arms.items():
        result[name] = {
            'empty': sum(bool(r['empty']) for r in rows.values()),
            'no_end': sum(bool(r['no_end']) for r in rows.values()),
            'wav_seconds': sum(r['wav_seconds'] for r in rows.values())}
    if not smoke:
        base, matched = arms['base'], arms['adapter']
        result['quality_screen'] = screen(base, matched)
        result['quality_screen_by_reference'] = {
            str(path): screen(*[{i: {**r, **r['per_reference'][n]} for i, r in arm.items()} for arm in (base, matched)])
            for n, path in enumerate(references)}
    return result


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ('root', 'gate', 'ids', 'out', 'adapter', 'training-source', 'training-ids', 'control-receipt'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--references', type=Path, nargs=2, required=True)
    p.add_argument('--schedule', default='r11a')
    p.add_argument('--audio-input', default='silence', choices=['silence', 'cached'])
    p.add_argument('--claim-gib', type=float, required=True)
    p.add_argument('--seed', type=int, default=1773)
    p.add_argument('--limit', type=int, default=0, help='smoke: first N clips only, no quality verdict')
    p.add_argument('--parity', type=int, default=2, help='clips for the zero-adapter parity check')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if a.limit < 0 or a.parity < 1:
        raise ValueError('limit must be nonnegative and parity at least one clip')
    gate = verify_gate(a.gate, a.training_source)
    identity = identities(a.root)
    if gate['identities'] != identity:
        raise ValueError('gate identity differs')
    ids, refs, manifest, groups = validate_inputs(a.root, a.ids, a.references)
    if any('/' in i or i.startswith('.') for i in ids):
        raise ValueError('clip ID not usable as a file name')
    saved = torch.load(a.adapter, map_location='cpu', weights_only=True)
    verify_adapter(saved, a, gate, identity)
    check_control(a.control_receipt, a.references, a.root / 'splits/split_v1.tsv')
    if a.limit:
        ids = ids[:a.limit]
    disk = team_disk_guard(a.root.parent)
    # 24 kHz 16-bit mono is 48 kB per second; upper bound for both arms
    wav_bytes = int(sum(manifest[i]['duration'] + TAIL_SECONDS for i in ids) * 48000 * 2)
    if disk['remaining_bytes'] - wav_bytes < 15_000_000_000:
        raise ValueError('saved audio would cross the 15 GB team reserve')
    if not a.execute:
        print(json.dumps({'status': 'CPU_INPUTS_PASS', 'rows': len(ids),
                          'max_wav_bytes': wav_bytes, 'disk': disk}))
        return
    open_run(a.out, contract(a, identity))
    wait_for_card(a.claim_gib)
    ci, mimi, lm, tok, conditions = load(a.root, 'cuda')
    parity = a.out / 'parity.json'
    if not parity.exists():
        meta = saved['metadata']
        atomic_json(parity, zero_adapter_parity(lm, ci, mimi, conditions, tok, a, ids[:a.parity], manifest,
                                                meta['rank'], meta['alpha']))
    arms = {}
    for name, path in (('base', None), ('adapter', a.adapter)):
        arm_dir = a.out / name
        rows = {c: finished(arm_dir, c) for c in ids}
        todo = [c for c in ids if rows[c] is None]
        if todo and path:
            load_adapter(lm, path, identities=identity, schedule=a.schedule, audio_input=a.audio_input)
        team_disk_guard(a.root.parent)
        for n, clip in enumerate(todo, 1):
            disk_guard(a.out)
            memory_guard(lm.device, a.claim_gib)
            rows[clip] = decode_clip(lm, ci, mimi, conditions, tok, a, clip, manifest[clip], refs, groups[clip], arm_dir)
            if n % 25 == 0 or n == len(todo):
                print(json.dumps({'arm': name, 'done': n, 'of': len(todo)}), flush=True)
        arms[name] = rows
    atomic_json(a.out / 'result.json', summarise(arms, ids, a.references, bool(a.limit)))
    print(json.dumps({'status': 'smoke' if a.limit else 'complete', 'result': str(a.out / 'result.json')}))


if __name__ == '__main__':
    main()
