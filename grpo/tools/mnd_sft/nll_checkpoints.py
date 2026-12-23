"""Held-out teacher NLL for every saved training step, matched and shuffled; no decoding.

Rows are prepared once and reused for base and all adapters. Each arm is saved as
it finishes, so an interrupted run continues with the same command. The chosen
step is the lowest matched non-PAD NLL (tie: earliest), as declared for the
700-step run; every step is reported.

  python -m tools.mnd_sft.nll_checkpoints --root R --gate G --training-source S \
      --ids eval.txt --targets eval.jsonl --training-ids pilot.txt \
      --matched PILOT/matched EXT/matched --shuffled PILOT/shuffled EXT/shuffled \
      --claim-gib 70 --out DIR [--execute]
"""
import argparse
import csv
import json
import random
from pathlib import Path

import torch

from .adapters import load as load_adapter
from .decode_quality import verify_gate
from .launch import wait_for_card
from .populations import heldout_train, adapter_population_identity
from .runtime import load, identities, digest
from .safety import atomic_json, team_disk_guard, disk_guard, memory_guard
from .train import PreparedRows
from .trainer import row_loss

DEFAULT_STEPS = [100, 200, 300, 400, 500, 600, 700]


def find_adapters(folders, steps):
    """Exactly one adapter-step file per requested step across the given folders."""
    found = {}
    for step in steps:
        hits = [f / f'adapter-step-{step:06d}.pt' for f in folders]
        hits = [h for h in hits if h.is_file()]
        if len(hits) != 1:
            raise ValueError(f'step {step}: expected one checkpoint, found {len(hits)}')
        found[step] = hits[0]
    return found


def check_adapter(saved, *, step, shuffled, identity, gate, schedule, audio_input, training_hashes, heldout_hash):
    meta = saved.get('metadata', {})
    if saved.get('format') != 'mnd-temporal-lora-v1' or meta.get('identities') != identity:
        raise ValueError('adapter identity differs')
    if meta.get('step') != step or meta.get('shuffled_targets') is not shuffled:
        raise ValueError('adapter step or arm differs from its place')
    if meta.get('source_sha256') != gate['source_hashes']:
        raise ValueError('adapter was trained by different source')
    if meta.get('schedule') != schedule or meta.get('audio_input') != audio_input:
        raise ValueError('adapter evaluation convention differs')
    adapter_population_identity(meta, training_hashes, heldout_hash)


def score_arm(lm, rows, ids, groups, conditions, pad, claim_gib):
    out = []
    for clip, row in zip(ids, rows):
        memory_guard(lm.device, claim_gib)
        with torch.no_grad():
            loss, stats = row_loss(lm, row, conditions, pad=pad, report=True)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite eval loss: ' + clip)
        out.append({'clip_id': clip, 'group_id': groups[clip], 'loss': float(loss), **stats})
    return out


def mean_nll(rows, name='nonpad'):
    count = sum(r[name + '_count'] for r in rows)
    return sum(r[name + '_nll_sum'] for r in rows) / count if count else None


def paired_nll(a, b, draws=4000, seed=0):
    """Mean non-PAD NLL of a minus b, resampling whole groups, same rows in both."""
    if [r['clip_id'] for r in a] != [r['clip_id'] for r in b]:
        raise ValueError('unpaired arms')
    buckets = {}
    for x, y in zip(a, b):
        if x['nonpad_count'] != y['nonpad_count']:
            raise ValueError('targets differ between arms: ' + x['clip_id'])
        t = buckets.setdefault(x['group_id'], [0., 0., 0])
        t[0] += x['nonpad_nll_sum']
        t[1] += y['nonpad_nll_sum']
        t[2] += x['nonpad_count']
    units = list(buckets.values())
    rng = random.Random(seed)
    boot = []
    for _ in range(draws):
        s = rng.choices(units, k=len(units))
        n = sum(u[2] for u in s)
        boot.append((sum(u[0] for u in s) - sum(u[1] for u in s)) / n)
    boot.sort()
    return {'delta': mean_nll(a) - mean_nll(b), 'groups': len(units),
            'ci95': [boot[int(.025 * (draws - 1))], boot[int(.975 * (draws - 1))]]}


def summarise(arms, steps):
    base = arms['base']
    table = []
    for step in steps:
        m, s = arms[f'matched-{step}'], arms[f'shuffled-{step}']
        table.append({'step': step,
                      'matched_nonpad': mean_nll(m), 'shuffled_nonpad': mean_nll(s),
                      'matched_pad': mean_nll(m, 'pad'), 'shuffled_pad': mean_nll(s, 'pad'),
                      'matched_minus_base': paired_nll(m, base),
                      'matched_minus_shuffled': paired_nll(m, s)})
    chosen = min(table, key=lambda r: (r['matched_nonpad'], r['step']))
    return {'status': 'complete', 'rows': len(base), 'base_nonpad': mean_nll(base),
            'base_pad': mean_nll(base, 'pad'), 'steps': table,
            'chosen_step': chosen['step'],
            'chosen_beats_shuffled': chosen['matched_minus_shuffled']['ci95'][1] < 0,
            'note': 'teacher agreement only; these rows are now a selection set'}


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ('root', 'gate', 'training-source', 'ids', 'targets', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--training-ids', type=Path, action='append', required=True)
    p.add_argument('--matched', type=Path, nargs='+', required=True)
    p.add_argument('--shuffled', type=Path, nargs='+', required=True)
    p.add_argument('--steps', type=int, nargs='+', default=DEFAULT_STEPS)
    p.add_argument('--schedule', default='r11a')
    p.add_argument('--audio-input', default='silence', choices=['silence', 'cached'])
    p.add_argument('--cache', type=Path)
    p.add_argument('--claim-gib', type=float, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if a.audio_input == 'cached' and a.cache is None:
        p.error('cached mode needs --cache')
    steps = sorted(set(a.steps))
    gate = verify_gate(a.gate, a.training_source)
    identity = identities(a.root)
    if gate['identities'] != identity:
        raise ValueError('gate identity differs')
    split = a.root / 'splits/split_v1.tsv'
    ids = heldout_train(a.ids, a.training_ids, split)
    training_hashes = [digest(x) for x in a.training_ids]
    adapters = {}
    for arm, folders in (('matched', a.matched), ('shuffled', a.shuffled)):
        for step, path in find_adapters(folders, steps).items():
            check_adapter(torch.load(path, map_location='cpu', weights_only=True), step=step,
                          shuffled=arm == 'shuffled', identity=identity, gate=gate, schedule=a.schedule,
                          audio_input=a.audio_input, training_hashes=training_hashes,
                          heldout_hash=digest(a.ids))
            adapters[f'{arm}-{step}'] = path
    team_disk_guard(a.root.parent)
    if not a.execute:
        print(json.dumps({'status': 'CPU_INPUTS_PASS', 'rows': len(ids), 'arms': 1 + len(adapters)}))
        return

    with split.open() as stream:
        groups = {r['clip_id']: r['group_id'] for r in csv.DictReader(stream, delimiter='\t')}
    wanted = set(ids)

    def read(path):
        result = {}
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                if r['id'] in wanted:
                    if r['id'] in result:
                        raise ValueError('duplicate input ID')
                    result[r['id']] = r
        if set(result) != wanted:
            raise ValueError('missing evaluation inputs: ' + str(path))
        return result
    golden, manifest = read(a.targets), read(a.root / 'data200/manifest.jsonl')
    expected = {'identities': identity, 'gate_sha256': digest(a.gate), 'ids_sha256': digest(a.ids),
                'targets_sha256': digest(a.targets), 'schedule': a.schedule, 'audio_input': a.audio_input,
                'steps': steps, 'adapters': {k: digest(v) for k, v in adapters.items()},
                'source_sha256': {x.name: digest(x) for x in Path(__file__).parent.glob('*.py')}}
    run_path = a.out / 'run.json'
    if run_path.exists():
        if json.loads(run_path.read_text()) != expected:
            raise ValueError('output belongs to a different run; use a new --out')
    else:
        a.out.mkdir(parents=True, exist_ok=False)
        atomic_json(run_path, expected)
    wait_for_card(a.claim_gib)
    ci, mimi, lm, tok, conditions = load(a.root, 'cuda')
    prepared = PreparedRows(ids, golden, manifest, a.root, mimi, lm, tok, gate['eos_profiles'][0],
                            a.audio_input, a.cache, a.schedule)
    prepared.cache_identities = identity
    names = ['base'] + list(adapters)
    todo = [n for n in names if not (a.out / (n + '.json')).exists()]
    rows = [prepared[i] for i in range(len(ids))] if todo else []
    for name in todo:
        if name != 'base':
            load_adapter(lm, adapters[name], identities=identity, schedule=a.schedule, audio_input=a.audio_input)
        disk_guard(a.out)
        result = score_arm(lm, rows, ids, groups, conditions, tok.pad_id(), a.claim_gib)
        atomic_json(a.out / (name + '.json'), result)
        print(json.dumps({'arm': name, 'nonpad_nll': mean_nll(result)}), flush=True)
    arms = {n: json.loads((a.out / (n + '.json')).read_text()) for n in names}
    atomic_json(a.out / 'summary.json', summarise(arms, steps))
    print(json.dumps({'status': 'complete', 'summary': str(a.out / 'summary.json')}))


if __name__ == '__main__':
    main()
