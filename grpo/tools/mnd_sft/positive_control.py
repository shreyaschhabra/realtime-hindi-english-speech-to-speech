"""Retention positive control with a fail-closed receipt; CPU only.

Runs retention-v1 controls C1-C3 unchanged on saved marker on/off outputs, and
additionally requires that the cut-last-sentence damage fails the retention
checks the quality gate really applies (quality.screen), which differ from the
interval rule used inside C3. The decoder refuses to run without a passing
receipt made by the same code on the same reference files.

  python -m tools.mnd_sft.positive_control --saved DIR --references A B \
      --split split_v1.tsv --output receipt.json
"""
import argparse
import csv
import json
import random
from pathlib import Path

from .quality import measurements, screen
from .retention import controls, cut_last_sentence, prefix_cases
from .runtime import digest

RECEIPT = 'mnd-retention-control-v1'
CODE = ('retention.py', 'quality.py', 'positive_control.py')
GATE_CHECKS = ('retention_mean', 'retention_net_tail')


def code_hashes():
    return {name: digest(Path(__file__).with_name(name)) for name in CODE}


def gate_rule(rows, refs, groups):
    """Apply the gate's two retention checks to a known-good and a damaged copy."""
    def table(texts):
        result = {}
        for clip, text in texts.items():
            row = measurements(text, [ref[clip] for ref in refs])
            row.update(group_id=groups[clip], empty=False, no_end=False,
                       first_content_minus_input_end_s=0., last_content_minus_input_end_s=0.)
            result[clip] = row
        return result
    base = table({i: r['text'] for i, r in rows.items()})
    cut = table({i: cut_last_sentence(r['text']) for i, r in rows.items()})
    same, damaged = screen(base, base), screen(base, cut)
    unchanged_passes = all(same['checks'][k] for k in GATE_CHECKS)
    damage_fails = not all(damaged['checks'][k] for k in GATE_CHECKS)
    return {'unchanged_passes': unchanged_passes, 'cut_fails': damage_fails,
            'cut_checks': {k: damaged['checks'][k] for k in GATE_CHECKS},
            'cut_mean_delta': damaged['retention']['mean'],
            'cut_net_tail_share': damaged['retention_net_tail_share'],
            'passed': unchanged_passes and damage_fails}


def run(saved, reference_paths, split_path):
    if len(reference_paths) != 2 or len({p.resolve() for p in reference_paths}) != 2:
        raise ValueError('two distinct reference files required')
    inputs, refs = {}, []
    for path in reference_paths:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        ref = {r['clip_id']: r['en_sents'] for r in rows}
        if len(ref) != len(rows):
            raise ValueError('duplicate reference ID')
        refs.append(ref)
    with split_path.open() as stream:
        split = list(csv.DictReader(stream, delimiter='\t'))
    groups = {r['clip_id']: r['group_id'] for r in split}
    if len(groups) != len(split):
        raise ValueError('duplicate split ID')
    pairs = {}
    for mode in ['default_s1', 'pad2_greedy']:
        pairs[mode] = {}
        for marker in ['on', 'off']:
            path = saved / f'{mode}_marker_{marker}.json'
            inputs[path.name] = digest(path)
            pairs[mode][marker] = json.loads(path.read_text())['res']
    cases = prefix_cases(**pairs['pad2_greedy'])
    random.Random(9).shuffle(cases)
    excluded = [cases[i][0] for i in [1, 3, 25]]  # retention-v1: extras read as not in the Hindi
    modes = {}
    for mode, pair in pairs.items():
        item = controls(**pair, refs=refs, groups=groups,
                        excluded=excluded if mode == 'pad2_greedy' else ())
        item['gate_rule'] = {m: gate_rule(rows, refs, groups) for m, rows in pair.items()}
        item['passed'] = item['passed'] and all(x['passed'] for x in item['gate_rule'].values())
        modes[mode] = item
    return {'format': RECEIPT, 'passed': all(x['passed'] for x in modes.values()),
            'code': code_hashes(), 'references': [digest(p) for p in reference_paths],
            'split': digest(split_path), 'saved_outputs': inputs, 'modes': modes}


def check(receipt_path, reference_paths, split_path):
    """Fail closed: anything missing, failed or made from other inputs raises."""
    receipt = json.loads(Path(receipt_path).read_text())
    if receipt.get('format') != RECEIPT or receipt.get('passed') is not True:
        raise ValueError('retention positive control has not passed')
    modes = receipt.get('modes', {})
    if set(modes) != {'default_s1', 'pad2_greedy'} or any(m.get('passed') is not True for m in modes.values()):
        raise ValueError('retention positive control is incomplete')
    if receipt.get('code') != code_hashes():
        raise ValueError('retention control was run with different metric code')
    if sorted(receipt.get('references', [])) != sorted(digest(p) for p in reference_paths):
        raise ValueError('retention control used different references')
    if receipt.get('split') != digest(split_path):
        raise ValueError('retention control used a different split')
    return receipt


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--saved', type=Path, required=True)
    p.add_argument('--references', type=Path, nargs=2, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('receipt exists; choose a new path')
    result = run(a.saved, a.references, a.split)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'passed': result['passed'],
                      'modes': {k: {'C1': v['C1']['pass'], 'C2': v['C2']['pass'],
                                    'C3': {m: x['pass'] for m, x in v['C3'].items()},
                                    'gate_rule': v['gate_rule']} for k, v in result['modes'].items()}}, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
