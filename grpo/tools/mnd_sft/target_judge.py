"""How good are the TARGET texts of different training sets? Same strict checklist judge, same prompt, seeded random samples.

    python -m tools.mnd_sft.target_judge --set sft75=rows75.jsonl --set golden=freeze_v1.jsonl --set sft_full=rows_r2.jsonl \\
        --manifest data200/manifest.jsonl --n 150 --out target_judge.json --items-only
    ... --judge-url http://127.0.0.1:8031 --model g31 --sw-reward sw_reward.py        # with the judge

Rows are the trainer's jsonl ({id, target_text, ...}); the Hindi words come from the manifest (hi_words) or, for ids not in it,
from the row if it has 'hindi'. Each target is shown ALONE (single chunk, no reference English) to the strict checklist judge
(meaning only, no timing). Per set: mean q (0-10), share of clips with any missing or wrong item, exact digit-string rate on the
clips whose Hindi has a >=4 digit run (digit_reward), and style rates (dash, digit characters). Pairwise differences use a clip
bootstrap on the ids both sets contain (when >= 100 overlap) and an unpaired bootstrap otherwise; per corpus when --split is given.
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import numpy as np

from . import digit_reward as D


def load(path):
    return {r['id']: r for r in map(json.loads, open(path, encoding='utf-8')) if r.get('id') and r.get('target_text')}


def boot_diff(a, b, paired, seed=1773):
    rng = np.random.default_rng(seed)
    if paired:
        d = np.asarray(a, float) - np.asarray(b, float)
        m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        mean = d.mean()
    else:
        a, b = np.asarray(a, float), np.asarray(b, float)
        m = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(10000)]
        mean = a.mean() - b.mean()
    return {'diff': float(mean), 'ci95': [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], 'paired': paired, 'n': len(a)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', action='append', required=True, help='name=rows.jsonl (repeat)')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--split', type=Path)
    p.add_argument('--n', type=int, default=150)
    p.add_argument('--seed', type=int, default=1773)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--items-only', action='store_true')
    p.add_argument('--judge-url', default='http://127.0.0.1:8031')
    p.add_argument('--model', default='g31')
    p.add_argument('--sw-reward', type=Path)
    p.add_argument('--workers', type=int, default=24)
    a = p.parse_args()
    man = {r['id']: r for r in map(json.loads, open(a.manifest, encoding='utf-8'))}
    sets = {}
    for spec in a.set:
        name, path = spec.split('=', 1)
        sets[name] = load(path)
    corp = {}
    if a.split:
        corp = {x['clip_id']: x['corpus'] for x in csv.DictReader(open(a.split, encoding='utf-8'), delimiter='\t')}
    draws = {}
    for name, rows in sets.items():
        ids = sorted(i for i in rows if i in man and man[i].get('hi_words'))
        random.Random(a.seed).shuffle(ids)
        draws[name] = ids[:a.n]
    # extra: all ids both of a pair contain, up to n, for the paired comparison
    names = list(sets)
    pair_ids = {}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            common = sorted(set(sets[x]) & set(sets[y]) & {k for k in man if man[k].get('hi_words')})
            random.Random(a.seed + 1).shuffle(common)
            pair_ids[f'{x}|{y}'] = common[:a.n]
    need = {}
    for name in names:
        for i in draws[name] + [k for key, v in pair_ids.items() if name in key.split('|') for k in v]:
            need[(name, i)] = sets[name][i]['target_text']
    items, keys = [], []
    for (name, i), text in sorted(need.items()):
        words = [w['w'] for w in man[i]['hi_words']]
        items.append({'id': f'{name}|{i}', 'words': words, 'hi_times': [w['end'] for w in man[i]['hi_words']], 'ref': None,
                      'chunks': [{'en': text, 'hi_end': len(words)}]})
        keys.append((name, i))
    if a.items_only or not a.sw_reward:
        a.out.write_text(json.dumps({'n_items': len(items), 'overlap': {k: len(v) for k, v in pair_ids.items()},
                                     'draws': {k: len(v) for k, v in draws.items()}}, indent=1) + '\n')
        print(len(items), 'items;', {k: len(v) for k, v in pair_ids.items()}, 'overlap ids per pair (capped at n)')
        return
    from . import judge_reward as J
    sw = J.load_sw_reward(a.sw_reward)
    scored = J.score_items(sw, items, J.JudgeClient(sw, a.judge_url, a.model, workers=a.workers)(items), [True] * len(items))
    q = {k: s for k, s in zip(keys, scored)}
    report = {'judge': {'url': a.judge_url, 'model': a.model}, 'unparsed': sum(s['q'] is None for s in scored), 'sets': {}, 'pairs': {}}
    for name in names:
        ids = [i for i in draws[name] if q[(name, i)]['q'] is not None]
        texts = [sets[name][i]['target_text'] for i in ids]
        dig = [D.score([w['w'] for w in man[i]['hi_words']], sets[name][i]['target_text']) for i in ids]
        dig = [d['exact'] for d in dig if d]
        entry = {'n': len(ids), 'q_mean': float(np.mean([q[(name, i)]['q'] for i in ids])),
                 'any_missing_or_wrong': float(np.mean([bool(q[(name, i)]['missing'] or q[(name, i)]['wrong']) for i in ids])),
                 'digit_clips': len(dig), 'digit_exact': float(np.mean(dig)) if dig else None,
                 'dash_rate': float(np.mean([bool(re.search('[—–]', t)) for t in texts])),
                 'digit_char_rate': float(np.mean([bool(re.search(r'\d', t)) for t in texts]))}
        by = {}
        for i in ids:
            by.setdefault(corp.get(i, 'other'), []).append(q[(name, i)]['q'])
        entry['q_by_corpus'] = {c: {'n': len(v), 'q_mean': float(np.mean(v))} for c, v in sorted(by.items()) if len(v) >= 5}
        report['sets'][name] = entry
    for key, ids in pair_ids.items():
        x, y = key.split('|')
        ok = [i for i in ids if q[(x, i)]['q'] is not None and q[(y, i)]['q'] is not None]
        if len(ok) >= 100:
            report['pairs'][key] = boot_diff([q[(x, i)]['q'] for i in ok], [q[(y, i)]['q'] for i in ok], True)
        else:
            report['pairs'][key] = boot_diff([q[(x, i)]['q'] for i in draws[x] if q[(x, i)]['q'] is not None],
                                             [q[(y, i)]['q'] for i in draws[y] if q[(y, i)]['q'] is not None], False)
            report['pairs'][key]['note'] = f'only {len(ok)} shared ids; unpaired draw used'
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
