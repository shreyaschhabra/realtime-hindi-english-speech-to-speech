"""Same-id A/B of two English versions of the same Hindi (e.g. fast pass b vs full-thinking pass 2 r), judged one at a time.

    python -m tools.mnd_sft.ab_judge --b golden_v2_b600.jsonl --r golden_v2_r001.jsonl --out ab_r001.json \\
        --judge-url http://127.0.0.1:8100 --model gemma-4-31B-it-qat-w4a16-ct --sw-reward /path/sw_reward.py \\
        [--n 200] [--seed 1773] [--manifest /path/data200/manifest.jsonl] [--split /path/split.tsv]

Rows are Minhaj's schema: {id, hindi: {words}, english, alignments: {fast: [{after_word, en}]}}. Ids present in both files are
paired; --n of them are drawn (seeded). Each side is shown to the SAME strict checklist judge (Ajitesh's sw_reward prompt: Hindi
points, missing/wrong/major types) on its own, with the pieces cut where the row cuts them, no reference English, so the judge
never sees which side is which. Per id: q (0-10 meaning score, 10 = nothing lost), missing, wrong, major errors. Output JSON has
the per-id verdicts and a summary: mean q of each side, paired difference with a 10,000-resample bootstrap 95% interval, ids where
r is better / worse / tied, major-error counts, per-corpus split, and 20 flipped ids for a hand read. The judge is local (an
OpenAI-compatible vLLM server); nothing leaves the node.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

from . import judge_reward as J


def load_rows(path):
    return {r['id']: r for r in map(json.loads, open(path, encoding='utf-8')) if r.get('id')}


def to_item(row, hindi_times):
    words = row['hindi']['words']
    times = hindi_times or [round(0.4 * i + 0.3, 2) for i in range(len(words))]
    chunks = [{'en': p['en'], 'hi_end': max(1, min(int(p['after_word']), len(words)))} for p in row['alignments']['fast']]
    return {'id': row['id'], 'words': words, 'hi_times': times, 'ref': None, 'chunks': chunks}


def summarise(per):
    ids = sorted(per)
    d = np.array([per[i]['r']['q'] - per[i]['b']['q'] for i in ids], float)
    rng = np.random.default_rng(1773)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    maj = lambda side: sum(1 for i in ids if per[i][side]['wrong'] or per[i][side]['missing'])
    out = {'n': len(ids), 'q_b': float(np.mean([per[i]['b']['q'] for i in ids])), 'q_r': float(np.mean([per[i]['r']['q'] for i in ids])),
           'delta_q_r_minus_b': float(d.mean()), 'ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
           'r_better': int((d > 0.5).sum()), 'r_worse': int((d < -0.5).sum()), 'tied_within_0.5': int((abs(d) <= 0.5).sum()),
           'ids_with_any_missing_or_wrong': {'b': maj('b'), 'r': maj('r')}}
    flips = sorted(ids, key=lambda i: -abs(per[i]['r']['q'] - per[i]['b']['q']))[:20]
    out['hand_read_ids'] = flips
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--b', type=Path, required=True)
    p.add_argument('--r', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--judge-url', default='http://127.0.0.1:8100')
    p.add_argument('--model', default='gemma-4-31B-it-qat-w4a16-ct')
    p.add_argument('--sw-reward', type=Path, required=True)
    p.add_argument('--n', type=int, default=200)
    p.add_argument('--seed', type=int, default=1773)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--split', type=Path)
    p.add_argument('--workers', type=int, default=32)
    a = p.parse_args()
    b, r = load_rows(a.b), load_rows(a.r)
    ids = sorted(set(b) & set(r))
    random.Random(a.seed).shuffle(ids)
    ids = ids[:a.n]
    times = {}
    if a.manifest:
        for line in open(a.manifest, encoding='utf-8'):
            row = json.loads(line)
            if row['id'] in set(ids):
                times[row['id']] = [w['end'] for w in row['hi_words']]
    sw = J.load_sw_reward(a.sw_reward)
    client = J.JudgeClient(sw, a.judge_url, a.model, workers=a.workers)
    items = [to_item(rows[i], times.get(i) if times.get(i) and len(times[i]) == len(rows[i]['hindi']['words']) else None)
             for i in ids for rows in (b, r)]
    verdicts = client(items)
    scored = J.score_items(sw, items, verdicts, [True] * len(items))
    per = {}
    for k, i in enumerate(ids):
        for side, s in (('b', scored[2 * k]), ('r', scored[2 * k + 1])):
            per.setdefault(i, {})[side] = {'q': s['q'], 'missing': s['missing'], 'wrong': s['wrong'], 'total': s['total'],
                                           'english': (b if side == 'b' else r)[i]['english']}
    bad = [i for i in per if None in (per[i]['b']['q'], per[i]['r']['q'])]
    for i in bad:
        per.pop(i)
    corp = {}
    if a.split:
        corp = {x['clip_id']: x['corpus'] for x in csv.DictReader(open(a.split, encoding='utf-8'), delimiter='\t')}
    summary = summarise(per) if per else {}
    summary['unparsed_dropped'] = len(bad)
    if corp:
        summary['by_corpus'] = {}
        for c in sorted({corp.get(i, 'outside_split_v1') for i in per}):
            sub = {i: per[i] for i in per if corp.get(i, 'outside_split_v1') == c}
            if len(sub) >= 5:
                s = summarise(sub)
                summary['by_corpus'][c] = {k: s[k] for k in ('n', 'q_b', 'q_r', 'delta_q_r_minus_b', 'ci95')}
    a.out.write_text(json.dumps({'summary': summary, 'per_id': per, 'judge': {'url': a.judge_url, 'model': a.model, 'sw_reward_sha256': sw.SHA256,
                                                                           'cfg': J.CFG_R11A}}, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
