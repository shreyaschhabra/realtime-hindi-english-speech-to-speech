"""Sarvam-style intent / entity score of OUR output audio: ASR text of each arm against the English reference, one judge call
per (arm, clip, reference), using Sarvam's public llm_intent_entity prompt (read from --prompt; not stored in this repo: the
upstream repo has no licence, so it stays a local file). Temperature 0 is sent explicitly (their code never sends it).

    python -m tools.mnd_sft.sarvam_judge --prompt prompt_template.txt --asr base=asr_base.jsonl sft75=asr_sft75.jsonl \\
        --refs refs_gpt-6-luna.jsonl refs_grok-4.7.jsonl --split split.tsv --manifest manifest.jsonl \\
        --judge-url http://127.0.0.1:8100 --model SERVED_NAME --out p0_judge.json [--limit 0]

ASR rows: {id, asr}. Normalisation follows Sarvam's: lowercase, punctuation removed (so '?' is gone, as in their code). The judge
call fails -> the row counts as intent 0, entity 0 and is reported (their code drops failed rows; ours counts them as worst).
Summary: per arm intent pass rate and mean entity score (mean over the two references), paired difference of the second arm
minus the first with a clip bootstrap 95% interval, per corpus, and on the clips whose Hindi has a spoken digit string.
"""
import argparse
import concurrent.futures
import csv
import json
import re
import urllib.request
from pathlib import Path

import numpy as np

from . import digit_reward as D

CONTEXT = 'Hindi speech translated into English speech; names, numbers, dates and phone or account numbers matter.'


def norm(t):
    return re.sub(r'\s+', ' ', re.sub(r"[^\w\s']", ' ', (t or '').lower().replace('-', ' '))).strip()


def call(url, model, system, index, hyp, ref, timeout=300):
    body = {'model': model, 'temperature': 0, 'max_tokens': 900,
            'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': json.dumps({'index': index, 'hypothesis': hyp, 'ground_truth': ref, 'context': CONTEXT})}],
            'response_format': {'type': 'json_object'}, 'chat_template_kwargs': {'enable_thinking': False}}
    req = urllib.request.Request(url.rstrip('/') + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            text = json.loads(r.read())['choices'][0]['message']['content']
        m = re.search(r'\{.*\}', text, re.S)
        v = json.loads(m.group(0))
        return int(v['intent_score']), float(v['entity_score']), None
    except Exception as e:  # a failed call is the worst score, and is counted
        return 0, 0., str(e)[:120]


def ci(x, rng):
    x = np.array(x, float)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)]
    return [round(float(x.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--prompt', type=Path, required=True)
    p.add_argument('--asr', nargs='+', required=True, help='name=file.jsonl, first one is the baseline')
    p.add_argument('--refs', type=Path, nargs='+', required=True)
    p.add_argument('--split', type=Path)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--judge-url', default='http://127.0.0.1:8100')
    p.add_argument('--model', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--workers', type=int, default=32)
    a = p.parse_args()
    system = a.prompt.read_text()
    arms = {}
    for spec in a.asr:
        name, f = spec.split('=', 1)
        arms[name] = {r['id']: r['asr'] for r in map(json.loads, open(f, encoding='utf-8'))}
    refs = []
    for f in a.refs:
        d = {}
        for line in open(f, encoding='utf-8'):
            r = json.loads(line)
            d[r['clip_id']] = ' '.join(r['en_sents'])
        refs.append(d)
    ids = sorted(set.intersection(*[set(v) for v in arms.values()]) & set.intersection(*[set(r) for r in refs]))
    if a.limit:
        ids = ids[:a.limit]
    jobs = [(arm, i, k) for arm in arms for i in ids for k in range(len(refs))]
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        out = list(pool.map(lambda j: call(a.judge_url, a.model, system, 0, norm(arms[j[0]][j[1]]), norm(refs[j[2]][j[1]])), jobs))
    res = {}
    fails = 0
    for (arm, i, k), (it, en, err) in zip(jobs, out):
        res.setdefault(arm, {}).setdefault(i, []).append((it, en))
        fails += err is not None
    corp = {x['clip_id']: x['corpus'] for x in csv.DictReader(open(a.split, encoding='utf-8'), delimiter='\t')} if a.split else {}
    digit_ids = set()
    if a.manifest:
        for line in open(a.manifest, encoding='utf-8'):
            r = json.loads(line)
            if r['id'] in set(ids) and D.hindi_runs([w['w'] for w in r.get('hi_words', [])]):
                digit_ids.add(r['id'])
    per = {arm: {i: (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))) for i, v in d.items()} for arm, d in res.items()}
    rng = np.random.default_rng(1773)
    names = list(arms)
    summary = {'clips': len(ids), 'refs': len(refs), 'failed_calls': fails, 'arms': {}}
    groups = {'all': ids}
    for c in sorted(set(corp.get(i, 'other') for i in ids)):
        groups[c] = [i for i in ids if corp.get(i, 'other') == c]
    if digit_ids:
        groups['clips_with_spoken_digit_string'] = sorted(digit_ids)
    for g, sel in groups.items():
        row = {n: {'intent': round(float(np.mean([per[n][i][0] for i in sel])), 4), 'entity': round(float(np.mean([per[n][i][1] for i in sel])), 4)} for n in names}
        for n in names[1:]:
            row[n]['intent_minus_baseline'] = ci([per[n][i][0] - per[names[0]][i][0] for i in sel], rng)
            row[n]['entity_minus_baseline'] = ci([per[n][i][1] - per[names[0]][i][1] for i in sel], rng)
        summary['arms'][g] = {'n': len(sel), **row}
    a.out.write_text(json.dumps({'summary': summary, 'per_clip': per, 'judge': {'url': a.judge_url, 'model': a.model}}, indent=1) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
