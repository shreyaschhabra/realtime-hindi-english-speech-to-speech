"""Lag robustness variants + blind A/B hand-read sheet (30 random per corpus). Usage: lag_blind.py <eval_dir> <arm_file> <tag> <out>"""
import json, sys, random, re
import numpy as np, sentencepiece as spm
B='/workspace/team'
E, ARM, TAG, OUT = sys.argv[1:5]
tok = spm.SentencePieceProcessor(model_file=B+'/mnd/ckpt/_upstream/tokenizer.model')
load = lambda f: {r['id']: r for r in map(json.loads, open(f))}
base, arm = load(E+'/results_base.jsonl'), load(E+'/'+ARM)
man = {}
for l in open(B+'/mnd/data200/manifest.jsonl'):
    r = json.loads(l)
    if r['id'] in base: man[r['id']] = r
ids = sorted(base)
def words(r):
    ws, cur = [], None
    for step, t in r['step_tokens']:
        p = tok.id_to_piece(t)
        if p.startswith('▁') or cur is None:
            cur = [p.lstrip('▁'), step * .08]; ws.append(cur)
        else: cur[0] += p
    return [w for w in ws if re.search(r'[A-Za-z0-9]', w[0])]   # content words only: dashes/punct-only pieces dropped
def m(r, hw):
    ws = words(r)
    if not ws: return None
    s, e = hw[0]['start'], hw[-1]['end']; n = len(ws); t = np.array([x[1] for x in ws])
    prop = float(np.mean([t[j] - (s + (e - s) * (j + 1) / n) for j in range(n)]))
    return dict(prop=prop, t50=float(t[int(n * .5)] - (s + e) / 2), t90=float(t[min(n - 1, int(n * .9))] - (s + .9 * (e - s))), last=float(t[-1] - e))
rng = np.random.default_rng(1773)
def boot(d):
    d = np.array(d); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    return dict(n=len(d), mean=round(d.mean(), 3), median=round(float(np.median(d)), 3), ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)])
noeos = {c for c in ids if arm[c].get('finish_offset_s') is None}
out = {}
for name, sel in [('all', ids), ('indicvoices', [c for c in ids if base[c]['corpus'] == 'indicvoices']), ('vaani', [c for c in ids if base[c]['corpus'] != 'indicvoices'])]:
    sel = [c for c in sel if c not in noeos]
    rows = [(m(base[c], man[c]['hi_words']), m(arm[c], man[c]['hi_words'])) for c in sel]
    rows = [r for r in rows if r[0] and r[1]]
    out[name] = {k: boot([b[k] - a_[k] if False else a_[k] - b[k] for b, a_ in rows]) for k in ('prop', 't50', 't90', 'last')}
json.dump(out, open(f'{OUT}/lag_{TAG}.json', 'w'), indent=1); print(json.dumps(out, indent=1)); print('excluded no-EOS', len(noeos))
# blind sheet
rnd = random.Random(20261202); key = {}
with open(f'{OUT}/blind_{TAG}.txt', 'w') as f:
    for corp in ('indicvoices', 'vaani'):
        sel = [c for c in ids if (base[c]['corpus'] == 'indicvoices') == (corp == 'indicvoices')]
        for c in rnd.sample(sel, 30):
            flip = rnd.random() < .5; A, Bt = (arm[c]['text'], base[c]['text']) if flip else (base[c]['text'], arm[c]['text'])
            key[c] = 'A=sft' if flip else 'A=base'
            f.write(f"### {c} [{corp}]\nHI: {' '.join(s['hi_text'] for s in man[c]['sentences'])}\nA: {A}\nB: {Bt}\n\n")
json.dump(key, open(f'{OUT}/blind_{TAG}_key.json', 'w'))
