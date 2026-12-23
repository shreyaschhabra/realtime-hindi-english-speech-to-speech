"""Critical audit of an SFT arm vs base on the 401 dev-real (CPU). Usage: audit.py <eval_dir> <arm_file> <arm_tag> <out_dir>.
Paired clip bootstrap (10,000) for every delta; per corpus; judge verdicts joined from Mayookh's entity pass if present."""
import json, re, sys, random, os
from collections import Counter, defaultdict
import numpy as np
import sentencepiece as spm
B='/workspace/team'
E, ARM, TAG, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
tok = spm.SentencePieceProcessor(model_file=B+'/mnd/ckpt/_upstream/tokenizer.model')
load = lambda f: {r['id']: r for r in map(json.loads, open(f))}
base, arm = load(E+'/results_base.jsonl'), load(E+'/'+ARM)
ids = sorted(set(base) & set(arm)); assert len(ids) == 401, len(ids)
man = {}
for l in open(B+'/mnd/data200/manifest.jsonl'):
    r = json.loads(l)
    if r['id'] in base: man[r['id']] = r
ref = {}
for l in open(B+'/mnd/baseline_score_v3/references/refs_gpt-6-luna.jsonl'):
    r = json.loads(l); ref[r['clip_id']] = ' '.join(r['en_sents'])
NUMW = set('zero oh one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand lakh lakhs crore crores million'.split())
DW = 'zero one two three four five six seven eight nine'.split()
def numtoks(t):
    out = []
    for w in re.findall(r"[a-z]+|\d+", t.lower().replace('-', ' ')):
        if w.isdigit(): out += [DW[int(c)] for c in w]
        elif w in NUMW: out.append('zero' if w == 'oh' else w)
    return Counter(out)
def words_times(r):
    ws, cur = [], None
    for step, t in r['step_tokens']:
        p = tok.id_to_piece(t)
        if p.startswith('▁') or cur is None:
            cur = [p.lstrip('▁'), step * 0.08]; ws.append(cur)
        else: cur[0] += p
    return [w for w in ws if w[0]]
def avg_lag(r, m):
    hw = m['hi_words']; ws = words_times(r)
    if not ws or not hw: return None
    s, e = hw[0]['start'], hw[-1]['end']; n = len(ws)
    return float(np.mean([t - (s + (e - s) * (j + 1) / n) for j, (_, t) in enumerate(ws)]))
def trigram_rep(t):
    w = t.lower().split(); g = [tuple(w[i:i+3]) for i in range(len(w) - 2)]
    c = Counter(g); return sum(v - 1 for v in c.values() if v > 1) / max(1, len(g)), max(c.values(), default=0)
judge = defaultdict(dict)
jp = '/workspace/workspace/home/judge401/out/two_step/pred.jsonl'
if os.path.exists(jp):
    for l in open(jp):
        r = json.loads(l); cid, a = r['pair_id'].split('|')
        bad = sum(1 for e in r['entities'] if e.get('status') in ('wrong', 'missing'))
        judge[cid][a] = (bad, len(r['entities']), len(r.get('invented') or []), r['ok'])
def feats(r, m, cid, a):
    t = r['text'] or ''; nt, rt = numtoks(t), numtoks(ref.get(cid, ''))
    rep, mx = trigram_rep(t)
    f = dict(words=r['n_words'], empty=int(r['n_words'] == 0), noeos=int(r.get('eos_step') is None or r.get('finish_offset_s') is None),
             onset=r.get('first_word_t'), finish=r.get('finish_offset_s'), lag=avg_lag(r, m),
             len_ratio=r['n_words'] / max(1, len(ref.get(cid, '').split())), dashes=t.count('—') + t.count('–') + t.count(' - '),
             digits=int(bool(re.search(r'\d', t))), num_recall=(sum((nt & rt).values()) / sum(rt.values())) if rt else None,
             num_extra=sum((nt - rt).values()), rep=rep, loop=int(mx >= 3), deva=int(bool(re.search('[ऀ-ॿ]', t))),
             filler=len(re.findall(r'\b(uh|um|erm)\b', t.lower())), chrf_l=r['chrf_luna'], chrf_g=r['chrf_grok'], rms=r.get('audio_rms'), clip=r.get('audio_clipped'))
    j = judge.get(cid, {}).get('base' if a == 'base' else 'sft25')
    if j and TAG == 'sft25': f.update(ent_err=j[0], ent_n=j[1], invented=j[2])
    elif j and a == 'base': f.update(ent_err=j[0], ent_n=j[1], invented=j[2])
    return f
F = {cid: (feats(base[cid], man[cid], cid, 'base'), feats(arm[cid], man[cid], cid, TAG)) for cid in ids}
corp = {cid: base[cid]['corpus'] for cid in ids}
rng = np.random.default_rng(1773)
def paired(key, sel):
    pr = [(F[c][0][key], F[c][1][key]) for c in sel if F[c][0].get(key) is not None and F[c][1].get(key) is not None]
    if not pr: return None
    a = np.array(pr, float); d = a[:, 1] - a[:, 0]; n = len(d)
    bs = [d[rng.integers(0, n, n)].mean() for _ in range(10000)]
    return dict(n=n, base=round(a[:, 0].mean(), 4), arm=round(a[:, 1].mean(), 4), delta=round(d.mean(), 4),
                ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                arm_better=int((d < 0).sum()) if key in LOWER else int((d > 0).sum()), arm_worse=int((d > 0).sum()) if key in LOWER else int((d < 0).sum()))
LOWER = {'empty', 'noeos', 'onset', 'finish', 'lag', 'rep', 'loop', 'deva', 'filler', 'ent_err', 'invented', 'num_extra', 'dashes'}
KEYS = ['chrf_l', 'chrf_g', 'ent_err', 'invented', 'num_recall', 'num_extra', 'words', 'len_ratio', 'empty', 'noeos', 'onset', 'finish', 'lag',
        'dashes', 'digits', 'rep', 'loop', 'deva', 'filler', 'rms', 'clip']
res = {}
for name, sel in [('all', ids), ('indicvoices', [c for c in ids if corp[c] == 'indicvoices']), ('vaani', [c for c in ids if corp[c] != 'indicvoices'])]:
    res[name] = {k: paired(k, sel) for k in KEYS}
    res[name]['len_outside_0.7_1.3'] = {a: sum(1 for c in sel if not .7 <= F[c][i]['len_ratio'] <= 1.3) for i, a in enumerate(('base', TAG))}
    res[name]['finish_over_5s'] = {a: sum(1 for c in sel if (F[c][i]['finish'] or 99) > 5) for i, a in enumerate(('base', TAG))}
json.dump(res, open(f'{OUT}/audit_{TAG}.json', 'w'), indent=1)
for name in res:
    print('==', name)
    for k, v in res[name].items(): print(' ', k, v)
# clips for hand reading: worst and best by chrF luna per corpus + every entity-worse clip with >=2 more errors + no-EOS
read = []
for cs in ('indicvoices', 'vaani'):
    sel = sorted([c for c in ids if (corp[c] == 'indicvoices') == (cs == 'indicvoices')], key=lambda c: F[c][1]['chrf_l'] - F[c][0]['chrf_l'])
    read += [(cs, 'chrf_worst', c) for c in sel[:4]] + [(cs, 'chrf_best', c) for c in sel[-2:]]
read += [('any', 'entity_worse', c) for c in ids if F[c][1].get('ent_err', 0) - F[c][0].get('ent_err', 0) >= 2][:6]
read += [('any', 'noeos', c) for c in ids if F[c][1]['noeos']]
with open(f'{OUT}/handread_{TAG}.txt', 'w') as f:
    for cs, why, c in read:
        f.write(f"### {c} [{cs}/{why}] chrF luna {F[c][0]['chrf_l']:.1f}->{F[c][1]['chrf_l']:.1f} ent_err {F[c][0].get('ent_err')}->{F[c][1].get('ent_err')}\n")
        f.write('HI: ' + ' '.join(s['hi_text'] for s in man[c]['sentences']) + '\n')
        f.write('REF: ' + ref.get(c, '') + '\nBASE: ' + (base[c]['text'] or '') + '\nSFT: ' + (arm[c]['text'] or '') + '\n\n')
print('handread', len(read))
