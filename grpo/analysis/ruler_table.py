"""Base-vs-final table on one ruler (dev-real 401). CPU only. Arms are read from existing judged folders;
any arm whose files are missing is skipped and said so."""
import json, os, re, random, collections, csv
T = '/workspace/team'
P = T + '/pbeval_runs'
N = T + '/mnd_shreyas/report_ruler/dev401'
SRC = [('base', N), ('sft75', N), ('sftfull', P + '/dev401'), ('grpo120', P + '/dev401_grpo120')]

def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]

source = {r['id']: r.get('source', '?') for r in jl(T + '/mnd/data200/manifest.jsonl')}
ids = [l.strip() for l in open(T + '/mnd_shreyas/qual/devreal401.txt') if l.strip()]
arms, ent, hindi = {}, {}, {}
for arm, d in SRC:
    try:
        m = {r['sample_id'].split('#')[0]: r for r in jl(d + '/metrics.jsonl') if r['sample_id'].endswith('#' + arm)}
        e = {r['pair_id'].split('#')[0]: r for r in jl(d + '/judge_entity.jsonl') if r['pair_id'].endswith('#' + arm)}
        man = {r['sample_id'].split('#')[0]: r for r in jl(d + '/manifest.jsonl') if r['sample_id'].endswith('#' + arm)}
    except FileNotFoundError as x:
        print('SKIP', arm, x); continue
    if len(m) != 401:
        print('SKIP', arm, 'metrics rows', len(m)); continue
    arms[arm], ent[arm] = m, e
    hindi.update({k: v['hindi'] for k, v in man.items()})
    bad = sum(1 for r in e.values() if not r.get('ok', True))
    print(f"{arm}: metrics {len(m)}, entity rows {len(e)} (not ok {bad}), intent status {dict(collections.Counter(r.get('intent_status') for r in m.values()))}, entity status {dict(collections.Counter(r.get('entity_status') for r in m.values()))}")

def boot(a, b, n=4000, seed=1):
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed); L = len(d)
    s = sorted(sum(d[rng.randrange(L)] for _ in range(L)) / L for _ in range(n))
    return sum(d) / L, s[int(.025 * n)], s[int(.975 * n)]

def val(r, k):
    v = r.get(k)
    if isinstance(v, bool): return float(v)
    return v

KEYS = [('intent kept (share)', lambda r: None if r.get('intent_lost') is None else 1 - float(r['intent_lost'])),
        ('intent_p (mean)', lambda r: r.get('intent_p')),
        ('clips with an entity error', lambda r: val(r, 'entity_fail')),
        ('wrong entities / clip', lambda r: r.get('entity_wrong')),
        ('missing entities / clip', lambda r: r.get('entity_missing')),
        ('invented entities / clip', lambda r: r.get('entity_invented')),
        ('LAAL s', lambda r: r.get('laal_s')),
        ('end offset, audio s', lambda r: r.get('end_offset_audio_s')),
        ('end offset, text s', lambda r: r.get('end_offset_text_s')),
        ('first word s', lambda r: r.get('first_word_text_s')),
        ('words / clip', lambda r: r.get('n_words')),
        ('ended by itself (share)', lambda r: val(r, 'ended')),
        ('UTMOS', lambda r: r.get('utmos'))]

order = [a for a, _ in SRC if a in arms]
print('\n== all 401 | ' + ' | '.join(order))
for name, f in KEYS:
    cells = []
    for a in order:
        v = [f(arms[a][i]) for i in ids]; v = [x for x in v if x is not None]
        cells.append(f"{sum(v) / len(v):.3f} (n={len(v)})" if v else '-')
    print(f"{name:32s} " + ' | '.join(cells))

def paired(a, b, pick, label):
    print(f'\n== paired {b} minus {a}, {label}')
    for name, f in KEYS:
        pr = [(f(arms[a][i]), f(arms[b][i])) for i in pick]
        pr = [(x, y) for x, y in pr if x is not None and y is not None]
        if len(pr) < 20: continue
        m, lo, hi = boot([x for x, _ in pr], [y for _, y in pr])
        print(f"{name:32s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] n={len(pr)}{'  *' if lo > 0 or hi < 0 else ''}")

for a, b in [('base', 'grpo120'), ('base', 'sftfull'), ('base', 'sft75'), ('sft75', 'sftfull'), ('sftfull', 'grpo120')]:
    if a in arms and b in arms: paired(a, b, ids, 'all 401')
if 'base' in arms and 'grpo120' in arms:
    for c in sorted({source.get(i, '?') for i in ids}):
        pick = [i for i in ids if source.get(i, '?') == c]
        paired('base', 'grpo120', pick, f'{c} (n={len(pick)})')

# entity breakdown by the judge's own class: share of mentions rendered correctly
print('\n== entity mentions rendered correctly (present / all mentions the judge listed) | ' + ' | '.join(order))
LAKH = re.compile(r'लाख|करोड़|करोड|lakh|crore', re.I)
tab = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
for a in order:
    for i, r in ent[a].items():
        for e in r.get('entities') or []:
            cls = e.get('ps_class') or '?'
            for key in [cls, 'ALL'] + (['lakh/crore amounts'] if LAKH.search(e.get('hindi_surface') or '') else []):
                tab[key][a][e.get('status')] += 1
for key in sorted(tab, key=lambda k: -sum(tab[k][order[-1]].values())):
    cells = []
    for a in order:
        c = tab[key][a]; n = sum(c.values())
        cells.append(f"{c['present'] / n:.3f} ({c['present']}/{n})" if n else '-')
    print(f"{key:22s} " + ' | '.join(cells))

# clip-level slices by what the Hindi source contains (rule-based tags, same clips for every arm)
SL = {'self-correction cue': r'नहीं नहीं|माफ़ कीजिए|माफ कीजिए|\bसॉरी\b|मेरा मतलब',
      'lakh/crore in source': r'लाख|करोड़|करोड',
      'negation word': r'(^|\s)(नहीं|मत|ना|न)(\s|$|[,।?!])'}
for label, rx in SL.items():
    pick = [i for i in ids if re.search(rx, hindi.get(i, ''))]
    print(f'\n== slice "{label}": {len(pick)} clips | ' + ' | '.join(order))
    if len(pick) < 5: continue
    for name, f in KEYS[:4]:
        cells = []
        for a in order:
            v = [f(arms[a][i]) for i in pick]; v = [x for x in v if x is not None]
            cells.append(f"{sum(v) / len(v):.3f}" if v else '-')
        print(f"{name:32s} " + ' | '.join(cells))
