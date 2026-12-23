"""Character 4-gram last-sentence retention, definition v1; CPU only."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re


def normalize(text):
    return ' '.join(''.join(c.lower() for c in text if c.isalpha() or c.isdigit() or c.isspace()).split())


def score(text, sentences):
    if not sentences or any(not isinstance(x, str) or not x.strip() for x in sentences):
        raise ValueError('missing or blank reference sentence')
    target = sentences[-1]
    if len(target.split()) < 4:
        target = ' '.join(sentences[-2:])
    tail = ' '.join(text.split()[-math.ceil(1.5 * len(target.split())):])
    target, tail = normalize(target), normalize(tail)
    counts = lambda s: Counter(s[i:i+4] for i in range(len(s)-3))
    ref, hyp = counts(target), counts(tail)
    if not ref:
        raise ValueError('reference target has no character 4-grams')
    return sum((ref & hyp).values()) / sum(ref.values())


def paired(deltas, groups, draws=4000, seed=0):
    if not deltas or set(deltas) != set(groups):
        raise ValueError('empty or unpaired population')
    buckets = {}
    for clip, value in deltas.items():
        buckets.setdefault(groups[clip], []).append(value)
    if len(buckets) < 2:
        raise ValueError('fewer than two independent groups')
    units = list(buckets.values())
    totals = [(sum(x), len(x)) for x in units]
    rng = random.Random(seed)
    boot = []
    for _ in range(draws):
        sample = rng.choices(totals, k=len(totals))
        boot.append(sum(x[0] for x in sample) / sum(x[1] for x in sample))
    boot.sort()
    def quantile(q):
        pos = (len(boot)-1)*q
        lo = int(pos)
        return boot[lo] + (boot[min(lo+1,len(boot)-1)]-boot[lo])*(pos-lo)
    ci = [quantile(.025), quantile(.975)]
    return dict(n=len(deltas), groups=len(units), mean=sum(deltas.values())/len(deltas), ci95=ci,
                pass_retention=ci[0] > -.02, draws=draws, seed=seed)


def prefix_cases(on, off):
    words = lambda t: re.findall(r"[a-z0-9']+", t.lower())
    result = []
    for clip in on:  # preserve saved JSON insertion order, exactly as blindpad.py
        a, b = words(on[clip]['text']), words(off[clip]['text'])
        if len(b)>len(a) and b[:len(a)]==a:
            result.append((clip, 'off'))
        elif len(a)>len(b) and a[:len(b)]==b:
            result.append((clip, 'on'))
    return result


def cut_last_sentence(text):
    """Operational C3 cut: punctuation followed by whitespace; single sentence -> empty."""
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return ' '.join(parts[:-1])


def controls(on, off, refs, groups, excluded=()):
    ids = list(on)
    if set(on) != set(off) or not ids:
        raise ValueError('saved pairs must have identical nonempty IDs')
    def metric(clip, text):
        return sum(score(text, ref[clip]) for ref in refs)/len(refs)
    scores = {mode: {i: metric(i, rows[i]['text']) for i in ids}
              for mode, rows in [('on',on),('off',off)]}
    c1ids = [i for i, direction in prefix_cases(on,off) if direction=='off' and i not in excluded]
    c1 = dict(n=len(c1ids), improved=sum(scores['off'][i]>scores['on'][i] for i in c1ids))
    c1['fraction'] = c1['improved']/len(c1ids) if c1ids else None
    c1['pass'] = bool(c1ids) and c1['fraction'] >= .8
    identical = [i for i in ids if on[i]['text']==off[i]['text']]
    c2 = dict(n=len(identical), nonzero=sum(scores['off'][i]!=scores['on'][i] for i in identical))
    c2['pass'] = bool(identical) and c2['nonzero']==0
    c3 = {}
    for mode, rows in [('on',on),('off',off)]:
        delta = {i:metric(i,cut_last_sentence(rows[i]['text']))-scores[mode][i] for i in ids}
        item = paired(delta,{i:groups[i] for i in ids})
        item['lower_fraction'] = sum(x<0 for x in delta.values())/len(ids)
        item['pass'] = item['lower_fraction']>=.95 and not item['pass_retention']
        c3[mode] = item
    return dict(C1=c1,C2=c2,C3=c3,excluded=list(excluded),
                passed=c1['pass'] and c2['pass'] and all(x['pass'] for x in c3.values()))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--saved',type=Path,required=True)
    p.add_argument('--references',type=Path,nargs=2,required=True)
    p.add_argument('--split',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    paths=[*a.references,a.split,Path(__file__)]
    refs=[]
    for path in a.references:
        rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        ref={r['clip_id']:r['en_sents'] for r in rows}
        if len(ref)!=len(rows): raise ValueError('duplicate reference ID')
        refs.append(ref)
    split=list(csv.DictReader(a.split.open(),delimiter='\t'))
    groups={r['clip_id']:r['group_id'] for r in split}
    if len(groups)!=len(split): raise ValueError('duplicate split ID')
    pairs={}
    for mode in ['default_s1','pad2_greedy']:
        pairs[mode]={}
        for marker in ['on','off']:
            path=a.saved/f'{mode}_marker_{marker}.json'; paths.append(path)
            pairs[mode][marker]=json.loads(path.read_text())['res']
    cases=prefix_cases(**pairs['pad2_greedy']);random.Random(9).shuffle(cases)
    excluded=[cases[i][0] for i in [1,3,25]]
    result={'definition':'retention-v1','C3_cut':'split on whitespace after .!?; drop last segment; single sentence -> empty',
            'inputs':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
            'controls':{mode:controls(**pair,refs=refs,groups=groups,excluded=excluded if mode=='pad2_greedy' else ()) for mode,pair in pairs.items()}}
    result['passed']=all(x['passed'] for x in result['controls'].values())
    a.output.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
