"""P0 report: score the ASR of our output audio against the references, arms vs the first arm (the baseline).

    python -m tools.mnd_sft.p0_report --arms base=asr_base.jsonl sft1=asr_sft1.jsonl [--rows base=results_base.jsonl sft1=results_sft1.jsonl] \\
        --ids devreal401.txt --manifest data200/manifest.jsonl --split split.tsv --refs refs_luna.jsonl refs_grok.jsonl [--out p0.json]

ASR files come from p0_asr.py (Whisper large-v3, word times): {id, asr, words:[[w,start,end],...]}. For each arm and corpus: ASR-chrF++
and ASR-BLEU (two normalisations: plain, and digits spelled as digit words on both sides, because the references spell numbers),
start lag (first word start), end offset (last word end minus Hindi end), LAAL, exact share of spoken digit strings, and the
paired difference to the baseline with a clip bootstrap 95% interval. With --rows (eval_ckpt results) the end offset is also given
with the audio cut 0.3 s after the model's own end token. Needs sacrebleu and numpy.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

from . import digit_reward as D

DW = 'zero one two three four five six seven eight nine'.split()


def plain(t):
    return ' '.join(re.sub(r"[^a-z0-9' ]", ' ', t.lower().replace('-', ' ')).split())


def spelled(t):
    t = re.sub(r'\d+', lambda m: ' ' + ' '.join(DW[int(c)] for c in m.group(0)) + ' ', t.lower().replace('-', ' '))
    return ' '.join(re.sub(r"[^a-z' ]", ' ', t).split())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arms', nargs='+', required=True)
    p.add_argument('--rows', nargs='*', default=[])
    p.add_argument('--ids', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--refs', type=Path, nargs=2, required=True)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    ids = [l.split()[0] for l in a.ids.read_text().splitlines() if l.strip()]
    man = {}
    for line in open(a.manifest, encoding='utf-8'):
        r = json.loads(line)
        if r['id'] in set(ids):
            man[r['id']] = r
    refs = []
    for f in a.refs:
        d = {}
        for line in open(f, encoding='utf-8'):
            r = json.loads(line)
            d[r['clip_id']] = ' '.join(r['en_sents'])
        refs.append(d)
    corp = {x['clip_id']: x['corpus'] for x in csv.DictReader(open(a.split, encoding='utf-8'), delimiter='\t')}
    asr = {n: {r['id']: r for r in map(json.loads, open(f, encoding='utf-8'))} for n, f in (s.split('=', 1) for s in a.arms)}
    rows = {n: {r['id']: r for r in map(json.loads, open(f, encoding='utf-8'))} for n, f in (s.split('=', 1) for s in a.rows)}
    names = list(asr)
    chrf, ids = CHRF(word_order=2), [c for c in ids if all(c in asr[n] for n in names)]

    def metrics(n, c):
        r = asr[n][c]
        hw = man[c]['hi_words']
        src_end, X = hw[-1]['end'], man[c]['duration']
        ws = r['words']
        out = {}
        for tag, fn in (('plain', plain), ('spelled', spelled)):
            hyp = fn(r['asr'])
            out['chrf_' + tag] = float(np.mean([chrf.sentence_score(hyp, [fn(refs[k][c])]).score for k in (0, 1)]))
            out['bleu_' + tag] = float(np.mean([BLEU(effective_order=True).sentence_score(hyp, [fn(refs[k][c])]).score for k in (0, 1)]))
        starts, ends = [w[1] for w in ws], [w[2] for w in ws]
        out['start'] = starts[0] if ws else None
        out['end'] = ends[-1] - src_end if ws else None
        if n in rows and rows[n].get(c, {}).get('eos_t_input') is not None and ws:
            cut = [w for w in ws if w[1] <= rows[n][c]['eos_t_input'] + 0.3]
            out['end_cut'] = cut[-1][2] - src_end if cut else None
        if ws:
            Y, L = len(ws), max(len(ws), len(refs[0][c].split()))
            tau = next((i + 1 for i, s in enumerate(starts) if s >= X), Y)
            out['laal'] = float(np.mean([starts[i] - i * X / L for i in range(tau)]))
        s = D.score([w['w'] for w in hw], r['asr'])
        out['digits'] = None if s is None else s['matched']
        return out

    M = {n: {c: metrics(n, c) for c in ids} for n in names}
    rng = np.random.default_rng(1773)

    def ci(x):
        x = np.array(x, float)
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)]
        return [round(float(x.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]

    keys = ['chrf_plain', 'bleu_plain', 'chrf_spelled', 'bleu_spelled', 'start', 'end', 'end_cut', 'laal', 'digits']
    report = {}
    for g, sel in (('all', ids), ('indicvoices', [c for c in ids if corp.get(c) == 'indicvoices']), ('vaani', [c for c in ids if corp.get(c) == 'vaani_transcribed'])):
        if not sel:
            continue
        report[g] = {'n': len(sel)}
        for n in names:
            report[g][n] = {k: round(float(np.mean([M[n][c][k] for c in sel if M[n][c].get(k) is not None])), 3)
                            for k in keys if any(M[n][c].get(k) is not None for c in sel)}
            if n != names[0]:
                report[g][n]['minus_' + names[0]] = {k: ci([M[n][c][k] - M[names[0]][c][k] for c in sel if M[n][c].get(k) is not None and M[names[0]][c].get(k) is not None])
                                                    for k in keys if k != 'digits'}
    text = json.dumps(report, indent=1)
    if a.out:
        a.out.write_text(text + '\n')
    for g, v in report.items():
        print('==', g, v['n'])
        for n in names:
            print(' ', n, {k: x for k, x in v[n].items() if k != 'minus_' + names[0]})
            if 'minus_' + names[0] in v[n]:
                print('   minus', names[0], {k: x for k, x in v[n]['minus_' + names[0]].items()})


if __name__ == '__main__':
    main()
