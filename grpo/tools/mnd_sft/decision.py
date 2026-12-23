"""Prospective paired group-bootstrap screen; never starts another experiment."""
import argparse
import json
import random
from pathlib import Path
from .safety import atomic_json


def screen(report, *, draws=2000, seed=1773):
    if report.get('status')!='complete' or len(report.get('arms',[]))!=3:
        raise ValueError('complete BASE/matched/shuffled evaluation required')
    if draws<100: raise ValueError('at least 100 bootstrap draws required')
    base,matched,shuffled=report['arms']
    if base.get('adapter')!='BASE': raise ValueError('first arm must be BASE')
    arms=[]
    for arm in (base,matched,shuffled):
        rows={r['clip_id']:r for r in arm['rows']}
        if len(rows)!=len(arm['rows']) or not rows: raise ValueError('duplicate/empty arm')
        arms.append(rows)
    if any(set(rows)!=set(arms[0]) for rows in arms): raise ValueError('unpaired arms')
    if len(arms[0])!=report['denominator']: raise ValueError('denominator differs')
    groups={}
    for clip,row in arms[0].items():
        group=row.get('group_id')
        if not group or any(rows[clip].get('group_id')!=group for rows in arms):
            raise ValueError('missing or inconsistent group IDs')
        groups.setdefault(group,[]).append(clip)
    if len(groups)<2: raise ValueError('at least two groups required for uncertainty')
    def nll(rows,ids):
        count=sum(rows[i]['nonpad_count'] for i in ids)
        if count<=0: raise ValueError('no nonPAD tokens')
        return sum(rows[i]['nonpad_nll_sum'] for i in ids)/count
    ids=list(arms[0]);rng=random.Random(seed);keys=list(groups)
    comparisons=[]
    for label,reference in [('base',arms[0]),('shuffled',arms[2])]:
        delta=nll(arms[1],ids)-nll(reference,ids)
        boot=[]
        for _ in range(draws):
            sample=[clip for group in rng.choices(keys,k=len(keys)) for clip in groups[group]]
            boot.append(nll(arms[1],sample)-nll(reference,sample))
        boot.sort()
        ci=[boot[int(.025*(draws-1))],boot[int(.975*(draws-1))]]
        rates={key:sum(int(arms[1][i][key])-int(reference[i][key]) for i in ids)/len(ids) for key in ('empty','no_end')}
        comparisons.append({'reference':label,'nonpad_nll_delta':delta,'paired_group_percentile_95_ci':ci,
                            'rate_deltas':rates,'observed_screen_pass':delta<0 and all(v<=0 for v in rates.values()),
                            'nll_uncertainty_support':ci[1]<0})
    from .quality import screen as quality_screen
    quality=quality_screen(arms[0],arms[1])
    return {'quality':quality,'decision':'ELIGIBLE_FOR_REVIEW' if quality['pass'] and all(c['observed_screen_pass'] and c['nll_uncertainty_support'] for c in comparisons) else 'HOLD',
            'comparisons':comparisons,'groups':len(groups),'denominator':len(ids),'draws':draws,'seed':seed,
            'policy':'Prospective zero-margin operational screen plus 95% NLL interval; no automatic scale-up. Rates are observed only. Intervals are separate, not familywise adjusted.',
            'limitations':'No translation-quality or practical-effect-size threshold established; small group counts limit bootstrap inference.'}


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise ValueError('decision output already exists')
    atomic_json(a.out,screen(json.loads(a.evaluation.read_text())))


if __name__=='__main__': main()
