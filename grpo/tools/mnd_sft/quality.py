"""Explicit sentence quality diagnostics; operational screens, not validated gold."""
from collections import Counter
import math
import re
import statistics
from .retention import score as retention


def sentences(row,schedule):
    text=' '.join(c['en'].strip() for c in row['alignments'][schedule])
    if not text.strip(): raise ValueError('missing reference text')
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+',text) if x.strip()]


def chrf(text,reference):
    # Sentence-level character orders 1..6, beta=2, case sensitive, no spaces.
    hyp=''.join(text.split());ref=''.join(reference.split())
    pairs=[]
    for n in range(1,7):
        h=Counter(hyp[i:i+n] for i in range(len(hyp)-n+1))
        r=Counter(ref[i:i+n] for i in range(len(ref)-n+1))
        if not r: continue
        overlap=sum((h&r).values())
        pairs.append((overlap/sum(h.values()) if h else 0.,overlap/sum(r.values())))
    if not pairs: raise ValueError('reference has no character ngrams')
    precision=sum(x[0] for x in pairs)/len(pairs);recall=sum(x[1] for x in pairs)/len(pairs)
    return 100*5*precision*recall/(4*precision+recall) if precision+recall else 0.


def measurements(text,refs):
    if not refs or any(not r for r in refs): raise ValueError('reference sentences required')
    words=re.findall(r"\w+(?:'\w+)?",text.lower())
    trigrams=Counter(tuple(words[i:i+3]) for i in range(len(words)-2))
    repeated=sum(n-1 for n in trigrams.values())/max(1,len(words)-2)
    lengths=[len(' '.join(ref).split()) for ref in refs]
    if min(lengths)<=0: raise ValueError('empty reference')
    ratio=len(text.split())/statistics.mean(lengths)
    return {'retention':statistics.mean(retention(text,r) for r in refs) if text.strip() else 0.,
            'chrf':statistics.mean(chrf(text,' '.join(r)) for r in refs),
            'length_ratio':ratio,'length_outside':not .7<=ratio<=1.3,
            'repeated_trigram_excess_rate':repeated,'reference_count':len(refs)}


def screen(base,matched):
    if set(base)!=set(matched) or not base: raise ValueError('unpaired quality rows')
    ids=list(base);deltas=[];first=[];last=[]
    for clip in ids:
        a,b=base[clip],matched[clip]
        for key in ('retention','chrf','length_ratio','repeated_trigram_excess_rate'):
            if any(not isinstance(row.get(key),(int,float)) or not math.isfinite(row[key]) for row in (a,b)):
                raise ValueError('missing or nonfinite quality field: '+clip+'/'+key)
        if a.get('reference_count')!=b.get('reference_count') or not a.get('reference_count'):
            raise ValueError('reference population differs')
        if a['group_id']!=b['group_id']: raise ValueError('quality group differs')
        deltas.append(b['retention']-a['retention'])
        if not a.get('empty') and not b.get('empty'):
            for key in ('first_content_minus_input_end_s','last_content_minus_input_end_s'):
                if any(not isinstance(row.get(key),(int,float)) or not math.isfinite(row[key]) for row in (a,b)):
                    raise ValueError('missing nonempty offset: '+clip+'/'+key)
            first.append(b['first_content_minus_input_end_s']-a['first_content_minus_input_end_s'])
            last.append(b['last_content_minus_input_end_s']-a['last_content_minus_input_end_s'])
    mean=lambda values:sum(values)/len(values)
    net_tail=(sum(x<-.25 for x in deltas)-sum(x>.25 for x in deltas))/len(ids)
    chrf_delta=mean([matched[i]['chrf']-base[i]['chrf'] for i in ids])
    outside_delta=mean([int(not .7<=matched[i]['length_ratio']<=1.3)-int(not .7<=base[i]['length_ratio']<=1.3) for i in ids])
    repeated_delta=mean([matched[i]['repeated_trigram_excess_rate']-base[i]['repeated_trigram_excess_rate'] for i in ids])
    from .retention import paired
    groups={i:base[i]['group_id'] for i in ids}
    def interval(field):
        result=paired({i:matched[i][field]-base[i][field] for i in ids},groups)
        result.pop('pass_retention',None)
        return result
    chrf_uncertainty=interval('chrf')
    repeat_uncertainty=interval('repeated_trigram_excess_rate')
    checks={'empty_count_not_worse':sum(bool(matched[i].get('empty')) for i in ids)<=sum(bool(base[i].get('empty')) for i in ids),
            'no_end_count_not_worse':sum(bool(matched[i].get('no_end')) for i in ids)<=sum(bool(base[i].get('no_end')) for i in ids),
            'retention_mean':mean(deltas)>-.01,'retention_net_tail':net_tail<=.01,
            'chrf_damage':chrf_uncertainty['ci95'][1]>=0,'length_outside_share':outside_delta<=.05,
            'repeated_trigrams':repeat_uncertainty['ci95'][0]<=0,
            'median_first_shift':bool(first) and statistics.median(first)>=-1.,
            'median_last_shift':bool(last) and statistics.median(last)<=.5}
    uncertainty=paired(dict(zip(ids,deltas)),{i:base[i]['group_id'] for i in ids})
    uncertainty.pop('pass_retention',None) # obsolete CI rule is not adopted here
    return {'pass':all(checks.values()),'checks':checks,'retention':uncertainty,
            'retention_falls_gt_025':sum(x<-.25 for x in deltas),'retention_rises_gt_025':sum(x>.25 for x in deltas),
            'retention_net_tail_share':net_tail,'chrf_delta':chrf_delta,'length_outside_share_delta':outside_delta,
            'repeated_trigram_excess_rate_delta':repeated_delta,
            'chrf_uncertainty':chrf_uncertainty,'repeated_trigram_uncertainty':repeat_uncertainty,
            'offset_pairs':len(first),'offset_pairs_excluded_empty':len(ids)-len(first),
            'empty_counts':{'base':sum(bool(base[i].get('empty')) for i in ids),'matched':sum(bool(matched[i].get('empty')) for i in ids)},
            'median_first_shift_s':statistics.median(first) if first else None,'median_last_shift_s':statistics.median(last) if last else None,
            'policy':'Operational paired BASE-vs-matched checks; provisional retention rules, no independent validation; separate marginal 95% intervals without multiplicity adjustment; zero chrF/repetition margins are provisional. Fixed reference population; no automatic scale.'}
