"""CPU-only descriptive word differences; never creates equivalences or targets.

SequenceMatcher is used only to describe differences. Exact replacement tests
below are diagnostic and are never used to rescue a timestamp join.
"""
import argparse
from collections import Counter,defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
from .aligned import normalize,surface_words
from .prepare_r11a import load_rows,sha


def rewrite(tokens,source,dest):
    if not source: raise ValueError('nonempty replacement source required')
    out=[];i=0
    while i<len(tokens):
        if tuple(tokens[i:i+len(source)])==source: out.extend(dest);i+=len(source)
        else: out.append(tokens[i]);i+=1
    return out


def differences(examples):
    segments=Counter();clips=defaultdict(set);sole=Counter();original={}
    for clip,left,right in examples:
        if clip in original: raise ValueError('duplicate example')
        original[clip]=(left,right)
        pairs=[]
        for kind,i,j,k,l in SequenceMatcher(a=left,b=right,autojunk=False).get_opcodes():
            if kind=='equal': continue
            pair=(tuple(left[i:j]),tuple(right[k:l]));segments[pair]+=1;clips[pair].add(clip);pairs.append(pair)
        if len(set(pairs))==1: sole[pairs[0]]+=1
    rows=[]
    for pair,count in segments.most_common(40):
        a,b=pair
        source,dest=(a,b) if a else (b,a)
        explained=sum(rewrite(left,source,dest)==rewrite(right,source,dest) for clip in clips[pair] for left,right in [original[clip]])
        rows.append({'selected_tokens':list(a),'timestamp_tokens':list(b),'diff_segments':count,'clips_containing_pair':len(clips[pair]),
                     'clips_with_only_this_diff_pair':sole[pair],'clips_explained_by_this_exact_rewrite_alone':explained,
                     'share_all_failing_clips_explained_alone':explained/len(original)})
    return {'failing_clip_denominator':len(original),'diff_segments_total':sum(segments.values()),'distinct_diff_pairs':len(segments),'top40':rows,
            'definition':'word-level SequenceMatcher for description only; explains-alone applies this single exact contiguous replacement to BOTH token sequences, with no other equivalence or alignment rescue'}


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ('selected','wordts','population-report','out'): p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    if a.out.exists(): raise ValueError('fresh output required')
    selected=load_rows(a.selected);report=json.loads(a.population_report.read_text())
    examples=[];by_reason=Counter()
    for failed in report['conversion']['failures']:
        if failed['reason'] not in ('English normalized word-count mismatch','English same-count ordered-word mismatch'): continue
        i=failed['id'];by_reason[failed['reason']]+=1
        left=[normalize(w) for chunk in selected[i]['chunks'] for w in surface_words(chunk['en'])]
        stamp=json.loads((a.wordts/'out/clips'/f'{i}.json').read_text())
        right=[normalize(w['word']) for w in stamp['words']]
        examples.append((i,left,right))
    result=differences(examples);result['failure_reasons']=dict(by_reason)
    result['punctuation_whitespace_bugfix_only_resolves']=sum(left==right for _,left,right in examples)
    negatives={'wont':('will','not'),'dont':('do','not'),'cant':('cannot',),'isnt':('is','not'),
               'didnt':('did','not'),'doesnt':('does','not'),'hasnt':('has','not'),'wasnt':('was','not'),
               'havent':('have','not'),'couldnt':('could','not'),'arent':('are','not'),'shouldnt':('should','not'),
               'wouldnt':('would','not'),'werent':('were','not'),'hadnt':('had','not')}
    def expand(words): return [piece for word in words for piece in negatives.get(word,(word,))]
    result['proposed_negative_table_only']=dict(negatives)
    result['proposal_analysis_not_population_rerun']={'bugfix_plus_fixed_negative_table_resolves':sum(expand(left)==expand(right) for _,left,right in examples),
        'remaining_English_failures':sum(expand(left)!=expand(right) for _,left,right in examples),
        'warning':'descriptive text-only proposal; no table applied to targets, timestamps or population; timestamp span grouping must be explicit before conversion'}
    result['input_sha256']={str(path):sha(path) for path in [a.selected,a.population_report,Path(__file__)]}
    result['scope']='descriptive CPU analysis only; no equivalence applied to population, no model run'
    a.out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
