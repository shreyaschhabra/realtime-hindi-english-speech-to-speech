"""Separate selected-source pilot draw; preserves the original golden population."""
import argparse
import csv
import json
import random
from pathlib import Path
from .prepare_r11a import load_rows, sha
from .convert_r11a import convert_population
from .audit_targets import audit, distribution
from .targets import schedule_encoder


def draw(selected, manifest, split, heldout, *, size=1565, seed=1773):
    indexed={r['clip_id']:r for r in split}
    if len(indexed)!=len(split): raise ValueError('duplicate locked split ID')
    if not heldout or len(heldout)!=len(set(heldout)):
        raise ValueError('heldout IDs must be nonempty and unique')
    if any(i not in indexed or indexed[i]['side']!='train' or not indexed[i]['group_id'] for i in heldout):
        raise ValueError('invalid heldout identity')
    forbidden={r['group_id'] for r in split if r['side']!='train'}
    forbidden.update(indexed[i]['group_id'] for i in heldout)
    candidates=sorted(i for i in selected if i in manifest and i in indexed
                      and indexed[i]['side']=='train' and indexed[i]['group_id']
                      and indexed[i]['group_id'] not in forbidden)
    if size<1 or len(candidates)<size: raise ValueError('insufficient eligible selected-source IDs')
    # No filtering by conversion outcome, target length or timing before drawing.
    return random.Random(seed).sample(candidates,size), len(candidates)


def describe(ids, manifest, split):
    indexed={r['clip_id']:r for r in split}
    duration=[];words=[];by_corpus={}
    for clip in ids:
        row=manifest[clip];d=float(row['duration']);n=len(row['hi_words'])
        if d<=0 or not __import__('math').isfinite(d): raise ValueError('invalid duration')
        duration.append(d);words.append(n)
        corpus=indexed[clip].get('corpus','unknown')
        by_corpus[corpus]=by_corpus.get(corpus,0.)+d
    total=sum(duration)
    return {'rows':len(ids),'duration_s':distribution(duration),'hindi_word_count':distribution(words),
            'total_duration_s':total,'duration_share_by_corpus':{k:v/total for k,v in sorted(by_corpus.items())}}


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ('selected','manifest','split','heldout','golden-ids','tokenizer','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--size',type=int,default=1565);p.add_argument('--seed',type=int,default=1773)
    a=p.parse_args()
    if a.out.exists(): raise ValueError('fresh output directory required')
    selected=load_rows(a.selected);manifest=load_rows(a.manifest)
    with a.split.open() as stream: split=list(csv.DictReader(stream,delimiter='\t'))
    golden=a.golden_ids.read_text().splitlines();heldout=a.heldout.read_text().splitlines()
    if not golden or len(golden)!=len(set(golden)): raise ValueError('invalid golden IDs')
    ids,candidates=draw(selected,manifest,split,heldout,size=a.size,seed=a.seed)
    rows,conversion=convert_population(selected,manifest,ids)
    report={'seed':a.seed,'candidate_count':candidates,'new_population':True,
            'selection_policy':'seeded sample of source-present locked-train IDs, excluding whole heldout and nontrain groups; no conversion-result filtering or replacement',
            'limitation':'new exploratory population after original conversion failure; not a repair or validation of the original population',
            'input_sha256':{str(f):sha(f) for f in (a.selected,a.manifest,a.split,a.heldout,a.golden_ids,a.tokenizer,Path(__file__))},
            'conversion':conversion,'bias_comparison':{'original_golden':describe(golden,manifest,split),
                'new_requested':describe(ids,manifest,split),'new_retained':describe([r['id'] for r in rows],manifest,split)}}
    a.out.mkdir()
    (a.out/'requested_ids.txt').write_text(''.join(i+'\n' for i in ids))
    # Record original IDs as evidence, without changing the source list.
    (a.out/'original_golden_ids.txt').write_bytes(a.golden_ids.read_bytes())
    if conversion['pass_drop_rule']:
        (a.out/'targets.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        (a.out/'ids.txt').write_text(''.join(r['id']+'\n' for r in rows))
        try:
            import sentencepiece as spm
            tok=spm.SentencePieceProcessor(model_file=str(a.tokenizer))
            report['timing']=audit({r['id']:r for r in rows},manifest,[r['id'] for r in rows],schedule_encoder(tok),'r11a')
        except Exception as error:
            report['timing']={'status':'ERROR','reason':str(error)}
    report['output_sha256']={f.name:sha(f) for f in a.out.iterdir() if f.is_file()}
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    summary={k:v for k,v in report.items() if k!='timing'}
    summary['conversion']={k:v for k,v in conversion.items() if k!='failures'}
    if 'timing' in report: summary['timing']={k:v for k,v in report['timing'].items() if k not in ('rows','failures')}
    print(json.dumps(summary,indent=2))
    return 0 if conversion['pass_drop_rule'] and report.get('timing',{}).get('failed')==0 else 1


if __name__=='__main__': raise SystemExit(main())
