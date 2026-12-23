"""Convert selected r11A to exact Hindi-word-anchored targets; no fallback."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from .prepare_r11a import load_rows,sha


def convert(row, manifest):
    words=manifest['hi_words']
    if row['words'] != [w['w'] for w in words]:
        raise ValueError('Hindi word identity mismatch')
    times=row['hi_times']
    if not words or len(times)!=len(words): raise ValueError('missing word times')
    if any(not isinstance(t,(int,float)) or not math.isfinite(t) for t in times):
        raise ValueError('invalid word times')
    if times != [w['end'] for w in words]: raise ValueError('Hindi word time identity mismatch')
    if times != sorted(times): raise ValueError('nonmonotonic word times')
    chunks=row['chunks']
    if not chunks or chunks[-1]['hi_end']!=len(words):
        raise ValueError('missing final Hindi boundary')
    result=[];previous=0
    for chunk in chunks:
        boundary=chunk['hi_end'];text=chunk['en']
        if isinstance(boundary,bool) or not isinstance(boundary,int) or not previous<boundary<=len(words):
            raise ValueError('invalid Hindi chunk boundary')
        if not isinstance(text,str) or not text.strip(): raise ValueError('blank English alignment chunk')
        result.append({'en':text,'after_word':boundary});previous=boundary
    return {'id':row['id'],'hindi':{'words':row['words']},'alignments':{'r11a':result}}


def convert_population(selected, manifest, ids):
    if not ids or len(ids)!=len(set(ids)): raise ValueError('empty or duplicate requested IDs')
    rows=[];dropped=[]
    for clip in ids:
        try:
            if clip not in selected: raise ValueError('missing selected row')
            if clip not in manifest: raise ValueError('missing Hindi manifest row')
            rows.append(convert(selected[clip],manifest[clip]))
        except (KeyError,ValueError,TypeError) as error:
            dropped.append({'id':clip,'reason':str(error)})
    return rows,{'requested':len(ids),'kept':len(rows),'dropped':len(dropped),
                 'drop_fraction':len(dropped)/len(ids),'pass_drop_rule':len(dropped)*10<=len(ids),
                 'failure_reasons':dict(Counter(x['reason'] for x in dropped)), 'failures':dropped,
                 'scope':'conversion validity only; tokenized end-before-marker audit required separately'}


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ['selected','manifest','ids','out']: p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise ValueError('fresh conversion directory required')
    rows,report=convert_population(load_rows(a.selected),load_rows(a.manifest),a.ids.read_text().splitlines())
    report['input_sha256']={str(path):sha(path) for path in [a.selected,a.manifest,a.ids,Path(__file__)]}
    a.out.mkdir(parents=True)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if report['pass_drop_rule']:
        (a.out/'targets.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        (a.out/'ids.txt').write_text(''.join(r['id']+'\n' for r in rows))
    print(json.dumps(report,indent=2))
    return 0 if report['pass_drop_rule'] else 1


if __name__=='__main__': raise SystemExit(main())
