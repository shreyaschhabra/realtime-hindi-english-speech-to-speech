"""CPU-only target timing audit; no weights or GPU. Writes JSON to stdout."""
import argparse
import collections
import json
from pathlib import Path
from .targets import content_schedule, CONTRACT, schedule_encoder


def distribution(values):
    values=sorted(v for v in values if v is not None)
    if not values:
        return {'n':0}
    def q(p):
        a=(len(values)-1)*p
        i=int(a)
        return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(a-i)
    return {'n':len(values),'min':values[0],'p05':q(.05),'median':q(.5),'p95':q(.95),'max':values[-1]}


def audit(golden, manifest, ids, encode, schedule="fast"):
    rows=[]
    failures=[]
    for clip in ids:
        source=manifest.get(clip,{}).get('source',{})
        parts=source if isinstance(source,list) else [source]
        corpus='+'.join(sorted({part.get('corpus','unknown') for part in parts})) or 'unknown'
        try:
            frames,metrics=content_schedule(golden[clip],manifest[clip],encode,schedule)
            rows.append({'id':clip,'corpus':corpus,**metrics})
        except (ValueError,KeyError,TypeError) as err:
            failures.append({'id':clip,'corpus':corpus,'reason':str(err)})
    keys=('first_token_s','last_token_s','first_minus_hindi_end_s','last_minus_hindi_end_s')
    return {'requested':len(ids),'passed':len(rows),'failed':len(failures),
            'failure_corpus_mix':dict(collections.Counter(f['corpus'] for f in failures)),
            'failure_reasons':dict(collections.Counter(f['reason'] for f in failures)),
            'end_before_input_marker':{
                'denominator':sum(r.get('last_content_before_input_end') is not None for r in rows),
                'count':sum(r.get('last_content_before_input_end') is True for r in rows),
                'missing_duration':sum(r.get('last_content_before_input_end') is None for r in rows)},
            'timing':{k:distribution([r[k] for r in rows]) for k in keys},
            'pacing_letters_per_s':distribution([p['letters_per_s'] for r in rows for p in r['pacing_sanity']]),
            'failures':failures,'rows':rows,'schedule':schedule}


def main():
    import sentencepiece as spm
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    portions={name:(a.root/'golden'/f'{name}.txt').read_text().splitlines() for name in ('trial','pilot')}
    wanted=set().union(*map(set,portions.values()))
    def load(path):
        out={}
        for line in path.open():
            r=json.loads(line)
            if r['id'] in wanted:
                if r['id'] in out:
                    raise ValueError('duplicate ID: '+r['id'])
                out[r['id']]=r
        return out
    golden=load(a.root/'golden/golden_v1_1.jsonl')
    manifest=load(a.root/'data200/manifest.jsonl')
    tok=spm.SentencePieceProcessor(model_file=str(a.root/'ckpt/_upstream/tokenizer.model'))
    print(json.dumps({'contract':CONTRACT,'eos':'not scheduled; requires base replay',
                      'portions':{name:audit(golden,manifest,ids,schedule_encoder(tok)) for name,ids in portions.items()}},indent=2))


if __name__=='__main__':
    main()
