"""CPU-only r11A identity and group-disjoint held-out split preparation.

The raw audio paths are English Bulbul audio, NOT the Hindi conditioning input.
No word timestamps are inferred. Outputs are private frozen experiment inputs.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

SOURCE_SHA256='fa00212384e77edff9173e63330a842bf8424f89be4a0ee1b4c1b0452d9fbe85'


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path):
    result={}
    with path.open() as stream:
        for line in stream:
            row=json.loads(line)
            if row['id'] in result: raise ValueError('duplicate input ID: '+row['id'])
            result[row['id']]=row
    return result


def carve(raw, hindi, split, *, seed=1773, holdout_groups=300, smoke_rows=221, pilot_rows=1565):
    if holdout_groups<1 or smoke_rows<1 or pilot_rows<1: raise ValueError('positive population counts required')
    indexed={r['clip_id']:r for r in split}
    if len(indexed)!=len(split): raise ValueError('duplicate locked split ID')
    other_groups={r['group_id'] for r in split if r['side']!='train'}
    groups={};excluded={}
    for clip in sorted(raw):
        row=indexed.get(clip)
        if row is None: reason='missing_locked_split'
        elif row['side']!='train': reason='not_locked_train'
        elif not row.get('group_id') or row['group_id'] in other_groups: reason='unsafe_group'
        elif clip not in hindi: reason='missing_hindi_manifest'
        else: reason=None
        if reason:
            excluded[reason]=excluded.get(reason,0)+1;continue
        text=raw[clip].get('transcript')
        if not isinstance(text,str) or not text.strip(): raise ValueError('blank r11A transcript: '+clip)
        groups.setdefault(row['group_id'],[]).append(clip)
    if len(groups)<=holdout_groups: raise ValueError('insufficient eligible train groups for disjoint holdout')
    rng=random.Random(seed)
    held=set(rng.sample(sorted(groups),holdout_groups))
    dev=sorted(clip for group in sorted(held) for clip in groups[group])
    train=sorted(clip for group in sorted(groups) if group not in held for clip in groups[group])
    rng.shuffle(train)
    if len(train)<max(smoke_rows,pilot_rows): raise ValueError('insufficient remaining training rows')
    return {'train':train,'heldout_train':dev,'smoke':train[:smoke_rows],'pilot':train[:pilot_rows]}, {
        'seed':seed,'requested_holdout_groups':holdout_groups,'actual_holdout_groups':len(held),
        'heldout_groups':sorted(held),'eligible_groups':len(groups),'actual_holdout_rows':len(dev),
        'actual_train_rows':len(train),'excluded':excluded,
        'policy':'300 groups is an operational choice, not an empirically optimized validation size; never score these IDs as training examples.'}


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--raw',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise ValueError('fresh prepared-output directory required')
    if sha(a.raw)!=SOURCE_SHA256: raise ValueError('r11A source hash differs from confirmed source')
    raw=load_rows(a.raw);hindi=load_rows(a.root/'data200/manifest.jsonl')
    with (a.root/'splits/split_v1.tsv').open() as stream:
        split=list(csv.DictReader(stream,delimiter='\t'))
    lists,report=carve(raw,hindi,split)
    report.update(source_path=str(a.raw),source_sha256=sha(a.raw),source_rows=len(raw),
                  split_sha256=sha(a.root/'splits/split_v1.tsv'),hindi_manifest_sha256=sha(a.root/'data200/manifest.jsonl'),
                  schedule='UNSCHEDULED',scope='population IDs only; selected r11A conversion required before training')
    a.out.mkdir(parents=True)
    for name,ids in lists.items(): (a.out/(name+'.txt')).write_text(''.join(i+'\n' for i in ids))
    selected=set(lists['train']+lists['heldout_train'])
    (a.out/'raw_english_metadata_NOT_TARGETS.jsonl').write_text(''.join(json.dumps(raw[i],ensure_ascii=False)+'\n' for i in sorted(selected)))
    report['output_sha256']={f.name:sha(f) for f in a.out.iterdir() if f.is_file()}
    (a.out/'preparation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
