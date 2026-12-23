"""Freeze the accepted Pilot A smoke/eval lists and full heldout exclusions."""
import argparse
import csv
import json
import random
from pathlib import Path
from .runtime import digest
from .prepare_r11a import load_rows
from .convert_r11a import convert_population
from .populations import unique_ids,heldout_train
from .safety import atomic_json


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ('root','pilot-ids','requested-ids','targets','heldout-ids','selected','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();ids=unique_ids(a.pilot_ids);full=unique_ids(a.heldout_ids)
    expected={a.pilot_ids:'a7fcc8cbffa84da8e8e9b8225d69385bd7d19a57075f1460c6ce15947b5eff1b',
              a.targets:'7eba1695dc067c3afda2a705e55517cb12ce7e3fa7eefd164d45e925761d745e',
              a.heldout_ids:'94393e07f169afe8e2d4a439658ab55975dfa1626dc61b0ca9a2422cedebe3cb'}
    if len(ids)!=1411 or len(full)!=881 or any(digest(k)!=v for k,v in expected.items()):
        raise ValueError('frozen population identity differs')
    a.out.mkdir(exist_ok=False,parents=True)
    smoke=random.Random(1773).sample(ids,221)
    (a.out/'smoke.txt').write_text(''.join(i+'\n' for i in smoke))
    split=a.root/'splits/split_v1.tsv'
    heldout_train(a.heldout_ids,[a.pilot_ids,a.out/'smoke.txt'],split)
    rows,conversion=convert_population(load_rows(a.selected),load_rows(a.root/'data200/manifest.jsonl'),full)
    if len(rows)!=814 or not conversion['pass_drop_rule']: raise ValueError('heldout conversion population differs')
    (a.out/'eval.txt').write_text(''.join(r['id']+'\n' for r in rows))
    (a.out/'eval_targets.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    frozen=a.root/'splits/codex_dev_real_v1.tsv'
    dev=list(csv.DictReader(frozen.open(),delimiter='\t'))
    if len(dev)!=401 or len({r['clip_id'] for r in dev})!=401: raise ValueError('dev-real population differs')
    (a.out/'quality_ids.txt').write_text(''.join(r['clip_id']+'\n' for r in dev))
    inputs=[a.pilot_ids,a.requested_ids,a.targets,a.heldout_ids,a.selected,split,frozen,a.root/'data200/manifest.jsonl',Path(__file__)]
    outputs=list(a.out.iterdir())
    receipt={'status':'PASS','smoke_seed':1773,'smoke_count':221,'pilot_count':1411,'eval_count':814,'full_excluded_count':881,
             'heldout_group_overlap':{'smoke':0,'pilot':0},'conversion':conversion,
             'input_sha256':{str(x):digest(x) for x in inputs},'output_sha256':{x.name:digest(x) for x in outputs}}
    atomic_json(a.out/'receipt.json',receipt)
    print(json.dumps({'out':str(a.out),**receipt},indent=2))


if __name__=='__main__': main()
