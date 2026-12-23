"""CPU population census and exact word-aligned target preparation, never a redraw."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from .aligned import convert_aligned,SCHEDULE
from .prepare_r11a import load_rows,sha
from .redraw_r11a import describe
from .audit_targets import audit
from .targets import schedule_encoder


def population(selected,manifest,split,heldout,unflagged):
    indexed={r['clip_id']:r for r in split}
    if len(indexed)!=len(split): raise ValueError('duplicate locked split ID')
    if not heldout or len(heldout)!=len(set(heldout)) or any(i not in indexed or indexed[i]['side']!='train' or not indexed[i]['group_id'] for i in heldout):
        raise ValueError('invalid full heldout exclusion list')
    forbidden={r['group_id'] for r in split if r['side']!='train'}|{indexed[i]['group_id'] for i in heldout}
    reasons=Counter();ids=[]
    for i in sorted(unflagged):
        if i not in selected: reason='missing_selected'
        elif i not in indexed: reason='missing_locked_split'
        elif indexed[i]['side']!='train': reason='not_locked_train'
        elif not indexed[i]['group_id'] or indexed[i]['group_id'] in forbidden: reason='heldout_or_nontrain_group'
        elif i not in manifest: reason='missing_Hindi_manifest'
        else: ids.append(i);continue
        reasons[reason]+=1
    return ids,dict(reasons)


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ('selected','manifest','split','heldout','baseline-ids','wordts','tokenizer','out'): p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    if a.out.exists(): raise ValueError('fresh output directory required')
    selected=load_rows(a.selected);manifest=load_rows(a.manifest)
    with a.split.open() as f: split=list(csv.DictReader(f,delimiter='\t'))
    heldout=a.heldout.read_text().splitlines();baseline=a.baseline_ids.read_text().splitlines()
    source=load_rows(a.wordts/'manifest.jsonl')
    with (a.wordts/'out/FLAGGED_CLIPS.csv').open() as f: flags=[r['id'] for r in csv.DictReader(f)]
    summary=json.loads((a.wordts/'out/SUMMARY.json').read_text())
    paths={p.stem:p for p in (a.wordts/'out/clips').glob('*.json')}
    if len(flags)!=len(set(flags)) or not set(flags)<=set(source) or set(paths)!=set(source): raise ValueError('timestamp output or flagged ID coverage mismatch')
    unflagged=set(source)-set(flags)
    if (len(source),len(flags),len(unflagged),len(summary.get('failures',[])))!=(7050,529,6521,0): raise ValueError('timestamp counts differ from declared population')
    if summary['input_clips']!=len(source) or summary['output_clips']!=len(paths) or summary['check']['clips_passed']!=len(unflagged) or summary['check']['clips_flagged']!=len(flags): raise ValueError('timestamp summary counts differ from actual files')
    ids,exclusions=population(selected,manifest,split,heldout,unflagged)
    hashes={i:sha(paths[i]) for i in sorted(paths)}
    canonical=''.join(i+'\0'+h+'\n' for i,h in hashes.items()).encode()
    aggregate=hashlib.sha256(canonical).hexdigest()
    targets=[];failures=[]
    for i in ids:
        try: targets.append(convert_aligned(selected[i],manifest[i],json.loads(paths[i].read_text())))
        except (ValueError,KeyError,TypeError) as error: failures.append({'id':i,'reason':str(error)})
    import sentencepiece as spm
    tok=spm.SentencePieceProcessor(model_file=str(a.tokenizer))
    retained=[r['id'] for r in targets]
    timing=audit({r['id']:r for r in targets},manifest,retained,schedule_encoder(tok),SCHEDULE)
    passed=len(ids)>0 and len(failures)*10<=len(ids) and timing['failed']==0
    report={'full_heldout_ids_path':str(a.heldout),'full_heldout_ids_sha256':sha(a.heldout),'schedule':SCHEDULE,'pass_drop_rule':len(ids)>0 and len(failures)*10<=len(ids),'status':'PASS' if passed else 'FAIL',
            'selection_policy':'all unflagged timestamp IDs intersect selected, locked train, excluding ALL heldout and nontrain groups; no redraw or replacement',
            'word_identity_policy':'equal normalized ordered words in addition to equal count; casefold and Unicode punctuation removal only',
            'source_counts':{'timestamp_manifest':len(source),'outputs':len(paths),'flagged':len(flags),'unflagged':len(unflagged),'unflagged_in_selected':len(unflagged&set(selected))},
            'exclusions':exclusions,'conversion':{'requested':len(ids),'retained':len(retained),'dropped':len(failures),'drop_fraction':len(failures)/len(ids) if ids else None,'reasons':dict(Counter(r['reason'] for r in failures)),'failures':failures},
            'input_sha256':{str(path):sha(path) for path in [a.selected,a.manifest,a.split,a.heldout,a.baseline_ids,a.tokenizer,a.wordts/'manifest.jsonl',a.wordts/'out/SUMMARY.json',a.wordts/'out/FLAGGED_CLIPS.csv']},
            'timestamp_identity':{'summary_claimed_outputs_sha256':summary.get('outputs_sha256'),'framed_perclip_hash_digest':aggregate,'digest_definition':'sha256 of sorted id + NUL + per-file SHA256 hex + newline; differs from unspecified source aggregate recipe','source_aggregate_verified':False},
            'bias_comparison':{k:describe(v,manifest,split) for k,v in [('baseline_1411',baseline),('aligned_eligible',ids),('aligned_retained',retained)]},'timing':timing}
    for field in ('serialized_collision_tokens','content_tokens','english_words','aligned_duration_spill_frames','token_before_hindi_sync','overflow_after_input_marker_frames','overflow_after_audio_plus_10s_frames'):
        vals=[r[field] for r in timing['rows']]
        report.setdefault('timing_totals',{})[field]={'sum':sum(vals),'clips_nonzero':sum(v>0 for v in vals),'denominator':len(vals),'rate':sum(v>0 for v in vals)/len(vals) if vals else None}
    a.out.mkdir(parents=True)
    (a.out/'timestamp_file_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    (a.out/'requested_ids.txt').write_text(''.join(i+'\n' for i in ids))
    # Authored candidates remain inspectable after FAIL; execution additionally
    # requires PASS and exact hashes in the population receipt.
    (a.out/'targets.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in targets))
    (a.out/'ids.txt').write_text(''.join(i+'\n' for i in retained))
    (a.out/'smoke_ids.txt').write_text(''.join(i+'\n' for i in retained[:100]))
    report['output_sha256']={path.name:sha(path) for path in a.out.iterdir() if path.is_file()}
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    compact={k:v for k,v in report.items() if k not in ('timing','input_sha256')}
    compact['conversion']={k:v for k,v in report['conversion'].items() if k!='failures'}
    compact['timing']={k:v for k,v in timing.items() if k not in ('rows','failures')}
    print(json.dumps(compact,indent=2));return 0 if passed else 1

if __name__=='__main__': raise SystemExit(main())
