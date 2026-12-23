"""Gate for one golden-v2 batch file before it goes to TTS, timestamps and SFT. CPU only, read-only on inputs.

    python -m tools.mnd_sft.batch_gate --batch golden_v2_b001.jsonl --split split.tsv --out gate_b001/ [--seen earlier.ids]

Row schema (Minhaj): {id, hindi: {words: [...]}, english, alignments: {fast: [{after_word, en}, ...]}, provenance}.

A row is KEPT only if all of these hold; otherwise it is written to rejected.tsv with the first reason:
  not_official   id is in neither the split file nor --also-official (the ClipsNtext manifest)
  not_train      split side is dev, test or drop (they must never be trained on)
  group_leak     the clip's group also holds a dev or test clip (split ids), or, for an id that is only in --also-official,
                 its source_file is also the source_file of a split_v1 dev/test clip (--dev-test-manifest)
  duplicate      id seen earlier in this batch or in --seen
  empty          English empty, or no Hindi words
  devanagari     Hindi script left in the English
  pause_mark     em/en dash, ellipsis or a spaced hyphen in the text (pauses belong in the TTS string only)
  no_alignment   alignments.fast missing/empty
  bad_alignment  after_word not integer, not non-decreasing, below 1 or above the Hindi word count,
                 an empty piece, or the pieces do not spell the English word for word
Counted but NOT rejected (reported): n't contractions (Anirudh's pipeline expands them), length ratio outside 0.5-2.0,
pieces whose after_word is the last Hindi word (they wait for the end of the speech).
Writes kept.jsonl (same rows), rejected.tsv, gate.json (counts, sha256 of the input and of kept.jsonl).
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

DEVANAGARI = re.compile('[ऀ-ॿ]')
PAUSE = re.compile('[—–…]|(?:^|\\s)-(?:\\s|$)|\\.\\.\\.')
CONTRACTION = re.compile(r"\b[A-Za-z]+n['’]t\b", re.I)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def words_of(text):
    return text.split()


def check_row(row, side, groups_bad, seen, extra=None, bad_files=None):
    """Return (reason or None, notes). extra: {id: [source_file, ...]} of the additional official manifest."""
    cid = row.get('id')
    notes = []
    if cid in side:
        if side[cid][0] != 'train':
            return 'not_train', notes
        if side[cid][1] in groups_bad:
            return 'group_leak', notes
    elif extra is not None and cid in extra:
        if bad_files and any(f in bad_files for f in extra[cid]):
            return 'group_leak', notes
        notes.append('outside_split_v1')
    else:
        return 'not_official', notes
    if cid in seen:
        return 'duplicate', notes
    hindi = (row.get('hindi') or {}).get('words') if isinstance(row.get('hindi'), dict) else None
    english = row.get('english') or ''
    if not english.strip() or not hindi:
        return 'empty', notes
    if DEVANAGARI.search(english):
        return 'devanagari', notes
    if PAUSE.search(english):
        return 'pause_mark', notes
    pieces = ((row.get('alignments') or {}).get('fast')) or []
    if not pieces:
        return 'no_alignment', notes
    last = 0
    out = []
    for p in pieces:
        a, en = p.get('after_word'), (p.get('en') or '').strip()
        if not isinstance(a, int) or isinstance(a, bool) or a < max(1, last) or a > len(hindi) or not en:
            return 'bad_alignment', notes
        if PAUSE.search(en) or DEVANAGARI.search(en):
            return 'bad_alignment', notes
        last = a
        out += words_of(en)
    if out != words_of(english):
        return 'bad_alignment', notes
    if CONTRACTION.search(english):
        notes.append('contraction')
    ratio = len(words_of(english)) / len(hindi)
    if not 0.5 <= ratio <= 2.0:
        notes.append('length_ratio')
    if pieces[-1]['after_word'] == len(hindi):
        notes.append('last_piece_waits_for_end')
    return None, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--batch', type=Path, required=True)
    ap.add_argument('--split', type=Path, required=True, help='split.tsv: clip_id, side, group_id, corpus, duration_s')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--also-official', type=Path, help='manifest.jsonl of the extra official ids (ClipsNtext); ids outside split_v1 are accepted if they pass the source_file guard')
    ap.add_argument('--dev-test-manifest', type=Path, help='manifest.jsonl (data200) used to find the source files of split_v1 dev/test clips')
    ap.add_argument('--seen', type=Path, nargs='*', default=[], help='files with ids already accepted (one per line)')
    a = ap.parse_args()
    split = list(csv.DictReader(open(a.split, encoding='utf-8'), delimiter='\t'))
    side = {r['clip_id']: (r['side'], r['group_id']) for r in split}
    groups_bad = {r['group_id'] for r in split if r['side'] in ('dev', 'test')}
    def sources(r):
        s = r.get('source')
        return [x.get('source_file') for x in (s if isinstance(s, list) else [s or {}])]

    extra = None
    if a.also_official:
        extra = {}
        for line in open(a.also_official, encoding='utf-8'):
            r = json.loads(line)
            extra[r['id']] = sources(r)
    bad_files = set()
    if a.dev_test_manifest:
        devtest = {r['clip_id'] for r in split if r['side'] in ('dev', 'test')}
        for line in open(a.dev_test_manifest, encoding='utf-8'):
            r = json.loads(line)
            if r['id'] in devtest:
                bad_files |= set(sources(r))
    seen = set()
    for p in a.seen:
        seen |= {l.split()[0] for l in open(p) if l.strip()}
    a.out.mkdir(parents=True, exist_ok=True)
    kept, rejected, notes_count, reasons = [], [], Counter(), Counter()
    in_batch = set()
    for line in open(a.batch, encoding='utf-8'):
        if not line.strip():
            continue
        row = json.loads(line)
        reason, notes = check_row(row, side, groups_bad, seen | in_batch, extra, bad_files)
        if reason:
            reasons[reason] += 1
            rejected.append((row.get('id'), reason))
            continue
        in_batch.add(row['id'])
        kept.append(line if line.endswith('\n') else line + '\n')
        notes_count.update(notes)
    (a.out / 'kept.jsonl').write_text(''.join(kept), encoding='utf-8')
    with open(a.out / 'rejected.tsv', 'w', encoding='utf-8') as f:
        f.write('id\treason\n')
        for cid, reason in rejected:
            f.write(f'{cid}\t{reason}\n')
    (a.out / 'kept.ids').write_text(''.join(json.loads(l)['id'] + '\n' for l in kept))
    summary = {'batch': str(a.batch), 'batch_sha256': sha(a.batch), 'rows': len(kept) + len(rejected), 'kept': len(kept),
               'rejected': dict(reasons), 'notes_on_kept': dict(notes_count), 'kept_sha256': sha(a.out / 'kept.jsonl'),
               'split_sha256': sha(a.split)}
    (a.out / 'gate.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
