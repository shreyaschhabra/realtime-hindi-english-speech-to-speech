#!/usr/bin/env python3
"""Merge run 2 into ~/Desktop/submission_synthetic (audio/ + manifest.jsonl).   python3 merge_submission.py [--dry-run]

QC each rendered WAV (mono, 16-bit, 24 kHz, <=60 s, not silent, <0.1% full-scale, lead silence <=1 s, trail <=1.5 s).
Passing clips are MOVED to submission_synthetic/audio/<id>.wav; failing clips go to run2_final_v2/rejected_qc and are listed in qc_report.csv.
manifest.jsonl is MERGED: every existing record is kept byte-for-byte; new records are appended. Refuses on any id collision.
speaker_id follows the existing voice->speaker mapping (must be consistent)."""
import csv, json, os, sys, wave, array, collections
DRY = "--dry-run" in sys.argv
B = "~/Desktop/luna_haiku_scoring/combined"; T = os.environ.get("RUN_DIR", "~/Desktop/tts_audio/run2_final_v2")
SUB = os.environ.get("SUB_DIR", "~/Desktop/submission_synthetic_run3")   # new audio goes here; submission_synthetic stays as the delivered 4,848 clips
DELIVERED = "~/Desktop/submission_synthetic"
MODEL = "gemini-3.8-flash-lite-tts (Google Vertex AI, location global)"
rec = {}
for l in open(os.environ.get("REC_FILE", f"{B}/records.jsonl"), encoding="utf-8"):   # REC_FILE: records of a batch not in the blind-id corpus (run 9)
    x = json.loads(l); rec[x["script_id"]] = x
old_lines = [l for l in open(f"{SUB}/manifest.jsonl", encoding="utf-8") if l.strip()]
old = [json.loads(l) for l in old_lines]
old_ids = {r["id"] for r in old}
spk = {}
_ref = old + [json.loads(l) for l in open(f"{DELIVERED}/manifest.jsonl", encoding="utf-8") if l.strip()]   # voice -> speaker_id comes from the delivered folder too, so a new empty folder works
for r in _ref:
    v = r["source"]["voice"]; assert spk.setdefault(v, r["speaker_id"]) == r["speaker_id"], "inconsistent speaker ids in existing manifest"
man = {r["id"]: r for r in csv.DictReader(open(f"{T}/selection_manifest.csv", encoding="utf-8"))}
if "--only" in sys.argv:   # retake pass: restrict to the ids listed (one per line) in the given file
    only = {l.strip() for l in open(sys.argv[sys.argv.index("--only") + 1]) if l.strip()}
    man = {k: v for k, v in man.items() if k in only}
if os.path.abspath(SUB) != os.path.abspath(DELIVERED):
    old_ids |= {json.loads(l)["id"] for l in open(f"{DELIVERED}/manifest.jsonl", encoding="utf-8") if l.strip()}
assert not (set(man) & old_ids), "id collision with existing submission: %s" % sorted(set(man) & old_ids)[:5]
os.makedirs(f"{T}/rejected_qc", exist_ok=True)

def check(path):
    try: w = wave.open(path)
    except Exception: return None, ["unreadable"]
    ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes(); bad = []
    if (ch, sw, sr) != (1, 2, 24000): bad.append(f"format {ch}ch {sw*8}bit {sr}Hz")
    dur = n / sr
    if dur > 60: bad.append("over_60s")
    if dur < 1: bad.append("under_1s")
    a = array.array("h", w.readframes(n)); thr = int(0.01 * 32768)
    if not a or max(abs(x) for x in a) < thr: bad.append("silent"); return dur, bad
    if sum(1 for x in a if abs(x) >= 32767) / n > 0.001: bad.append("clipping>0.1%")
    lead = next(i for i, x in enumerate(a) if abs(x) > thr) / sr
    trail = (n - 1 - next(i for i in range(n - 1, -1, -1) if abs(a[i]) > thr)) / sr
    if lead > 1.0: bad.append("lead_silence>1s")
    if trail > 1.5: bad.append("trail_silence>1.5s")
    return dur, bad

new, qc, missing = [], [], []
for cid, m in sorted(man.items()):
    delivered = f"{SUB}/audio/{cid}.wav"
    src = delivered if os.path.exists(delivered) else f"{T}/audio_raw/{cid}_{m['voice']}.wav"
    if not os.path.exists(src): missing.append(cid); continue
    dur, bad = check(src); qc.append([cid, m["voice"], None if dur is None else round(dur, 2), "|".join(bad)])
    if bad: continue
    x = rec[m["blind_id"]]; dur = round(dur, 3)
    assert m["voice"] in spk, "voice %s has no speaker id in the existing manifest" % m["voice"]
    sents = [{"hi_text": s["hi_text"].strip(), "hi_start": None, "hi_end": None, "en_text": None, "en_alt": []} for s in x["ps_record_stub"]["sentences"] if (s["hi_text"] or "").strip()]
    new.append({"id": cid, "audio": f"audio/{cid}.wav", "duration": dur, "speaker_id": spk[m["voice"]],
                "source": {"corpus": f"synthetic: single-LLM writer ({x['provenance']['writer_model']}) over frozen scenario bank {x['scenario_set_version']}",
                           "source_file": f"audio/{cid}.wav", "start": 0, "end": dur, "synthetic": True, "model": MODEL, "voice": m["voice"]},
                "sentences": sents, "hi_words": None, "translation_method": None})
    if not DRY and src != delivered: os.replace(src, delivered)
if not DRY:
    with open(f"{SUB}/manifest.jsonl.tmp", "w", encoding="utf-8") as f:
        f.writelines(old_lines if (not old_lines or old_lines[-1].endswith("\n")) else old_lines[:-1] + [old_lines[-1] + "\n"])
        for r in new: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(f"{SUB}/manifest.jsonl.tmp", f"{SUB}/manifest.jsonl")
    for q in qc:
        if q[3]:
            p = f"{T}/audio_raw/{q[0]}_{q[1]}.wav"
            if os.path.exists(p): os.replace(p, f"{T}/rejected_qc/{q[0]}_{q[1]}.wav")
with open(f"{T}/qc_report.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["id", "voice", "seconds", "problems"]); w.writerows(qc)
print(("DRY RUN " if DRY else "") + f"expected {len(man)} | rendered {len(qc)} | missing {len(missing)} | passed {len(new)} | failed QC {sum(1 for q in qc if q[3])}")
print("problems:", dict(collections.Counter(p for q in qc for p in q[3].split("|") if p)))
print("existing records kept:", len(old), "| new appended:", len(new), "| new hours %.2f" % (sum(r["duration"] for r in new) / 3600))
