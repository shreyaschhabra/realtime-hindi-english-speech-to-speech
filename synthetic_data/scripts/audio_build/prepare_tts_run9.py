#!/usr/bin/env python3
"""Run 9 selection (no rendering): the 4,034 transcripts written on 9 Nov (Haiku 674, Muse 3,360), no scoring.
Rules: not blocked by any delivered clip (Granite cosine >= COS (default 0.95, as runs 4-7) with a shared 4-word run, same domain, minimal-pair halves exempt), greedy
within the batch at the same rule (best-priority first), priority = slots in the most gaps first (target_slots_gaps order).
Chunk 1 = as many clips as fit BUDGET_GB of estimated audio (disk-limited), chunk 2 = the rest. Voices from run1/voice_map.json (pick_voice).
Env: NEW_JSON, GATE_DIR (gate_new_dmax.json, gate_new_pairs.json), ORDER_FILE (slot ids, priority order), BUDGET_GB. Writes to OUT = tts_audio/run9."""
import os, sys, json, csv, re, collections
from pathlib import Path
REPO = Path.home() / "Synthetic-Data-Generation-clone"
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts" / "single_model")]
from sdg.voices import pick_voice, load_voice_map
T = Path.home() / "Desktop/tts_audio"; OUT = T / "run9"; OUT.mkdir(exist_ok=True)
NEW = json.load(open(os.environ["NEW_JSON"], encoding="utf-8")); G = Path(os.environ["GATE_DIR"])
dmax = json.load(open(G / "gate_new_dmax.json")); pairs = json.load(open(G / "gate_new_pairs.json"))
order = [l.strip() for l in open(os.environ["ORDER_FILE"]) if l.strip()]
COS = float(os.environ.get("COS", "0.95")); BUDGET = float(os.environ.get("BUDGET_GB", "3.2")) * 1e9; RATIO = 0.943; BPS = 48000
rank = {s: n for n, s in enumerate(order)}
ids = sorted(NEW, key=lambda i: (rank.get(i, 10**9), i))
blocked = [i for i in ids if dmax.get(i, 0) >= COS]
chosen, skipped = [], []
cs = set()
for i in ids:
    if i in blocked: continue
    if any(o in cs for o in pairs.get(i, {}) if pairs[i][o] >= COS): skipped.append(i); continue
    chosen.append(i); cs.add(i)
print("transcripts", len(ids), "| blocked by delivered", len(blocked), "| dropped as within-batch near-duplicate", len(skipped), "| selectable", len(chosen))
vm = load_voice_map(str(T / "run1/voice_map.json")); TAG = re.compile(r"<[^>]+>")
OFFICIAL = {"<argh>","<breath>","<heavy breath>","<exhales>","<cackle>","<cheer>","<chuckle>","<chuckles>","<cough>","<cry>","<gasp>","<giggle>","<groan>","<growl>","<grunt>","<grr>","<hiss>","<laugh>","<laughter>","<moan>","<pant>","<pff>","<phew>","<scream>","<shout>","<shriek>","<sigh>","<sighs>","<sneeze>","<snicker>","<snort>","<sob>","<throat-clearing>","<tsk>","<whimper>","<whispers>","<whispering>","<yawn>","<short pause>","<long pause>"}
rows, flags, used = [], collections.Counter(), 0.0
for i in chosen:
    x = NEW[i]; p = x["slot"]["profile"]; text = x["views"]["tts_spoken"]
    spoken = TAG.sub(" ", text); words = len(spoken.split()); est = words / 2.6; by = est * RATIO * BPS
    fl = []
    if re.search(r"[A-Za-z0-9]", spoken): fl.append("latin_or_digit")
    if any(t not in OFFICIAL for t in TAG.findall(text)): fl.append("unknown_tag")
    if est < 10: fl.append("est_under_10s")
    if est > 58: fl.append("est_over_58s")
    for q in fl: flags[q] += 1
    used += by; chunk = 1 if used <= BUDGET else 2
    rows.append({"id": i, "blind_id": i, "writer": x["provenance"]["writer_model"], "chunk": chunk, "est_s": round(est, 1), "est_bytes": int(by), "words": words,
                 "voice": pick_voice(i, p["gender"], p["age_band"], vm), "gender": p["gender"], "age_band": p["age_band"], "register": p["speech_register"],
                 "mode": x["slot"]["mode"], "hard_case": x["slot"]["hard_case_type"], "domain": x["domain"], "max_cos_delivered": dmax.get(i, 0), "flags": "|".join(fl)})
with open(OUT / "selection_manifest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for c in (1, 2):
    with open(OUT / f"tts_input_chunk{c}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            if r["chunk"] == c: f.write(json.dumps({"id": r["id"], "text": NEW[r["id"]]["views"]["tts_spoken"], "voice": r["voice"]}, ensure_ascii=False) + "\n")
with open(OUT / "records_new.jsonl", "w", encoding="utf-8") as f:   # merge_submission.py reads this via REC_FILE (no thinking text)
    for i in chosen: f.write(json.dumps({k: v for k, v in NEW[i].items() if k not in ("thinking",)}, ensure_ascii=False) + "\n")
n1 = sum(1 for r in rows if r["chunk"] == 1)
print("chunk 1:", n1, "clips, est %.2f h, %.2f GB | chunk 2:" % (sum(r["est_s"] for r in rows if r["chunk"] == 1) * RATIO / 3600, sum(r["est_bytes"] for r in rows if r["chunk"] == 1) / 1e9), len(rows) - n1, "clips, %.2f GB" % (sum(r["est_bytes"] for r in rows if r["chunk"] == 2) / 1e9))
print("flags:", dict(flags), "| voices", len({r["voice"] for r in rows}), "| writers", dict(collections.Counter(r["writer"] for r in rows)))
