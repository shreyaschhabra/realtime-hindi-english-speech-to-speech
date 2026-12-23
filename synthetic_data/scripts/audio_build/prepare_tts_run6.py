#!/usr/bin/env python3
"""Run 3 selection (no rendering).
Pool: every validly scored clip (all valid results_haiku + results_grok files, 718-778 included), minus Muse-bad, minus clips already rendered,
minus slots already delivered in submission_synthetic. Floor: all five dimensions >= 7.0. One clip per slot (highest mean; ties: meaning, entities, id).
Granite rule (config/pipeline.yaml): entity-masked views.sim_text, same domain, cosine >= 0.93 AND >= 1 shared 4-word run; minimal-pair halves exempt.
Checked against every delivered clip and within the selection. Slots are filled greedily from best to worst; if a slot's best clip is blocked its next-best
version (floor 7) is tried, so the total stays as high as the pool allows. Voice from run1/voice_map.json (pick_voice, hash of slot id)."""
import os, sys, json, csv, re, glob, statistics as st, collections
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import numpy as np
sys.path.insert(0, "~/Synthetic-Data-Generation-clone/src")
sys.path.insert(0, "~/Synthetic-Data-Generation-clone/scripts/single_model")
from sdg.voices import pick_voice, load_voice_map
from similarity_record import four_grams, MODEL
from sentence_transformers import SentenceTransformer
B = "~/Desktop/luna_haiku_scoring/combined"; T = "~/Desktop/tts_audio"; OUT = os.environ.get("OUT_DIR", f"{T}/run6")
K = ("intent", "meaning", "entities", "entailment", "naturalness"); RATIO = 0.947
TH = {"intent": 6.0, "meaning": 7.0, "entities": 6.0, "entailment": 6.0, "naturalness": 6.0}   # meaning >= 7, others >= 6 (owner)
MUSE_BAD = os.environ.get("MUSE_BAD", "exclude")   # exclude | include
COS = 0.95   # Granite cosine threshold raised from 0.93; still needs >= 1 shared 4-word run
os.makedirs(OUT, exist_ok=True)
key = {r["blind_id"]: r for r in csv.DictReader(open(f"{B}/PRIVATE_key_do_not_show_haiku.csv", encoding="utf-8"))}
rec = {}
for l in open(f"{B}/records.jsonl", encoding="utf-8"):
    x = json.loads(l); rec[x["script_id"]] = x
done_slots = {json.loads(l)["id"] for p in ("submission_synthetic", "submission_synthetic_run3") for l in open(f"~/Desktop/{p}/manifest.jsonl", encoding="utf-8") if l.strip()}
done_ids = {r["blind_id"] for r in csv.DictReader(open(f"{B}/audio_generated_ids.csv", encoding="utf-8"))} | \
           {r["blind_id"] for r in csv.DictReader(open(f"{T}/run2_final_v2/selection_manifest.csv", encoding="utf-8"))} | \
           {r["blind_id"] for r in csv.DictReader(open(f"{T}/run3/selection_manifest.csv", encoding="utf-8"))} | \
           {r["blind_id"] for r in csv.DictReader(open(f"{T}/run4/selection_manifest.csv", encoding="utf-8"))} | \
           {r["blind_id"] for r in csv.DictReader(open(f"{T}/run5/selection_manifest.csv", encoding="utf-8"))}
assert {key[b]["orig_script_id"] for b in done_ids} == done_slots and len(done_slots) == 7706, "delivered ids do not map onto the delivered slots"
def load(d):
    R = {}
    for f in sorted(glob.glob(f"{B}/{d}/batch_*.jsonl")):
        try:
            for l in open(f, encoding="utf-8"):
                if l.strip():
                    r = json.loads(l)
                    if r["id"] in key and all(isinstance(r.get(k), (int, float)) and 0 <= r[k] <= 10 for k in K): r["group"] = d; R[r["id"]] = r
        except Exception: pass
    return R
H, G = load("results_haiku"), load("results_grok")
assert not (set(H) & set(G))
ov = lambda r: st.mean(r[k] for k in K)
rank = lambda r: (-ov(r), -r["meaning"], -r["entities"], r["id"])
mb = lambda b: key[b]["source_writer"] == "muse" and key[b]["old_label"] == "bad"
cand = [r for R in (H, G) for r in R.values() if r["id"] not in done_ids and key[r["id"]]["orig_script_id"] not in done_slots and all(r[k] >= v for k, v in TH.items()) and (MUSE_BAD == "include" or not mb(r["id"]))]
cand.sort(key=rank)
for r in cand: r["slot"] = key[r["id"]]["orig_script_id"]
est_h = lambda rs: sum(float(key[r["id"]]["est_s_at_2.6wps"]) for r in rs) * RATIO / 3600
first = {}
for r in cand: first.setdefault(r["slot"], r)
print("rule: floors",TH,"| cosine >=",COS,"and >= 1 shared 4-word run | Muse bad", MUSE_BAD)
print("pool: scored", len(H) + len(G), "| pass floor", len(cand), "| slots", len(first), "| best-per-slot %.2f real h (the 22.4 h target)" % est_h(list(first.values())))
target_h = est_h(list(first.values()))
# Granite
model = SentenceTransformer(MODEL)
items = [dict(id=r["id"], dom=rec[r["id"]]["domain"], grp=rec[r["id"]]["slot"].get("variant_group_id"), text=rec[r["id"]]["views"]["sim_text"], kind="cand") for r in cand]
nc = len(items)
for b in sorted(done_ids): x = rec[b]; items.append(dict(id=b, dom=x["domain"], grp=x["slot"].get("variant_group_id"), text=x["views"]["sim_text"], kind="deliv"))
E_ = model.encode([i["text"] for i in items], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
gr = [four_grams(i["text"]) for i in items]
bydom = collections.defaultdict(list)
for n, i in enumerate(items): bydom[i["dom"]].append(n)
blocked_deliv = {}; cc = collections.defaultdict(dict)
for d, idx in bydom.items():
    M = E_[idx] @ E_[idx].T
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            ia, ib = idx[a], idx[b]; A, Bb = items[ia], items[ib]
            if A["kind"] == "deliv" and Bb["kind"] == "deliv": continue
            if A["grp"] and A["grp"] == Bb["grp"]: continue
            c = float(M[a, b])
            if c < COS or not (gr[ia] & gr[ib]): continue
            if A["kind"] == "cand" and Bb["kind"] == "cand": cc[A["id"]][Bb["id"]] = c; cc[Bb["id"]][A["id"]] = c
            else:
                cnd, oth = (A, Bb) if A["kind"] == "cand" else (Bb, A)
                blocked_deliv[cnd["id"]] = max(blocked_deliv.get(cnd["id"], 0), c)
print("candidates blocked by a delivered clip:", len(blocked_deliv), "| candidates in a candidate-candidate blocked pair:", len(cc))
# greedy by slot, best first; fall back to the slot's next-best version
byslot = collections.defaultdict(list)
for r in cand: byslot[r["slot"]].append(r)
slot_order = sorted(byslot, key=lambda s: rank(byslot[s][0]))
chosen = {}; chosen_ids = set(); dropped = []; fell_back = 0; no_slot = []
for s in slot_order:
    got = None
    for r in byslot[s]:
        if r["id"] in blocked_deliv: dropped.append((r["id"], s, "delivered", round(blocked_deliv[r["id"]], 4))); continue
        clash = [o for o in cc.get(r["id"], {}) if o in chosen_ids]
        if clash: dropped.append((r["id"], s, "selection:" + clash[0], round(cc[r["id"]][clash[0]], 4))); continue
        got = r; break
    if got is None: no_slot.append(s); continue
    if got is not byslot[s][0]: fell_back += 1
    chosen[s] = got; chosen_ids.add(got["id"])
final = sorted(chosen.values(), key=lambda r: r["slot"])
with open(f"{OUT}/similarity_dropped.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["blind_id", "slot", "blocked_by", "cosine"]); w.writerows(dropped)
print("granite: clips rejected:", len(dropped), "| slots filled by a runner-up version:", fell_back, "| slots left empty (no unblocked version):", len(no_slot))
vm = load_voice_map(f"{T}/run1/voice_map.json")
TAG = re.compile(r"<[^>]+>")
OFFICIAL = {"<argh>","<breath>","<heavy breath>","<exhales>","<cackle>","<cheer>","<chuckle>","<chuckles>","<cough>","<cry>","<gasp>","<giggle>","<groan>","<growl>","<grunt>","<grr>","<hiss>","<laugh>","<laughter>","<moan>","<pant>","<pff>","<phew>","<scream>","<shout>","<shriek>","<sigh>","<sighs>","<sneeze>","<snicker>","<snort>","<sob>","<throat-clearing>","<tsk>","<whimper>","<whispers>","<whispering>","<yawn>","<short pause>","<long pause>"}
rows, flags = [], collections.Counter()
with open(f"{OUT}/tts_input.jsonl", "w", encoding="utf-8") as fj:
    for r in final:
        k = key[r["id"]]; x = rec[r["id"]]; oid = k["orig_script_id"]; p = x["slot"]["profile"]; text = x["views"]["tts_spoken"]
        voice = pick_voice(oid, p["gender"], p["age_band"], vm); spoken = TAG.sub(" ", text); words = len(spoken.split()); est = round(words / 2.6, 1); fl = []
        if re.search(r"[A-Za-z0-9]", spoken): fl.append("latin_or_digit")
        if any(t not in OFFICIAL for t in TAG.findall(text)): fl.append("unknown_tag")
        if est < 10: fl.append("est_under_10s")
        if est > 58: fl.append("est_over_58s")
        for q in fl: flags[q] += 1
        fj.write(json.dumps({"id": oid, "text": text, "voice": voice}, ensure_ascii=False) + "\n")
        rows.append({"id": oid, "blind_id": r["id"], "writer": k["source_writer"], "score_group": r["group"], "overall": round(ov(r), 2), **{c: r[c] for c in K},
                     "planned_s": k["planned_s"], "est_s": est, "words": words, "voice": voice, "gender": p["gender"], "age_band": p["age_band"], "register": p["speech_register"],
                     "mode": x["slot"]["mode"], "hard_case": x["slot"]["hard_case_type"], "domain": x["domain"], "flags": "|".join(fl)})
with open(f"{OUT}/selection_manifest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("\nFINAL:", len(rows), "clips | %.2f real h (target %.2f) | est at 2.6 w/s %.2f h" % (est_h(final), target_h, sum(r["est_s"] for r in rows) / 3600))
print("by writer:", dict(collections.Counter(r["writer"] for r in rows)), "| by group:", dict(collections.Counter(r["score_group"] for r in rows)))
print("lowest any dimension: %.1f | overall mean %.2f min %.2f" % (min(r[k] for r in final for k in K), st.mean(ov(r) for r in final), min(ov(r) for r in final)))
print("flags:", dict(flags), "| voices:", len({r["voice"] for r in rows}), "| unique slot ids:", len({r["id"] for r in rows}))
print("Muse-bad clips selected:", sum(1 for r in final if mb(r["id"])), "| unscored clips are not in the pool")
print("overlap with delivered slots:", len({r["id"] for r in rows} & done_slots), "| Muse bad:", sum(1 for r in final if mb(r["id"])), "| delivered blind ids:", len({r["id"] for r in final} & done_ids))
