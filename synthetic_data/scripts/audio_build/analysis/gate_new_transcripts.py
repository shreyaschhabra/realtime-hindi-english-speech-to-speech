"""Granite gate for the 9 Nov batch of new transcripts (Haiku + Muse, 4,034) against every delivered clip and within the batch.
Rule as run 8: same domain, cosine >= threshold AND >= 1 shared 4-word run; minimal-pair halves (same variant_group_id) exempt.
Prints counts only. Writes gate_new.csv (script_id, max cosine to delivered, max cosine within batch) to OUT."""
import os, sys, json, csv, collections
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "scripts" / "single_model"), str(REPO / "src")]
from similarity_record import four_grams, MODEL
from sentence_transformers import SentenceTransformer
B = Path.home() / "Desktop/luna_haiku_scoring/combined"; T = Path.home() / "Desktop/tts_audio"
NEW = json.load(open(os.environ["NEW_JSON"], encoding="utf-8")); OUT = Path(os.environ.get("OUT", "."))
key = {r["blind_id"]: r for r in csv.DictReader(open(B / "PRIVATE_key_do_not_show_haiku.csv", encoding="utf-8"))}
rec = {}
for l in open(B / "records.jsonl", encoding="utf-8"):
    x = json.loads(l); rec[x["script_id"]] = x
done = {r["blind_id"] for r in csv.DictReader(open(B / "audio_generated_ids.csv", encoding="utf-8"))}
for rn in ("run2_final_v2", "run3", "run4", "run5", "run6_exclude", "run7", "run8"):
    done |= {r["blind_id"] for r in csv.DictReader(open(T / rn / "selection_manifest.csv", encoding="utf-8"))}
print("delivered blind ids", len(done))
items = [dict(id=i, dom=r["domain"], grp=(r["slot"] or {}).get("variant_group_id"), text=r["views"]["sim_text"], kind="new") for i, r in NEW.items()]
for b in sorted(done):
    x = rec[b]; items.append(dict(id=b, dom=x["domain"], grp=x["slot"].get("variant_group_id"), text=x["views"]["sim_text"], kind="deliv"))
model = SentenceTransformer(MODEL)
E_ = model.encode([i["text"] for i in items], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
gr = [four_grams(i["text"]) for i in items]
bydom = collections.defaultdict(list)
for n, i in enumerate(items): bydom[i["dom"]].append(n)
dmax, nmax, pairs = {}, {}, collections.defaultdict(dict)
for d, idx in bydom.items():
    M = E_[idx] @ E_[idx].T
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            ia, ib = idx[a], idx[b]; A, Bb = items[ia], items[ib]
            if A["kind"] == "deliv" and Bb["kind"] == "deliv": continue
            if A["grp"] and A["grp"] == Bb["grp"]: continue
            c = float(M[a, b])
            if c < 0.93 or not (gr[ia] & gr[ib]): continue
            if A["kind"] == "new" and Bb["kind"] == "new":
                for x, y in ((A, Bb), (Bb, A)): nmax[x["id"]] = max(nmax.get(x["id"], 0), c); pairs[x["id"]][y["id"]] = c
            else:
                n_ = A if A["kind"] == "new" else Bb; dmax[n_["id"]] = max(dmax.get(n_["id"], 0), c)
ids = list(NEW)
with open(OUT / "gate_new.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["script_id", "max_cos_delivered", "max_cos_within_batch"])
    for i in ids: w.writerow([i, round(dmax.get(i, 0), 4), round(nmax.get(i, 0), 4)])
print("new transcripts", len(ids))
for t in (0.93, 0.95, 0.96, 0.97):
    ok = sum(1 for i in ids if dmax.get(i, 0) < t); print(f"not blocked by a delivered clip at cosine >= {t}: {ok} ({ok/len(ids):.0%})")
print("share a scenario card with the blocker is not computed here; within-batch conflicts at 0.96:", sum(1 for i in ids if nmax.get(i, 0) >= 0.96))

json.dump({k: v for k, v in pairs.items()}, open(OUT / "gate_new_pairs.json", "w"))
json.dump({i: round(dmax.get(i, 0), 4) for i in ids}, open(OUT / "gate_new_dmax.json", "w"))
