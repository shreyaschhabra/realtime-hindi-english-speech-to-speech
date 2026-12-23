"""Target slots for the next transcript run: plan slots (config v25) with no rendered clip and no clip that passes the floors.
Writes slot-id lists under OUT (default scratch) for bplus_run.py --only-file. Counts only are printed; no transcripts."""
import os, sys, csv, json, glob, collections, statistics as st
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "scripts" / "report"), str(REPO / "scripts" / "single_model"), str(REPO / "scripts"), str(REPO / "src")]
import make_figures as mf
B = Path.home() / "Desktop/luna_haiku_scoring/combined"; T = Path.home() / "Desktop/tts_audio"
OUT = Path(os.environ.get("OUT", "."))
K = ("intent", "meaning", "entities", "entailment", "naturalness")
loaded, plans = mf.plan()
plan = {p.slot_id: p for p in plans}
key = {r["blind_id"]: r for r in csv.DictReader(open(B / "PRIVATE_key_do_not_show_haiku.csv", encoding="utf-8"))}
good = set()
for d in ("results_haiku", "results_grok"):
    for f in glob.glob(str(B / d / "batch_*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if not l.strip(): continue
            try: r = json.loads(l)
            except Exception: continue
            if r.get("id") in key and all(isinstance(r.get(k), (int, float)) for k in K) and r["meaning"] >= 7 and min(r[k] for k in K) >= 6:
                good.add(key[r["id"]]["orig_script_id"])
rendered = set()
for d in ("submission_synthetic", "submission_synthetic_run3", "submission_synthetic_run7"):
    for l in open(Path.home() / "Desktop" / d / "manifest.jsonl", encoding="utf-8"):
        if l.strip():
            i = json.loads(l)["id"]
            rendered.add(i.split("-alt")[0])
written = {key[b]["orig_script_id"] for b in key}
todo = [s for s in plan if s not in rendered and s not in good]
print("plan slots", len(plan), "| rendered slots", len(rendered & set(plan)), "| slots with a floor-passing clip", len(good & set(plan)))
print("TARGET (not rendered, no good clip):", len(todo), "| never written:", sum(1 for s in todo if s not in written), "| written but all below floors:", sum(1 for s in todo if s in written))
print("target hours (planned):", round(sum(plan[s].target_s for s in todo) / 3600, 1))
for name in ("mode", "hard_case_type", "duration_band", "domain"):
    c = collections.Counter(str(getattr(getattr(plan[s], name), "value", getattr(plan[s], name))) for s in todo); print(name, dict(c.most_common(8)))
rows = collections.Counter(plan[s].scenario_id for s in todo)
print("cards with target slots:", len(rows), "| pair halves:", sum(1 for s in todo if plan[s].pair_half))
open(OUT / "target_slots.txt", "w").write("\n".join(todo) + "\n")
