"""Similarity gate tuning on retellings of the same scenario (Granite 97m multilingual, cosine on the entity-masked clean text).

Step 1  python similarity_tuning.py embed RUN_DIR OUT_DIR
        builds sim_text for every kept clip (the repo's own view code), embeds it, and writes
          OUT_DIR/sim_embeddings.npz   OUT_DIR/sim_clips.json   OUT_DIR/sim_distribution.json   OUT_DIR/sim_pairs_to_label.json
        `sim_distribution.json` has, for each clip, its max cosine against the clips accepted before it in the same domain (what the gate sees),
        and the share of clips a threshold would reject, replaying acceptance in order.
Step 2  (a person reads sim_pairs_to_label.json and writes OUT_DIR/sim_labels.json: {"idA|idB": 1 if too similar else 0})
        python similarity_tuning.py score OUT_DIR
        weighted precision / recall of each threshold from the labelled pairs; writes OUT_DIR/sim_tuning.json and sim_tuning.md.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gemini_tags  # noqa: E402

gemini_tags.widen_delivery_tags()  # the repo schema only accepts the older square-bracket delivery tags

from sdg import views as V  # noqa: E402
from sdg.models import AnnotatedTranscript, SlotType  # noqa: E402

MODEL = "ibm-granite/granite-embedding-97m-multilingual-r2"
EDGES = [0.0, 0.60, 0.70, 0.75, 0.80, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 1.01]
THRESHOLDS = [0.80, 0.84, 0.86, 0.88, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96]


def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sim_text(h: dict) -> str:
    tr = AnnotatedTranscript.model_validate(h["script"])
    spec = SimpleNamespace(slots=[SimpleNamespace(slot_id=s["slot_id"], value=SimpleNamespace(type=SlotType(s["value"]["type"]), value=s["value"].get("value")))
                                  for s in h["spec"]["slots"]],
                           hard_case=SimpleNamespace(wrong=None, target_slot_id=None))
    return V._render(V._events(tr, clean=True), spec, mask=True)[0]


def embed(run: Path, out: Path) -> None:
    from sentence_transformers import SentenceTransformer

    out.mkdir(parents=True, exist_ok=True)
    hand = rows(run / "handoff.jsonl")
    clips = [{"id": h["script_id"], "domain": h["domain"], "scenario": h["scenario_id"], "group": h.get("variant_group_id"), "text": sim_text(h),
              "verbatim": h["views"]["verbatim_l1"], "hard_case": h["slot"]["hard_case_type"]} for h in hand]
    model = SentenceTransformer(MODEL)
    vec = np.asarray(model.encode([c["text"] for c in clips], normalize_embeddings=True), dtype=np.float32)
    np.savez_compressed(out / "sim_embeddings.npz", vec=vec)
    (out / "sim_clips.json").write_text(json.dumps(clips, ensure_ascii=False), encoding="utf-8")
    # what the gate sees: max cosine against earlier accepted clips of the same domain, pair partner exempt
    dist = []
    by_dom = defaultdict(list)
    for i, c in enumerate(clips):
        prev = [j for j in by_dom[c["domain"]] if not (c["group"] and clips[j]["group"] == c["group"])]
        mx, nn = (float(np.max(vec[prev] @ vec[i])), prev[int(np.argmax(vec[prev] @ vec[i]))]) if prev else (None, None)
        dist.append({"id": c["id"], "domain": c["domain"], "max_cos": mx, "nearest": clips[nn]["id"] if nn is not None else None})
        by_dom[c["domain"]].append(i)
    vals = [d["max_cos"] for d in dist if d["max_cos"] is not None]
    replay = {}
    for t in THRESHOLDS:  # replay acceptance: a rejected clip is not added to the accepted set
        acc = defaultdict(list)
        rejected = 0
        for i, c in enumerate(clips):
            prev = [j for j in acc[c["domain"]] if not (c["group"] and clips[j]["group"] == c["group"])]
            if prev and float(np.max(vec[prev] @ vec[i])) >= t:
                rejected += 1
            else:
                acc[c["domain"]].append(i)
        replay[str(t)] = {"rejected": rejected, "share": round(rejected / len(clips), 3), "kept_per_domain": {d: len(v) for d, v in acc.items()}}
    summary = {"n": len(clips), "max_cos_quantiles": {q: round(float(np.quantile(vals, q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)},
               "by_domain_median": {d: round(float(np.median([x["max_cos"] for x in dist if x["domain"] == d and x["max_cos"] is not None])), 3) for d in by_dom},
               "replay": replay, "per_clip": dist}
    (out / "sim_distribution.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    # all within-domain pairs, binned; a stratified sample is written for a person to label
    pairs = []
    for d, idx in by_dom.items():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if clips[i]["group"] and clips[i]["group"] == clips[j]["group"]:
                    continue
                pairs.append((float(vec[i] @ vec[j]), i, j))
    bins = defaultdict(list)
    for s, i, j in pairs:
        for k in range(len(EDGES) - 1):
            if EDGES[k] <= s < EDGES[k + 1]:
                bins[k].append((s, i, j))
    rng = random.Random(11)
    sample = []
    pop = {}
    for k, ps in sorted(bins.items()):
        pop[f"{EDGES[k]:.2f}-{EDGES[k + 1]:.2f}"] = len(ps)
        for s, i, j in rng.sample(ps, min(5, len(ps))):
            sample.append({"bin": f"{EDGES[k]:.2f}-{EDGES[k + 1]:.2f}", "cos": round(s, 4), "a": clips[i]["id"], "b": clips[j]["id"], "key": f"{clips[i]['id']}|{clips[j]['id']}",
                           "text_a": clips[i]["text"], "text_b": clips[j]["text"]})
    (out / "sim_pairs_to_label.json").write_text(json.dumps({"population_by_bin": pop, "pairs": sample}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n", "max_cos_quantiles")}, indent=1))
    print("replay (share of clips rejected):", {t: v["share"] for t, v in replay.items()})
    print("pair population by bin:", pop, "| sample to label:", len(sample))


def score(out: Path) -> None:
    labels = json.loads((out / "sim_labels.json").read_text(encoding="utf-8"))
    data = json.loads((out / "sim_pairs_to_label.json").read_text(encoding="utf-8"))
    pop = data["population_by_bin"]
    by_bin = defaultdict(list)
    for p in data["pairs"]:
        if p["key"] in labels:
            by_bin[p["bin"]].append(labels[p["key"]])
    rate = {b: (sum(v) / len(v) if v else None) for b, v in by_bin.items()}
    bins = list(pop)
    res = []
    for t in THRESHOLDS:
        above = [b for b in bins if float(b.split("-")[0]) >= t - 1e-9]
        tp = sum(pop[b] * (rate.get(b) or 0) for b in above)
        flagged = sum(pop[b] for b in above)
        positives = sum(pop[b] * (rate.get(b) or 0) for b in bins)
        res.append({"threshold": t, "pairs_flagged": flagged, "precision": round(tp / flagged, 3) if flagged else None,
                    "recall": round(tp / positives, 3) if positives else None})
    (out / "sim_tuning.json").write_text(json.dumps({"rate_too_similar_by_bin": rate, "n_labelled_by_bin": {b: len(v) for b, v in by_bin.items()},
                                                    "population_by_bin": pop, "thresholds": res}, indent=1), encoding="utf-8")
    md = ["| Bin (cosine) | Pairs | Labelled | Too similar |", "|---|---|---|---|"]
    for b in bins:
        md.append(f"| {b} | {pop[b]} | {len(by_bin.get(b, []))} | {'n/a' if rate.get(b) is None else f'{100 * rate[b]:.0f}%'} |")
    md += ["", "| Threshold | Pairs flagged | Precision | Recall |", "|---|---|---|---|"]
    for r in res:
        md.append(f"| {r['threshold']} | {r['pairs_flagged']} | {r['precision']} | {r['recall']} |")
    (out / "sim_tuning.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "embed":
        embed(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        score(Path(sys.argv[2]))
