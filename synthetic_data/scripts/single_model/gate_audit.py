"""Gate audit on an observe-mode run: how often does the writer break each gate, and what would each gate have said?

Usage (clone venv, PYTHONPATH=src):   python gate_audit.py RUN_DIR OUT_DIR CONFIG_DIR RESOURCES_DIR
Every transcript is RE-SCORED with the gate code as it is now (so a fixed gate is judged on the old data); the results stored when the run was made are
also reported ("as run"), and the difference between the two is listed, because a gate that changes its verdict between versions is a gate to look at.
RUN_DIR is a `bplus_run.py --observe` run (every transcript that parsed was kept; gate failures were only recorded).
Writes OUT_DIR/gate_audit.json and gate_audit.md and OUT_DIR/review_failures.txt (every clip with a failure, compact, for reading).
The upper bound on a violation rate is the exact one-sided 95% (Clopper-Pearson) bound: with 0 failures in n clips it is 1 - 0.05^(1/n), about 3/n.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bplus_checks as BC  # noqa: E402
import bplus_run as BR  # noqa: E402
from sdg.config import ConfigManager  # noqa: E402
from sdg.entities import EntityCatalog  # noqa: E402
from sdg.models import AnnotatedTranscript  # noqa: E402

GATES = ["slot_references", "entity_presence", "word_count", "level1_format", "entity_tagging", "disfluency_budget", "delivery_tags", "hard_case"]


def upper95(k: int, n: int) -> float:
    """Exact one-sided 95% upper confidence bound for a rate with k failures in n trials."""
    if n == 0:
        return float("nan")
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        # P(X <= k | p = mid) > 0.05 means mid is still plausible
        cdf = sum(math.comb(n, i) * mid ** i * (1 - mid) ** (n - i) for i in range(k + 1))
        lo, hi = (mid, hi) if cdf > 0.05 else (lo, mid)
    return hi


def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def rescore(h: dict, cfg, catalog) -> list[dict]:
    tr = AnnotatedTranscript.model_validate(h["script"])
    slots = [{"slot_id": x["slot_id"], "type": x["value"]["type"], "surface": x["value"]["surface"]} for x in h["spec"]["slots"]]
    sl = h["slot"]
    band = cfg.pipeline.disfluency_per_band[sl["duration_band"]]
    from sdg.models import DigitStyle
    return BC.run_checks(tr, slots, h["spec"]["word_target"], cfg.pipeline.validation.word_count_tolerance, sl["hard_case_type"], sl["pair_half"],
                         band={"min_count": band.min_count, "max_count": band.max_count, "allowed": [t.value for t in band.allowed]},
                         speaker_gender=sl["profile"]["gender"], reader=BR.make_reader(catalog, DigitStyle(sl["digit_style"])))


def main(run: Path, out: Path, config_dir: Path, resources: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cfg = ConfigManager(config_dir).load()
    catalog = EntityCatalog.from_directory(resources)
    slots = {r["slot_id"]: r for r in rows(run / "slots.jsonl")}
    hand = rows(run / "handoff.jsonl")
    as_run = {h["script_id"]: [c for c in h["checks"]["checks"] if c["status"] != "pass"] for h in hand}
    for h in hand:
        h["checks"] = {"checks": rescore(h, cfg, catalog)}
    changed = [(h["script_id"], [c["name"] for c in as_run[h["script_id"]] if c["status"] == "fail"], [c["name"] for c in h["checks"]["checks"] if c["status"] == "fail"])
               for h in hand]
    changed = [c for c in changed if c[1] != c[2]]
    att = rows(run / "attempts.jsonl")
    rej = rows(run / "rejects.jsonl")
    n_planned, n_kept = len(slots), len(hand)
    res: dict = {"planned": n_planned, "kept": n_kept, "lost_before_gates": len(rej),
                 "verdict_changed_by_rescoring": [{"slot": a, "as_run": b, "now": c} for a, b, c in changed]}
    # hard failures: the transcript could not be built, so no gate could even run
    hard = Counter()
    for r in rej:
        for reason in r.get("reasons", []):
            hard[reason.split(":")[0].split(" ")[0]] += 1
    res["lost_reasons"] = dict(hard)
    by_type: dict[str, dict] = defaultdict(lambda: {"n": 0, "fail": Counter()})
    per_gate = {g: {"fail": 0, "n": 0, "details": Counter(), "slots": []} for g in GATES}
    flags = Counter()
    for h in hand:
        ht = h["slot"]["hard_case_type"]
        by_type[ht]["n"] += 1
        failed_here = set()
        for c in h["checks"]["checks"]:
            if c["status"] == "flag":
                flags[c["name"]] += 1
                continue
            g = c["name"]
            if g not in per_gate:
                continue
            per_gate[g]["n"] += 1
            if c["status"] == "fail":
                per_gate[g]["fail"] += 1
                per_gate[g]["details"][c["detail"][:160]] += 1
                per_gate[g]["slots"].append(h["script_id"])
                by_type[ht]["fail"][g] += 1
                failed_here.add(g)
    res["gates"] = {g: {"n": v["n"], "failures": v["fail"], "rate": round(v["fail"] / v["n"], 4) if v["n"] else None,
                        "upper95": round(upper95(v["fail"], v["n"]), 4) if v["n"] else None,
                        "top_details": v["details"].most_common(5), "slots": v["slots"][:12]} for g, v in per_gate.items()}
    res["by_hard_case"] = {k: {"clips": v["n"], "failures_by_gate": dict(v["fail"])} for k, v in by_type.items()}
    res["flags"] = dict(flags)
    res["clips_with_any_failure"] = sum(1 for h in hand if any(c["status"] == "fail" for c in h["checks"]["checks"]))
    res["clips_clean"] = n_kept - res["clips_with_any_failure"]
    first_try = len({a["slot_id"] for a in att if a["ok"]})
    res["clean_first_attempt"] = first_try
    (out / "gate_audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    md = [f"# Gate audit\n", f"Run `{run.name}`: {n_planned} slots planned, {n_kept} kept for the audit, {len(rej)} lost before any gate could run "
          f"({dict(hard)}).\n", f"Clips with no gate failure: {res['clips_clean']} of {n_kept}.\n",
          "| Gate | Clips checked | Failures | Rate | 95% upper bound |", "|---|---|---|---|---|"]
    for g in GATES:
        v = res["gates"][g]
        md.append(f"| `{g}` | {v['n']} | {v['failures']} | {100 * (v['rate'] or 0):.1f}% | {100 * (v['upper95'] or 0):.1f}% |")
    md.append("\nBy hard-case type (clips, failures per gate):\n")
    for k, v in res["by_hard_case"].items():
        md.append(f"- {k}: {v['clips']} clips, {v['failures_by_gate'] or 'no failures'}")
    md.append(f"\nFlags: {res['flags']}\n")
    (out / "gate_audit.md").write_text("\n".join(md), encoding="utf-8")

    lines = []
    for h in hand:
        bad = [c for c in h["checks"]["checks"] if c["status"] == "fail"]
        if not bad:
            continue
        lines.append(f"### {h['script_id']} | {h['slot']['hard_case_type']} | pair_half={h['slot']['pair_half']} | target {h['spec']['word_target']} words")
        for c in bad:
            lines.append(f"  FAIL {c['name']}: {c['detail']}")
        lines.append("  TEXT: " + h["views"]["verbatim_l1"])
        lines.append("")
    (out / "review_failures.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
