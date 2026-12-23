"""Score arm A (current pipeline) and arm B+ (single LLM call) on the same plan, with the same rules, from files only.

Usage (clone venv, PYTHONPATH=src):
    python compare_arms.py AB_DIR OUT_DIR
AB_DIR holds A/ BPLUS/ A_calls.jsonl BPLUS_calls.jsonl A_start.txt A_end.txt BPLUS_start.txt BPLUS_end.txt.
Writes OUT_DIR/results.json, OUT_DIR/results_table.md and OUT_DIR/blind/ (shuffled handoff for a blind read + key.json).
No network. Reads no key.
"""
from __future__ import annotations

import json
import random
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bplus_checks as B  # noqa: E402

from sdg.models import AnnotatedTranscript  # noqa: E402

WPS_SPOKEN = 2.191  # measured spoken rate of the Muse arm (words per audio second), used only to estimate minutes


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if path.exists() else []


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    f, c = int(k), min(int(k) + 1, len(xs) - 1)
    return round(xs[f] + (xs[c] - xs[f]) * (k - f), 1)


def calls_summary(path: Path, accepted: int) -> dict:
    allr = rows(path)
    ok = [r for r in allr if "error" not in r]
    out = {"http_attempts": len(allr), "errors": Counter(r["error"] for r in allr if "error" in r), "roles": {}}
    for role in sorted({r["role"] for r in ok}):
        rr = [r for r in ok if r["role"] == role]
        lat = [r["latency_ms"] / 1000 for r in rr]
        out["roles"][role] = {
            "calls": len(rr), "cost": round(sum(r.get("cost") or 0 for r in rr), 5),
            "cost_per_call": round(sum(r.get("cost") or 0 for r in rr) / len(rr), 6),
            "latency_p50": pct(lat, .5), "latency_p95": pct(lat, .95),
            "prompt_tokens_mean": round(st.mean(r.get("prompt_tokens") or 0 for r in rr)),
            "completion_tokens_mean": round(st.mean(r.get("completion_tokens") or 0 for r in rr)),
            "reasoning_tokens_mean": round(st.mean(r.get("reasoning_tokens") or 0 for r in rr)),
            "cached_share": round(sum(r.get("cached_tokens") or 0 for r in rr) / max(1, sum(r.get("prompt_tokens") or 0 for r in rr)), 3),
        }
    out["calls_total"] = len(ok)
    out["text_cost_total"] = round(sum(r.get("cost") or 0 for r in ok), 4)
    out["calls_per_accepted"] = round(len(ok) / max(1, accepted), 2)
    out["text_cost_per_accepted"] = round(out["text_cost_total"] / max(1, accepted), 5)
    return out


def score(hand: list[dict], tol: float, bands: dict, strict: bool = True) -> dict:
    fails: Counter = Counter()
    per_clip = []
    words, ratios = [], []
    quality: Counter = Counter()
    for h in hand:
        tr = AnnotatedTranscript.model_validate(h["script"])
        slots = [{"slot_id": s["slot_id"], "type": s["value"]["type"], "surface": s["value"]["surface"]} for s in h["spec"]["slots"]]
        sl = h["slot"]
        res = B.run_checks(tr, slots, h["spec"]["word_target"], tol, sl["hard_case_type"], sl["pair_half"],
                           band=bands.get(sl["duration_band"]), speaker_gender=sl["profile"]["gender"], strict_tags=strict)
        bad = [r for r in res if r["status"] == "fail"]
        for r in bad:
            fails[r["name"]] += 1
        for r in res:
            if r["status"] == "flag":
                quality["flag:" + r["name"]] += 1
        text = h["views"]["verbatim_l1"]
        w = len(text.split())
        words.append(w)
        ratios.append(w / max(1, h["spec"]["word_target"]))
        per_clip.append({"id": h["script_id"], "words": w, "target_words": h["spec"]["word_target"], "failed": [r["name"] for r in bad]})
    return {"clips": len(hand), "fails_by_check": dict(fails), "clips_failing_any": sum(1 for c in per_clip if c["failed"]),
            "words_total": sum(words), "est_audio_min": round(sum(words) / WPS_SPOKEN / 60, 1),
            "word_ratio_median": round(st.median(ratios), 2) if ratios else None,
            "quality_heuristics": dict(quality), "per_clip": per_clip}


def main(ab: Path, out: Path, tag_b: str = "BPLUS") -> None:
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    snap = json.load(open(ab / "A" / "config_snapshot.json", encoding="utf-8"))["pipeline"]
    tol = snap["validation"]["word_count_tolerance"]
    bands = snap["disfluency_per_band"]
    for arm, d in (("A_current", ab / "A"), ("B_plus_single_llm", ab / tag_b)):
        calls = ab / ("A_calls.jsonl" if arm == "A_current" else f"{tag_b}_calls.jsonl")
        hand = rows(d / "handoff.jsonl")
        planned = len(rows(d / "slots.jsonl"))
        wall = None
        try:
            tag = "A" if arm == "A_current" else tag_b
            wall = int((ab / f"{tag}_end.txt").read_text()) - int((ab / f"{tag}_start.txt").read_text())
        except Exception:  # noqa: BLE001
            pass
        r = {"planned": planned, "kept": len(hand), "wall_s": wall, "calls": calls_summary(calls, len(hand))}
        if arm == "A_current":
            rep = json.load(open(d / "run_report.json", encoding="utf-8"))
            r["run_report"] = {k: rep.get(k) for k in ("planned", "accepted", "review", "rejected_brief", "rejected_script")}
            r["first_attempt_accept"] = sum(1 for h in hand if (h.get("decision") or {}).get("attempt") == 1)
            r["lost"] = r["run_report"]["rejected_brief"] + r["run_report"]["rejected_script"]
        else:
            att = rows(d / "attempts.jsonl")
            first = {}
            for a in att:
                first.setdefault(a["slot_id"], a)
            r["first_attempt_accept"] = sum(1 for a in first.values() if a["ok"])
            r["lost"] = len(rows(d / "rejects.jsonl"))
            r["attempts_total"] = len(att)
            reasons = Counter()
            for a in att:
                for i in a["issues"]:
                    reasons[i.split(":")[0]] += 1
            r["issue_counts_all_attempts"] = dict(reasons)
            r["rejects"] = rows(d / "rejects.jsonl")
        r["scored_with_same_checks"] = score(hand, tol, bands, strict=(arm != "A_current"))
        res[arm] = r
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    # blind set: shuffled, arm hidden, no plan / context
    rng = random.Random(7)
    pool = []
    for arm, d in (("A_current", ab / "A"), ("B_plus_single_llm", ab / tag_b)):
        for h in rows(d / "handoff.jsonl"):
            pool.append((arm, h))
    rng.shuffle(pool)
    blind = out / "blind"
    blind.mkdir(exist_ok=True)
    key = {}
    with open(blind / "handoff.jsonl", "w", encoding="utf-8") as fh:
        for i, (arm, h) in enumerate(pool, 1):
            bid = f"x{i:02d}"
            key[bid] = {"arm": arm, "slot": h["script_id"]}
            keep = {"script_id": bid, "domain": h["domain"], "scenario_id": h["scenario_id"], "slot": {**h["slot"], "slot_id": bid},
                    "views": {"verbatim_l1": h["views"]["verbatim_l1"]}, "tts": h.get("tts"), "status": "accept"}
            fh.write(json.dumps(keep, ensure_ascii=False) + "\n")
    (out / "blind_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")

    lines = ["| | A current | B+ single call |", "|---|---|---|"]
    A, P = res["A_current"], res["B_plus_single_llm"]
    def row(name, a, b):
        lines.append(f"| {name} | {a} | {b} |")
    row("slots planned", A["planned"], P["planned"])
    row("kept", A["kept"], P["kept"])
    row("lost", A["lost"], P["lost"])
    row("accepted on first attempt", A["first_attempt_accept"], P["first_attempt_accept"])
    row("LLM calls", A["calls"]["calls_total"], P["calls"]["calls_total"])
    row("calls per kept clip", A["calls"]["calls_per_accepted"], P["calls"]["calls_per_accepted"])
    row("text cost, USD", A["calls"]["text_cost_total"], P["calls"]["text_cost_total"])
    row("text cost per kept clip, USD", A["calls"]["text_cost_per_accepted"], P["calls"]["text_cost_per_accepted"])
    row("wall time, s (both arms ran at the same time)", A["wall_s"], P["wall_s"])
    row("words kept", A["scored_with_same_checks"]["words_total"], P["scored_with_same_checks"]["words_total"])
    row("estimated audio minutes (words / 2.191)", A["scored_with_same_checks"]["est_audio_min"], P["scored_with_same_checks"]["est_audio_min"])
    row("kept clips failing any gate", A["scored_with_same_checks"]["clips_failing_any"], P["scored_with_same_checks"]["clips_failing_any"])
    row("check failures among kept clips", A["scored_with_same_checks"]["fails_by_check"], P["scored_with_same_checks"]["fails_by_check"])
    row("word-count ratio to target (median)", A["scored_with_same_checks"]["word_ratio_median"], P["scored_with_same_checks"]["word_ratio_median"])
    row("heuristic flags", A["scored_with_same_checks"]["quality_heuristics"], P["scored_with_same_checks"]["quality_heuristics"])
    lines.append("")
    lines.append("Per role: " + json.dumps({"A": A["calls"]["roles"], "B+": P["calls"]["roles"]}, ensure_ascii=False))
    (out / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(Path(sys.argv[1]), Path(sys.argv[2]), *(sys.argv[3:4] or ["BPLUS"]))
