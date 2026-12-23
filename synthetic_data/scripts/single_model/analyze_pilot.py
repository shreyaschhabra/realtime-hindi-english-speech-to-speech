"""Analyse a pilot run (1 Nov 2026): acceptance, attempts, failure reasons per gate, cost, cache, latency, words against target,
hard parts, punctuation, tags, disfluencies, entities, similarity, and plan quotas against what was accepted.

    python scripts/single_model/analyze_pilot.py runs/pilot            # prints a report, writes runs/pilot/pilot_analysis.json

No model, no network. Reads run_report.json, slots.jsonl, attempts.jsonl, handoff.jsonl, rejects.jsonl.
"""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import hindi_punct as P  # noqa: E402


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))] if xs else None


def issue_gate(issue: str) -> str:
    s = issue.lower()
    for key, name in (("not json", "parse"), ("schema", "schema"), ("validation error", "schema"), ("words is too", "word_count"),
                      ("delivery tag", "delivery_tags"), ("disfluenc", "disfluency_budget"), ("missing ", "entity_presence"),
                      ("not tagged", "entity_tagging"), ("unknown slot", "slot_references"), ("digit or latin", "level1_format"),
                      ("punctuation", "level1_format"), ("quotation", "level1_format"), ("sentence does not end", "level1_format"),
                      ("sentence starts", "level1_format"), ("similar", "similarity"), ("granite", "similarity"), ("opening", "opening_cap"),
                      ("negat", "hard_case"), ("condition", "hard_case"), ("repair", "hard_case"), ("refuse", "hard_case"), ("confirm", "hard_case"),
                      ("approximate", "hard_case"), ("hard", "hard_case"), ("entities, ", "entity_count"), ("entity count", "entity_count"),
                      ("distinct", "entity_count"), ("catalog", "catalog_choice"), ("cannot be read", "entity_unsupported"),
                      ("gloss", "entity_unsupported"), ("value_label", "no_values"), ("ref ", "entity_ref"), ("not one of", "entity_ref"),
                      ("llmcallerror", "network"), ("http", "network")):
        if key in s:
            return name
    return "other"


def main(run: Path) -> int:
    rp = run / "run_report.json"  # absent while a run is still going
    report = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {"planned": len(read(run / "slots.jsonl")), "wall_s": None, "running": True}
    slots = {s["slot_id"]: s for s in read(run / "slots.jsonl")}
    attempts = read(run / "attempts.jsonl")
    hand = read(run / "handoff.jsonl")
    rejects = read(run / "rejects.jsonl")
    out: dict = {"run_report": report}
    planned = report["planned"]
    acc = len(hand)
    by_slot = defaultdict(list)
    for a in attempts:
        by_slot[a["slot_id"]].append(a)
    calls = len(attempts)
    first_ok = sum(1 for s, xs in by_slot.items() if any(a["attempt"] in (0, 1) and a["ok"] for a in xs) and min(a["attempt"] for a in xs if a["ok"]) == min(a["attempt"] for a in xs))
    acc_ids = {h["slot"]["slot_id"] if isinstance(h.get("slot"), dict) else h.get("slot_id") for h in hand}
    calls_acc = [len(by_slot[s]) for s in acc_ids if s in by_slot]
    out["acceptance"] = {"planned": planned, "accepted": acc, "rejected": len(rejects), "accepted_share": round(acc / planned, 3),
                         "calls": calls, "calls_per_accepted": round(calls / max(acc, 1), 2), "first_call_pass": first_ok,
                         "first_call_pass_share": round(first_ok / planned, 3),
                         "attempts_needed_by_accepted": dict(Counter(calls_acc))}
    # failure reasons per gate (every failed attempt, every issue)
    gates = Counter()
    examples = defaultdict(list)
    for a in attempts:
        if a["ok"]:
            continue
        for issue in a.get("issues") or ["(no issue text)"]:
            g = issue_gate(str(issue))
            gates[g] += 1
            if len(examples[g]) < 4:
                examples[g].append(str(issue)[:220])
    failed_attempts = sum(1 for a in attempts if not a["ok"])
    out["failures"] = {"failed_attempts": failed_attempts, "issues_by_gate": dict(gates.most_common()), "examples": dict(examples)}
    # cost, tokens, cache, latency
    usage = [a.get("usage") or {} for a in attempts]
    num = lambda k: [u[k] for u in usage if isinstance(u.get(k), (int, float))]  # noqa: E731
    cost, pt, ct, rt, cached, lat = num("cost"), num("prompt_tokens"), num("completion_tokens"), num("reasoning_tokens"), num("cached_tokens"), [a["latency_s"] for a in attempts if a.get("latency_s")]
    out["cost"] = {"total_usd": round(sum(cost), 4), "per_call_usd": round(sum(cost) / max(len(cost), 1), 5), "per_accepted_usd": round(sum(cost) / max(acc, 1), 5),
                   "calls_with_cost": len(cost), "prompt_tokens_mean": round(st.mean(pt)) if pt else None, "completion_tokens_mean": round(st.mean(ct)) if ct else None,
                   "reasoning_tokens_mean": round(st.mean(rt)) if rt else None, "cached_tokens_total": sum(cached),
                   "cached_share_of_prompt": round(sum(cached) / sum(pt), 3) if pt and sum(pt) else None, "calls_with_cache_read": sum(1 for c in cached if c > 0),
                   "latency_p50_s": q(lat, 0.5), "latency_p95_s": q(lat, 0.95), "wall_s": report.get("wall_s"),
                   "projection_full_run_usd": round(sum(cost) / max(acc, 1) * 17305, 1)}
    # accepted clips
    rows = []
    for h in hand:
        sl = h.get("slot") or slots.get(h.get("slot_id"), {})
        sid = sl.get("slot_id") or h.get("slot_id")
        v = h.get("views") or {}
        text = v.get("verbatim_l1", "")
        spoken = v.get("tts_spoken", "")
        words = len(P.words(text))
        target = h.get("spec", {}).get("word_target") or h.get("word_target") or round(float(sl.get("target_s", 0)) * 2.1)
        tags = re.findall(r"<[^>]+>", spoken)
        rows.append({"slot_id": sid, "band": sl.get("duration_band"), "hard": sl.get("hard_case_type"), "pair": sl.get("pair_half"),
                     "mode": sl.get("mode"), "digit": sl.get("digit_style"), "words": words, "target": target, "ratio": round(words / target, 3) if target else None,
                     "tags": len(tags), "tag_kinds": tags, "marks": Counter(ch for ch in text if ch in "।?!,;:\"'“”‘’—…-॰"),
                     "pred_s": round(words / 2.06, 1), "max_cos": (h.get("similarity") or {}).get("max_cos"), "text": text,
                     "entities": len(h.get("entity_spans") or v.get("entity_spans") or [])})
    out["accepted_rows"] = len(rows)
    if rows:
        ratios = [r["ratio"] for r in rows if r["ratio"]]
        out["length"] = {"words_ratio_p05_p50_p95": [q(ratios, .05), q(ratios, .5), q(ratios, .95)],
                         "words_by_band": {b: [q([r["words"] for r in rows if r["band"] == b], p) for p in (0, .5, 1)] for b in sorted({r["band"] for r in rows})},
                         "predicted_seconds_max": max(r["pred_s"] for r in rows), "over_60s_at_2.06": sum(1 for r in rows if r["pred_s"] > 60),
                         "total_predicted_minutes": round(sum(r["pred_s"] for r in rows) / 60, 1)}
        marks = Counter()
        for r in rows:
            marks.update(r["marks"])
        out["punctuation"] = {"marks_total": dict(marks.most_common()), "clips_with_comma": sum(1 for r in rows if r["marks"].get(",")),
                              "clips_with_question": sum(1 for r in rows if r["marks"].get("?")), "clips_with_exclamation": sum(1 for r in rows if r["marks"].get("!"))}
        tk = Counter(t for r in rows for t in r["tag_kinds"])
        out["delivery_tags"] = {"per_clip_mean": round(st.mean(r["tags"] for r in rows), 2), "kinds": dict(tk.most_common())}
        cos = [r["max_cos"] for r in rows if isinstance(r["max_cos"], (int, float))]
        out["similarity"] = {"max_cos_p50": q(cos, .5), "max_cos_max": max(cos) if cos else None, "n": len(cos)}
        out["coverage_accepted"] = {k: dict(Counter(r[k] for r in rows)) for k in ("band", "hard", "mode", "digit")}
        out["openings"] = dict(Counter(" ".join(P.words(r["text"])[:3]) for r in rows).most_common(5))
    out["rejects"] = [{"slot_id": r.get("slot_id"), "reasons": [str(x)[:200] for x in (r.get("issues") or r.get("reasons") or [])][:4]} for r in rejects]
    (run / "pilot_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (run / "pilot_rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for k, v in out.items():
        if k in ("accepted_rows",):
            continue
        print(f"== {k}\n{json.dumps(v, ensure_ascii=False, indent=1, default=str)[:3000]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
