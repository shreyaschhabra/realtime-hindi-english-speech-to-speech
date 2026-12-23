"""Compile every run of the single-LLM-vs-current test into one folder so the arms can be compared slot by slot.

Usage (clone venv, PYTHONPATH=src):
    python compile_results.py AB_DIR CFG_DIR OUT_DIR --arm NAME=RUNDIR[:CALLS_FILE] ... [--final NAME] [--meta key=value ...]
Writes under OUT_DIR:
    configs/        pipeline.yaml, domains.yaml, every prompt template the arms used
    plan/slots.jsonl   the 33 planned slots (shared by all arms)
    runs/<arm>/     handoff, attempts, rejects, reports, config snapshot, viewer_context.json (B+), call log
    comparison/per_slot.jsonl and per_slot.csv   one row per slot, columns for every arm
    comparison/summary.json   per-arm totals (cost, calls, tokens, cache, latency, pass rates)
    run_meta.json   commit, model, plan and config facts, template hashes, caveats
No network. No key is read or written.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import statistics as st
from collections import defaultdict
from pathlib import Path


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if path.exists() else []


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    f, c = int(k), min(int(k) + 1, len(xs) - 1)
    return round(xs[f] + (xs[c] - xs[f]) * (k - f), 1)


def a_costs(run: Path) -> dict[str, dict]:
    """Per-slot cost for arm A from the archived raw responses (brief is per scenario, judge and writer per slot)."""
    slots = {r["slot_id"]: r for r in rows(run / "slots.jsonl")}
    by_scn = defaultdict(list)
    for s in slots.values():
        by_scn[s["scenario_id"]].append(s["slot_id"])
    out = {sid: {"cost": 0.0, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0} for sid in slots}
    for f in sorted((run / "raw").glob("*.json")):
        stem = f.stem
        for tag in ("-brief", "-judge", "-writer"):
            if stem.endswith(tag):
                key = stem[: -len(tag)]
                break
        else:
            continue
        key = key.rsplit("-a", 1)[0]
        try:
            u = (json.load(open(f, encoding="utf-8")).get("raw") or {}).get("usage") or {}
        except Exception:  # noqa: BLE001
            continue
        targets = [key] if key in out else by_scn.get(key, [])
        for sid in targets:
            n = len(targets)
            out[sid]["cost"] += (u.get("cost") or 0) / n
            out[sid]["calls"] += 1 / n
            out[sid]["prompt_tokens"] += (u.get("prompt_tokens") or 0) / n
            out[sid]["completion_tokens"] += (u.get("completion_tokens") or 0) / n
            out[sid]["cached_tokens"] += ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) / n
    return out


def b_costs(run: Path) -> dict[str, dict]:
    out: dict[str, dict] = defaultdict(lambda: {"cost": 0.0, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0})
    for a in rows(run / "attempts.jsonl"):
        u = a.get("usage") or {}
        o = out[a["slot_id"]]
        o["cost"] += u.get("cost") or 0
        o["calls"] += 1
        o["prompt_tokens"] += u.get("prompt_tokens") or 0
        o["completion_tokens"] += u.get("completion_tokens") or 0
        o["cached_tokens"] += u.get("cached_tokens") or 0
    return out


def call_stats(calls: list[dict]) -> dict:
    ok = [c for c in calls if "error" not in c]
    lat = [c["latency_ms"] / 1000 for c in ok]
    pt = sum(c.get("prompt_tokens") or 0 for c in ok)
    return {"calls": len(ok), "http_errors": len(calls) - len(ok), "cost_usd": round(sum(c.get("cost") or 0 for c in ok), 5),
            "prompt_tokens_mean": round(st.mean(c.get("prompt_tokens") or 0 for c in ok)) if ok else None,
            "completion_tokens_mean": round(st.mean(c.get("completion_tokens") or 0 for c in ok)) if ok else None,
            "reasoning_tokens_mean": round(st.mean(c.get("reasoning_tokens") or 0 for c in ok)) if ok else None,
            "cached_share_of_prompt": round(sum(c.get("cached_tokens") or 0 for c in ok) / pt, 3) if pt else None,
            "latency_p50_s": pct(lat, .5), "latency_p95_s": pct(lat, .95),
            "hosts": dict(sorted(((h, sum(1 for c in ok if c.get("provider") == h)) for h in {c.get("provider") for c in ok}), key=lambda x: str(x[0])))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ab_dir", type=Path)
    ap.add_argument("cfg_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--arm", action="append", required=True, help="NAME=RUNDIR[:CALLS_FILE]  (first arm named A* is treated as arm A)")
    ap.add_argument("--final", default="", help="the arm to treat as the final B+ in the summary")
    ap.add_argument("--meta", action="append", default=[], help="key=value pairs for run_meta.json")
    a = ap.parse_args()
    out = a.out_dir
    for d in ("configs", "plan", "runs", "comparison"):
        (out / d).mkdir(parents=True, exist_ok=True)

    # configs and prompts
    prompts = {}
    for f in ("pipeline.yaml", "domains.yaml"):
        shutil.copy(a.cfg_dir / f, out / "configs" / f)
    for f in sorted((a.cfg_dir / "prompts").glob("*.md")):
        shutil.copy(f, out / "configs" / f.name)
        prompts[f.name] = sha(f)

    arms: dict[str, dict] = {}
    for spec in a.arm:
        name, rest = spec.split("=", 1)
        run, _, calls = rest.partition("|")
        arms[name] = {"run": a.ab_dir / run, "calls": a.ab_dir / calls if calls else None}

    # shared plan
    first = next(iter(arms.values()))["run"]
    shutil.copy(first / "slots.jsonl", out / "plan" / "slots.jsonl")
    slots = rows(out / "plan" / "slots.jsonl")

    # runs
    summary: dict[str, dict] = {}
    per_arm: dict[str, dict] = {}
    for name, cfg in arms.items():
        run, calls_f = cfg["run"], cfg["calls"]
        dst = out / "runs" / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("handoff.jsonl", "rejects.jsonl", "attempts.jsonl", "run_report.json", "brief_report.json", "config_snapshot.json",
                  "usage.txt", "validation.jsonl"):
            if (run / f).exists():
                shutil.copy(run / f, dst / f)
        vc = run / "viewer_context.jsonl"
        if vc.exists():
            (dst / "viewer_context.json").write_text(json.dumps({r["id"]: r["ctx"] for r in rows(vc)}, ensure_ascii=False, indent=1), encoding="utf-8")
        calls = rows(calls_f) if calls_f and calls_f.exists() else []
        if calls:
            shutil.copy(calls_f, dst / "calls.jsonl")
        for extra in (run.parent / f"{run.name}_stdout.txt",):
            if extra.exists():
                shutil.copy(extra, dst / "stdout.txt")
        hand = {h["script_id"]: h for h in rows(run / "handoff.jsonl")}
        costs = a_costs(run) if (run / "raw").exists() else b_costs(run)
        att = rows(run / "attempts.jsonl")
        first_ok = {}
        for x in att:
            first_ok.setdefault(x["slot_id"], x)
        s = {"planned": len(slots), "kept": len(hand), "lost": len(slots) - len(hand), "call_log": call_stats(calls) if calls else None}
        if att:
            s["attempts"] = len(att)
            s["first_attempt_pass"] = sum(1 for x in first_ok.values() if x["ok"])
            s["temperature"] = att[0].get("temperature")
        elif hand:
            s["first_attempt_pass"] = sum(1 for h in hand.values() if (h.get("decision") or {}).get("attempt") == 1)
            s["first_attempt_note"] = "arm A counts the script writer's attempt number only, after its brief stage"
        if s["kept"]:
            tot = sum(v["cost"] for k, v in costs.items() if k in hand)
            s["text_cost_per_kept_clip_usd"] = round(sum(v["cost"] for v in costs.values()) / s["kept"], 5)
            s["words_kept"] = sum(len(h["views"]["verbatim_l1"].split()) for h in hand.values())
            s["est_audio_min"] = round(s["words_kept"] / 2.191 / 60, 1)
        summary[name] = s
        per_arm[name] = {"hand": hand, "costs": costs, "first": first_ok, "att": att}

    # per-slot comparison
    table = []
    for sl in slots:
        sid = sl["slot_id"]
        row = {"slot_id": sid, "domain": sl["domain"], "scenario_id": sl["scenario_id"], "duration_band": sl["duration_band"],
               "target_s": sl["target_s"], "mode": sl["mode"], "hard_case_type": sl["hard_case_type"], "position": sl["position"],
               "pair_half": sl["pair_half"], "gender": sl["profile"]["gender"], "age_band": sl["profile"]["age_band"],
               "speech_register": sl["profile"]["speech_register"], "digit_style": sl["digit_style"],
               "entity_count_range": "-".join(map(str, sl["entity_count_range"]))}
        for name, d in per_arm.items():
            h = d["hand"].get(sid)
            c = d["costs"].get(sid, {})
            row[f"{name}__kept"] = bool(h)
            row[f"{name}__attempts"] = sum(1 for x in d["att"] if x["slot_id"] == sid) or (h or {}).get("decision", {}).get("attempt")
            row[f"{name}__first_issue"] = "; ".join((d["first"].get(sid) or {}).get("issues", []))[:300]
            row[f"{name}__words"] = len(h["views"]["verbatim_l1"].split()) if h else None
            row[f"{name}__cost_usd"] = round(c.get("cost", 0), 5) if c else None
            row[f"{name}__cached_tokens"] = round(c.get("cached_tokens", 0)) if c else None
            row[f"{name}__entities"] = " | ".join(f"{e['value']['type']}:{e['value']['surface']}" for e in (h or {}).get("spec", {}).get("slots", [])) if h else None
            row[f"{name}__goal"] = ((h or {}).get("plan") or {}).get("goal") if h else None
            row[f"{name}__text"] = h["views"]["verbatim_l1"] if h else None
        table.append(row)
    with open(out / "comparison" / "per_slot.jsonl", "w", encoding="utf-8") as fh:
        for r in table:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "comparison" / "per_slot.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (out / "comparison" / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    snap = json.load(open(next(iter(arms.values()))["run"] / "config_snapshot.json", encoding="utf-8")) if (next(iter(arms.values()))["run"] / "config_snapshot.json").exists() else {}
    meta = {"arms": {n: {"run_dir": str(c["run"].name), "calls_log": c["calls"].name if c["calls"] else None} for n, c in arms.items()},
            "final_b_plus": a.final, "plan": {"slots": len(slots), "scenarios": len({s["scenario_id"] for s in slots}),
                                              "planned_minutes": round(sum(s["target_s"] for s in slots) / 60, 1)},
            "config_fingerprint": snap.get("fingerprint") or snap.get("config_fingerprint"),
            "prompt_template_sha256_12": prompts, **dict(m.split("=", 1) for m in a.meta)}
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"out": str(out), "arms": list(arms), "slots": len(slots)}, indent=1))


if __name__ == "__main__":
    main()
