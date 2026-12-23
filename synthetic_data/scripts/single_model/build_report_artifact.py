"""Build the single-HTML comparison report (per-slot transcripts of each arm, stats, gate results, cost projections).

Usage (clone venv, PYTHONPATH=src):
    python build_report_artifact.py AB_DIR OUT_HTML --bank data/scenarios/v1 --arms A=A,BPLUS_v2=BPLUS,BPLUS_v3=BPLUS_v3,BPLUS_v4=BPLUS_v4 --final BPLUS_v4
Each arm is LABEL=RUNDIR under AB_DIR (call logs are AB_DIR/<RUNDIR>_calls.jsonl, timing AB_DIR/<RUNDIR>_start.txt/_end.txt).
Reads files only. Writes OUT_HTML (data embedded) and OUT_HTML with .json suffix (the same data).
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bplus_checks as B  # noqa: E402
import compile_results as C  # noqa: E402

from sdg.models import AnnotatedTranscript  # noqa: E402

WPS = 2.191  # measured spoken words per second of the Muse arm
TTS_USD_PER_HOUR = 0.547  # measured in the PR #31 pilot (79 clips, 29.4 min) and consistent with the earlier Muse run
PLAN_170H_SCRIPTS = 22255  # sdg plan at hours_total 170 (pipeline_validation.md S1), mean target 27.5 s


def rows(p: Path) -> list[dict]:
    return C.rows(p)


def tokens(tr: AnnotatedTranscript) -> list[dict]:
    out: list[dict] = []

    def leaf(s):
        k = s.kind
        if k == "text":
            out.append({"k": "w", "t": s.t})
        elif k == "entity":
            out.append({"k": "e", "t": s.t, "slot": s.slot_id, "wrong": s.variant == "wrong"})
        elif k == "disfluency":
            out.append({"k": "d", "t": s.t, "type": s.type.value})
        elif k == "delivery":
            out.append({"k": "tag", "t": s.tag})
        elif k == "pause":
            out.append({"k": "tag", "t": f"[pause {s.duration_ms} ms]"})

    def walk(seg):
        k = seg.kind
        if k == "repair":
            out.append({"k": "open", "label": "repair"})
            for s in seg.reparandum:
                leaf(s)
            if seg.edit:
                out.append({"k": "edit", "t": seg.edit})
            for s in seg.repair:
                leaf(s)
            out.append({"k": "close"})
        elif k == "negation":
            out.append({"k": "open", "label": f"negation, {seg.polarity}"})
            for s in seg.segments:
                leaf(s)
            out.append({"k": "close"})
        elif k == "condition":
            out.append({"k": "open", "label": f"condition, {seg.relation}"})
            for s in seg.antecedent:
                leaf(s)
            out.append({"k": "mid"})
            for s in seg.consequent:
                leaf(s)
            out.append({"k": "close"})
        else:
            leaf(seg)

    for sent in tr.sentences:
        for seg in sent.segments:
            walk(seg)
        out.append({"k": "br"})
    return out


def arm_data(ab: Path, label: str, run: str, slots: list[dict], bands: dict, tol: float, strict: bool, bank: dict) -> dict:
    d = ab / run
    hand = {h["script_id"]: h for h in rows(d / "handoff.jsonl")}
    att = rows(d / "attempts.jsonl")
    first = {}
    for a in att:
        first.setdefault(a["slot_id"], a)
    is_a = (d / "raw").exists()
    costs = C.a_costs(d) if is_a else C.b_costs(d)
    calls = [c for c in rows(ab / f"{run}_calls.jsonl") if "error" not in c]
    wall = None
    try:
        wall = int((ab / f"{run}_end.txt").read_text()) - int((ab / f"{run}_start.txt").read_text())
    except Exception:  # noqa: BLE001
        pass
    per: dict[str, dict] = {}
    gate_fail = fl_count = tags_total = words_total = 0
    for sl in slots:
        sid = sl["slot_id"]
        h = hand.get(sid)
        c = costs.get(sid, {}) if costs else {}
        row: dict = {"kept": bool(h), "cost": round(c.get("cost", 0), 5) if c else None,
                     "prompt_tokens": round(c.get("prompt_tokens", 0)) if c else None, "cached_tokens": round(c.get("cached_tokens", 0)) if c else None,
                     "calls": round(c.get("calls", 0), 2) if c else None}
        if is_a:
            row["attempts"] = (h or {}).get("decision", {}).get("attempt") if h else None
        else:
            row["attempts"] = sum(1 for x in att if x["slot_id"] == sid) or None
            row["first_issues"] = (first.get(sid) or {}).get("issues", [])
        if h:
            tr = AnnotatedTranscript.model_validate(h["script"])
            slots_chk = [{"slot_id": s["slot_id"], "type": s["value"]["type"], "surface": s["value"]["surface"]} for s in h["spec"]["slots"]]
            res = B.run_checks(tr, slots_chk, h["spec"]["word_target"], tol, sl["hard_case_type"], sl["pair_half"],
                               band=bands.get(sl["duration_band"]), speaker_gender=sl["profile"]["gender"], strict_tags=strict)
            words = len(h["views"]["verbatim_l1"].split())
            segs = list(tr.iter_segments())
            ntag = sum(1 for s in segs if s.kind in ("delivery", "pause"))
            ndis = sum(1 for s in segs if s.kind == "disfluency")
            fails = [r for r in res if r["status"] == "fail"]
            flags = [r["detail"] for r in res if r["status"] == "flag"]
            gate_fail += 1 if fails else 0
            fl_count += len(flags)
            tags_total += ntag
            words_total += words
            row.update({"tokens": tokens(tr), "words": words, "target_words": h["spec"]["word_target"], "sentences": len(tr.sentences),
                        "est_s": round(words / WPS, 1), "tags": ntag, "disfluencies": ndis,
                        "entities": [f"{s['value']['type']}: {s['value']['surface']}" for s in h["spec"]["slots"]],
                        "gates": [{"name": r["name"], "ok": r["status"] == "pass", "detail": r["detail"]} for r in res if r["status"] != "flag"],
                        "flags": flags, "plan": h.get("plan") if not is_a else None,
                        "brief": ((h.get("spec") or {}).get("brief") if is_a else None)})
            if is_a:
                br = h["spec"].get("brief") or {}
                row["plan"] = {"goal": br.get("goal"), "moment": br.get("moment")}
                row["roles"] = f"{br.get('speaker_role', '')} to {br.get('listener_role', '')}"
        per[sid] = row
    kept = len(hand)
    lat = [c["latency_ms"] / 1000 for c in calls]
    pt = sum(c.get("prompt_tokens") or 0 for c in calls)
    total_cost = round(sum(c.get("cost") or 0 for c in calls), 4)
    planned_s = sum(s["target_s"] for s in slots)
    est_s = words_total / WPS
    roles = {}
    for role in sorted({c["role"] for c in calls}):
        rr = [c for c in calls if c["role"] == role]
        l = [c["latency_ms"] / 1000 for c in rr]
        roles[role] = {"calls": len(rr), "cost": round(sum(c.get("cost") or 0 for c in rr), 4), "cost_per_call": round(sum(c.get("cost") or 0 for c in rr) / len(rr), 5),
                       "p50": C.pct(l, .5), "p95": C.pct(l, .95), "prompt_tokens": round(st.mean(c.get("prompt_tokens") or 0 for c in rr)),
                       "reasoning_tokens": round(st.mean(c.get("reasoning_tokens") or 0 for c in rr))}
    summary = {"label": label, "run": run, "kept": kept, "planned": len(slots), "lost": len(slots) - kept, "calls": len(calls), "total_cost": total_cost,
               "cost_per_kept": round(total_cost / kept, 5) if kept else None, "cost_per_planned": round(total_cost / len(slots), 5),
               "calls_per_kept": round(len(calls) / kept, 2) if kept else None, "wall_s": wall,
               "first_attempt": sum(1 for x in first.values() if x["ok"]) if att else sum(1 for h in hand.values() if (h.get("decision") or {}).get("attempt") == 1),
               "first_attempt_basis": "writer call" if att else "script writer attempt only (after the brief stage)",
               "latency_p50": C.pct(lat, .5), "latency_p95": C.pct(lat, .95), "cached_share": round(sum(c.get("cached_tokens") or 0 for c in calls) / pt, 3) if pt else None,
               "prompt_tokens_mean": round(st.mean(c.get("prompt_tokens") or 0 for c in calls)) if calls else None,
               "reasoning_tokens_mean": round(st.mean(c.get("reasoning_tokens") or 0 for c in calls)) if calls else None,
               "words": words_total, "est_audio_min": round(est_s / 60, 1), "planned_min": round(planned_s / 60, 1),
               "audio_over_plan": round(est_s / planned_s, 2) if planned_s else None,
               "tags_per_clip": round(tags_total / kept, 2) if kept else None, "clips_failing_gates": gate_fail, "flags": fl_count, "roles": roles,
               "strict_tags": strict, "temperature": att[0].get("temperature") if att else None}
    return {"summary": summary, "slots": per}


def projection(s: dict, hours_planned: float = 170.0) -> dict:
    """170 h cost from one arm's measured per-slot cost. Two readings of '170 h'."""
    per_slot = s["cost_per_planned"]
    over = s["audio_over_plan"] or 1.0
    out = {}
    scripts = PLAN_170H_SCRIPTS
    text = per_slot * scripts
    tts_h = hours_planned * over
    out["planned170"] = {"scripts": scripts, "text": round(text), "audio_h": round(tts_h, 1), "tts": round(tts_h * TTS_USD_PER_HOUR), "total": round(text + tts_h * TTS_USD_PER_HOUR)}
    sc2 = round(scripts / over)
    text2 = per_slot * sc2
    out["delivered170"] = {"scripts": sc2, "text": round(text2), "audio_h": 170.0, "tts": round(170 * TTS_USD_PER_HOUR), "total": round(text2 + 170 * TTS_USD_PER_HOUR)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ab_dir", type=Path)
    ap.add_argument("out_html", type=Path)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--template", type=Path, default=Path(__file__).with_name("report_template.html"))
    a = ap.parse_args()
    ab = a.ab_dir
    arms = [x.split("=", 1) for x in a.arms.split(",")]
    first_run = ab / arms[0][1]
    slots = rows(first_run / "slots.jsonl")
    snap = json.load(open(first_run / "config_snapshot.json", encoding="utf-8"))["pipeline"]
    bands, tol = snap["disfluency_per_band"], snap["validation"]["word_count_tolerance"]
    cards = {}
    for f in sorted(glob.glob(str(a.bank / "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                c = json.loads(line)
                cards[c["scenario_id"]] = c
    data: dict = {"arms": {}, "slots": [], "final": a.final, "order": [x[0] for x in arms]}
    for label, run in arms:
        data["arms"][label] = arm_data(ab, label, run, slots, bands, tol, strict=not label.startswith("A"), bank=cards)
    for sl in slots:
        card = cards.get(sl["scenario_id"], {})
        data["slots"].append({"slot_id": sl["slot_id"], "domain": sl["domain"], "scenario_id": sl["scenario_id"], "band": sl["duration_band"], "target_s": sl["target_s"],
                              "mode": sl["mode"], "hard_case": sl["hard_case_type"], "gender": sl["profile"]["gender"], "age": sl["profile"]["age_band"],
                              "register": sl["profile"]["speech_register"], "digit_style": sl["digit_style"], "entity_range": sl["entity_count_range"],
                              "title": card.get("title"), "setting": card.get("setting"), "story": card.get("scenario"),
                              "people": card.get("people"), "card_entities": card.get("entities")})
    qf = a.out_html.parent.parent / "comparison" / "blind_scores_unblinded.json"
    if qf.exists():  # blind-read scores (written before the arms were revealed); only the arms that were in the blind set carry them
        q = json.loads(qf.read_text(encoding="utf-8"))["scores"]
        blind_arms = {"A_current": "A", "B_plus_single_llm": a.final}
        agg: dict = {}
        for v in q.values():
            lab = blind_arms[v["arm"]]
            if v["slot"] in data["arms"][lab]["slots"]:
                data["arms"][lab]["slots"][v["slot"]]["quality"] = {"N": v["N"], "C": v["C"], "E": v["E"], "tags": v["tags"]}
            agg.setdefault(lab, []).append(v)
        data["quality"] = {lab: {"n": len(vs), "N": round(st.mean(x["N"] for x in vs), 2), "C": round(st.mean(x["C"] for x in vs), 2), "E": round(st.mean(x["E"] for x in vs), 2),
                                 "strong": round(sum(1 for x in vs if min(x["N"], x["C"], x["E"]) >= 4) / len(vs), 2),
                                 "with_tag": sum(1 for x in vs if x["tags"]), "nonsense": sum(1 for x in vs if "NONSENSE" in x["tags"])} for lab, vs in agg.items()}
    data["projection"] = {label: projection(arm["summary"]) for label, arm in data["arms"].items()}
    data["constants"] = {"tts_usd_per_hour": TTS_USD_PER_HOUR, "wps": WPS, "scripts_170h": PLAN_170H_SCRIPTS,
                         "config": snap.get("config_version") or "pipeline-v3-2026-10-30"}
    a.out_html.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    html = a.template.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    a.out_html.write_text(html, encoding="utf-8")
    print(f"wrote {a.out_html} ({len(html) // 1024} KB); arms: {list(data['arms'])}")
    for label, arm in data["arms"].items():
        s = arm["summary"]
        print(label, {k: s[k] for k in ("kept", "first_attempt", "calls", "total_cost", "cost_per_kept", "est_audio_min", "audio_over_plan", "tags_per_clip", "clips_failing_gates")})
    print(json.dumps(data["projection"], indent=1))


if __name__ == "__main__":
    main()
