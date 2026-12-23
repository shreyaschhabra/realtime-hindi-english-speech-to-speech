"""Replay the v11 consistency checks over accepted clips of earlier runs and cross them with the hand labels. Offline.

    python scripts/single_model/v11_consistency_replay.py --runs-root <runs> --labels SP/my_labels.json \
        prompt_tune8/muse_v8 prompt_tune9/opus_v9 prompt_tune11/scratch_v10 prompt_tune11/scratch_v10_med
"""
from __future__ import annotations

import argparse
import ast
import collections
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v11_consistency as C  # noqa: E402
from sdg.models import ScenarioCard  # noqa: E402


def facts_from_prompt(prompt: str) -> list[dict]:
    tail = prompt.split("@@CACHE@@")[-1]
    rows = [{"slot_id": m.group(1), "say": m.group(2), "what": m.group(3), "means": m.group(4)}
            for m in re.finditer(r'^- (\w+_\d+): "(.*?)" \((.*); means (.*)\)\s*$', tail, re.M)]
    if rows:
        return rows
    m = re.search(r"Facts for this clip, chosen in advance[^\n]*\n(\[.*?\])\n", tail, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            return []
    return []


def entities(card, row, prompt) -> list[dict]:
    rows = [{"slot_id": s["slot_id"], "type": s["value"]["type"], "surface": s["value"]["surface"]} for s in row["spec"]["slots"]]
    facts = facts_from_prompt(prompt or "")
    by_sid = {f["slot_id"]: f for f in facts}
    own: dict = {}
    for item in (row.get("plan") or {}).get("entities") or []:
        m = re.fullmatch(r"E(\d+)", str(item.get("ref", "")).strip()) if isinstance(item, dict) else None
        if m and 1 <= int(m.group(1)) <= len(card.entities):
            e = card.entities[int(m.group(1)) - 1]
            if e.type.value in {r["type"] for r in rows} and not any(f["slot_id"].startswith(e.type.value) for f in facts):
                own.setdefault(e.type.value, []).append(e.description)
    out, counters = [], {}
    for r in rows:
        f = by_sid.get(r["slot_id"])
        if f:
            out.append({**r, "what": f.get("what", ""), "means": f.get("means", "")})
            continue
        k = counters[r["type"]] = counters.get(r["type"], 0) + 1
        d = own.get(r["type"], [])
        out.append({**r, "what": d[k - 1] if k <= len(d) else "", "means": ""})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--bank", default="data/scenarios/v6")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cards = {c.scenario_id: c for c in (ScenarioCard.model_validate(json.loads(l)) for f in glob.glob(f"{a.bank}/*.jsonl")
                                         for l in open(f, encoding="utf-8") if l.strip())}
    labels = json.load(open(a.labels, encoding="utf-8"))["labels"]
    hits = collections.Counter()
    by_label = collections.defaultdict(collections.Counter)
    n = 0
    lab_n = collections.Counter()
    for run in a.runs:
        base = Path(a.runs_root) / run / "text"
        prompts = {}
        for line in open(base / "viewer_context.jsonl", encoding="utf-8"):
            r = json.loads(line)
            ctx = r["ctx"]
            if isinstance(ctx, str):
                try:
                    ctx = ast.literal_eval(ctx)
                except (ValueError, SyntaxError):
                    ctx = {}
            prompts[r["id"]] = (ctx or {}).get("prompt", "")
        for line in open(base / "handoff.jsonl", encoding="utf-8"):
            row = json.loads(line)
            if row.get("status") != "accept":
                continue
            n += 1
            sid = row["script_id"]
            lab = labels.get(run, {}).get(sid, "unlabelled")
            lab_n[lab] += 1
            ents = entities(cards[row["scenario_id"]], row, prompts.get(sid, ""))
            res = C.run(row["views"]["verbatim_l1"], ents)
            for c in res:
                hits[c["name"]] += 1
                by_label[c["name"]][lab] += 1
                print(f"[{run}] {sid} ({lab}) {c['name']}: {c['detail'][:220]}")
                print("    text:", row["views"]["verbatim_l1"][:300])
    print(f"\n{n} accepted clips; labels {dict(lab_n)}")
    for k, v in hits.most_common():
        print(f"  {k}: {v} hits, by label {dict(by_label[k])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
