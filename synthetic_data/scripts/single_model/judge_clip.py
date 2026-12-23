"""v11 judge scaffold: a cheap LLM judge with a 6-item yes/no checklist for one accepted clip, plus a calibration against hand labels.
NOTHING here calls a model unless --live is passed; the default judge is a FAKE (deterministic, offline) for tests and dry runs.

    # dry run (fake judge): agreement of the fake with the labels, and the prompts it would send
    python scripts/single_model/judge_clip.py calibrate --runs-root <runs> --labels SP/my_labels.json --dump-prompts SP/v11_tmp/judge_prompts \
        prompt_tune8/muse_v8 prompt_tune9/opus_v9 prompt_tune11/scratch_v10
    # live (caller only): the key is read from the environment at call time, never stored or printed
    OPENROUTER_API_KEY=... python scripts/single_model/judge_clip.py calibrate --live --model <model id> ...

Pieces: build_prompt(row, card, ents) -> str; parse(text) -> dict; score_row(row, card, ents, judge) -> dict;
calibrate(rows, labels, judge) -> report (confusion matrix + per-item yes rates by label); fake_judge; openrouter_judge (pluggable).
"""
from __future__ import annotations

import argparse
import ast
import collections
import glob
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ITEMS = ("goal_met", "consistent_with_situation", "no_internal_contradiction", "plausible_values_units", "register_and_gender_ok",
         "natural_spoken_hindi")
OVERALL = ("good", "flawed", "poor")
QUESTIONS = {
    "goal_met": "Does the clip itself achieve the stated goal (everything the goal names is said)?",
    "consistent_with_situation": "Is it consistent with the situation and the facts (what already happened, what is still to come, who has what)?",
    "no_internal_contradiction": "Is it free of internal contradictions (times of day, dates vs tense, amounts, who does what)?",
    "plausible_values_units": "Are all values plausible for what they describe, with fitting units and sizes (a fee below the price, kilowatts for a generator)?",
    "register_and_gender_ok": "Are register, address form (आप / तुम / तू) and gender endings (speaker's own verbs, verbs to the listener) correct?",
    "natural_spoken_hindi": "Is it natural spoken Hindi a real person would say (no bare list of numbers, no bookish words, fillers in natural places)?",
}


def build_prompt(row: dict, card, ents: list[dict]) -> str:
    roles = (row.get("v9") or {}).get("roles") or {}
    prof = row["slot"]["profile"]
    people = {p.role: p.description for p in card.people}
    sp, li = roles.get("speaker", "?"), roles.get("listener", "?")
    facts = "; ".join(f'{e["surface"]} ({e.get("what") or e["type"]})' + (f' = {e["means"]}' if e.get("means") else "") for e in ents) or "none"
    checklist = "\n".join(f'- {k}: {q}' for k, q in QUESTIONS.items())
    return (
        "You check one short Hindi clip written for a speech dataset. Answer only with one JSON object.\n"
        f"Situation: {card.scenario}\n"
        f"Speaker: {sp} ({people.get(sp, '')}); a {prof['gender']} speaker, {prof['age_band'].replace('_', ' ')}, register {prof['speech_register']}.\n"
        f"Listener: {li} ({people.get(li, '')}); listener gender: {roles.get('listener_gender', 'unspecified')}.\n"
        f"Goal: {(row.get('plan') or {}).get('goal', '')}\n"
        f"Values in the clip: {facts}\n"
        f"Clip: {row['views']['verbatim_l1']}\n"
        "Checklist (true = yes, false = no):\n" + checklist + "\n"
        'Then "overall": "good" (no real defect), "flawed" (usable but with a defect a listener would notice) or "poor" (wrong, '
        'contradictory or unnatural enough to drop), and "reason": one line naming the main defect, or "none".\n'
        'JSON: {"goal_met": true, "consistent_with_situation": true, "no_internal_contradiction": true, "plausible_values_units": true, '
        '"register_and_gender_ok": true, "natural_spoken_hindi": true, "overall": "good", "reason": "none"}'
    )


def parse(text: str) -> dict:
    """The judge's JSON -> {items..., overall, reason}; raises ValueError when it is unusable."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON object in the judge reply")
    obj = json.loads(m.group(0))
    out = {k: bool(obj.get(k)) for k in ITEMS}
    ov = str(obj.get("overall", "")).strip().lower()
    if ov not in OVERALL:
        raise ValueError(f"overall must be one of {OVERALL}, got {ov!r}")
    out["overall"] = ov
    out["reason"] = str(obj.get("reason", ""))[:200]
    return out


# ---------------------------------------------------------------- judges: a function prompt -> reply text
def fake_judge(prompt: str) -> str:
    """Offline stand-in: marks values implausible when the v11 consistency checks fire on the clip, short clips as unnatural.
    It says nothing about quality; it exists so the scaffold and the calibration maths can be tested without a model."""
    import v11_consistency as C

    clip = re.search(r"^Clip: (.*)$", prompt, re.M).group(1)
    vals = re.search(r"^Values in the clip: (.*)$", prompt, re.M).group(1)
    ents = []
    for part in vals.split("; ") if vals != "none" else []:
        m = re.match(r"(.*?) \((.*?)\)(?: = .*)?$", part)
        if m:
            what = m.group(2)
            typ = "quantity_unit" if re.search(r"kilowatt|capacity|weight|litre|quintal", what) else "other"
            ents.append({"slot_id": "x_1", "type": typ, "surface": m.group(1), "what": what, "means": ""})
    bad_units = bool(C.unit_fit(clip, ents))
    short = len(clip.split()) < 15
    out = {k: True for k in ITEMS}
    out["plausible_values_units"] = not bad_units
    out["natural_spoken_hindi"] = not short
    out["overall"] = "poor" if bad_units else ("flawed" if short else "good")
    out["reason"] = "unit does not fit" if bad_units else ("too short to be natural" if short else "none")
    return json.dumps(out)


def openrouter_judge(model: str, effort: str | None = None, timeout: float = 120.0):
    """A live judge through OpenRouter's chat completions API. The key is read from OPENROUTER_API_KEY at call time and never stored,
    logged or written. Only built when the caller passes --live."""
    import urllib.request

    def call(prompt: str) -> str:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0}
        if effort:
            body["reasoning"] = {"effort": effort}
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https URL
            return json.loads(r.read())["choices"][0]["message"]["content"]

    return call


# ---------------------------------------------------------------- scoring and calibration
def score_row(row: dict, card, ents: list[dict], judge) -> dict:
    prompt = build_prompt(row, card, ents)
    try:
        res = parse(judge(prompt))
    except Exception as exc:  # noqa: BLE001 - one bad reply is recorded, not fatal
        res = {"error": str(exc)[:200]}
    return {"script_id": row["script_id"], "prompt": prompt, **res}


def calibrate(scored: list[dict], labels: dict[str, str]) -> dict:
    """labels: script key -> good/flawed/poor. Confusion matrix (label x judge), exact agreement, 'drop' agreement (poor vs not),
    and per checklist item the share of 'yes' by human label (an item that says yes to poor clips as often as to good ones is useless)."""
    conf = {a: {b: 0 for b in OVERALL + ("error",)} for a in OVERALL}
    item = {k: {a: [0, 0] for a in OVERALL} for k in ITEMS}
    n = agree = drop_agree = 0
    for s in scored:
        lab = labels.get(s["key"])
        if lab not in OVERALL:
            continue
        n += 1
        got = s.get("overall", "error")
        conf[lab][got] += 1
        agree += got == lab
        drop_agree += (got == "poor") == (lab == "poor")
        for k in ITEMS:
            if k in s:
                item[k][lab][0] += bool(s[k])
                item[k][lab][1] += 1
    rates = {k: {a: (round(v[0] / v[1], 2) if v[1] else None) for a, v in d.items()} for k, d in item.items()}
    return {"n": n, "exact_agreement": round(agree / n, 3) if n else None, "drop_agreement": round(drop_agree / n, 3) if n else None,
            "confusion_label_x_judge": conf, "item_yes_rate_by_label": rates}


def load_rows(runs_root: str, runs: list[str], bank: str):
    from sdg.models import ScenarioCard
    from v11_consistency_replay import entities

    cards = {c.scenario_id: c for c in (ScenarioCard.model_validate(json.loads(l)) for f in glob.glob(f"{bank}/*.jsonl")
                                         for l in open(f, encoding="utf-8") if l.strip())}
    for run in runs:
        base = Path(runs_root) / run / "text"
        prompts = {}
        vc = base / "viewer_context.jsonl"
        if vc.is_file():
            for line in open(vc, encoding="utf-8"):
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
            card = cards[row["scenario_id"]]
            yield run, row, card, entities(card, row, prompts.get(row["script_id"], ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("calibrate",))
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--bank", default="data/scenarios/v6")
    ap.add_argument("--live", action="store_true", help="call the real judge model (costs money; the caller decides)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--dump-prompts", default=None)
    ap.add_argument("--out", default=None, help="write the scored rows (jsonl) here")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.live:
        if not a.model:
            ap.error("--live needs --model")
        judge = openrouter_judge(a.model, a.effort)
        print(f"LIVE judge {a.model}: the key is read from the environment per call", flush=True)
    else:
        judge = fake_judge
        print("FAKE judge (offline; agreement numbers say nothing about a real judge)", flush=True)
    labels_raw = json.load(open(a.labels, encoding="utf-8"))["labels"]
    labels = {f"{run}/{sid}": v for run, d in labels_raw.items() for sid, v in d.items()}
    scored = []
    for run, row, card, ents in load_rows(a.runs_root, a.runs, a.bank):
        s = score_row(row, card, ents, judge)
        s["key"] = f"{run}/{row['script_id']}"
        scored.append(s)
        if a.dump_prompts:
            Path(a.dump_prompts).mkdir(parents=True, exist_ok=True)
            (Path(a.dump_prompts) / f"{run.replace('/', '__')}__{row['script_id']}.txt").write_text(s["prompt"], encoding="utf-8")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            for s in scored:
                fh.write(json.dumps({k: v for k, v in s.items() if k != "prompt"}, ensure_ascii=False) + "\n")
    rep = calibrate(scored, labels)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    lens = [len(s["prompt"]) for s in scored]
    print(f"{len(scored)} clips judged; prompt chars mean {sum(lens) // max(1, len(lens))}, max {max(lens) if lens else 0}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
