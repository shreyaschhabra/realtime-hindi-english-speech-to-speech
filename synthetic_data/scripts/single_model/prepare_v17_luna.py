"""Prepare and render 15 v17 prompts with the real pipeline, without a model call."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys


def main():
    repo = Path(__file__).resolve().parents[2]
    out = Path(os.environ.get("SDG_REVIEW_RUN_DIR", str(repo / "runs/v17_luna_20261106")))
    sys.path[:0] = [str(repo / "src"), str(repo / "scripts" / "single_model")]
    import bplus_run as runner
    from sdg.planner import Planner

    config = out / "config"
    (config / "prompts").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repo / "config" / "domains.yaml", config / "domains.yaml")
    shutil.copyfile(repo / "config_runs" / "pipeline-v23-2026-11-06-v17.yaml", config / "pipeline.yaml")
    shutil.copyfile(repo / "config" / "prompts" / "writer_single_v17.md", config / "prompts" / "writer_single_v17.md")
    args = argparse.Namespace(config_dir=config, bank=repo / "data/scenarios/v3", resources=repo / "data/resources",
                              provider=str(repo / "scripts/single_model/fake_provider_v13.py") + ":build",
                              run_dir=out / "preflight", export_dir=None, similarity="off", temperature=None,
                              max_reattempts=2, trim_menu=True)
    run = runner.Run(args)
    plans = Planner(run.loaded, run.tagger).plan(tuple(run.bank.cards), bank_counts=run.bank.manifest().domain_counts)
    candidates = defaultdict(list)
    for plan in plans:
        if not plan.variant_group_id and plan.duration_band in {"d10_20", "d20_40"}:
            candidates[plan.domain].append(plan)
    rng = random.Random(17)
    domains = sorted(candidates)
    rng.shuffle(domains)
    selected = [rng.choice(candidates[domain]) for domain in domains[:15]]
    assert len(selected) == 15
    by_id = {card.scenario_id: card for card in run.bank.cards}
    preview = out / "preflight" / "prompts"
    preview.mkdir(exist_ok=True)
    records = []
    for original in selected:
        card = by_id[original.scenario_id]
        plan = run.fit_plan(card, original)
        roles = run.roles(card, plan, Counter(), random.Random(card.scenario_id))
        card = run.card_for_slot(card, plan)
        focus = runner.T.focus(card, plan, roles)
        prefer = runner.T.fact_preference(card, focus, max(1, round(plan.target_s * run.wps * 0.95)))
        facts = run.facts_for(card, plan, prefer)
        fields = run.fields(card, plan, roles, None, None, "", "", facts, focus)
        prompt, template_hash = run.renderer.render(run.template, **fields)
        assert "${" not in prompt and "# Marks" not in prompt and "## Score" not in prompt
        assert "English words in Devanagari: when you use one of these" not in prompt
        assert "no polite filler" not in prompt and "at most twice" not in prompt
        assert "No hello" not in prompt and "Do not open with a greeting" not in prompt
        (preview / f"{plan.slot_id}.md").write_text(prompt, encoding="utf-8")
        records.append({"slot": original.model_dump(mode="json"), "fitted_hard_case": plan.hard_case_type.value,
                        "roles": roles, "code_mix": fields["code_mix_level"], "word_window": fields["word_window"],
                        "template_sha256": template_hash, "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()})
    (out / "selected_slots.txt").write_text(",".join(plan.slot_id for plan in selected) + "\n", encoding="utf-8")
    (out / "selection.json").write_text(json.dumps({
        "selection_seed": 17, "rule": "shuffle domains, choose one unpaired 10-40-second slot per first 15 domains",
        "planned_population": len(plans), "count": len(selected), "model": "gpt-6-luna",
        "model_calls_so_far": 0, "config_fingerprint": run.loaded.fingerprint,
        "bank_fingerprint": run.bank.manifest().content_fingerprint, "slots": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rendered": len(records), "domains": len({plan.domain for plan in selected}),
                      "code_mix": dict(Counter(record["code_mix"] for record in records)),
                      "gender": dict(Counter(plan.profile.gender.value for plan in selected)),
                      "hard_cases": dict(Counter(record["fitted_hard_case"] for record in records)),
                      "model_calls": 0}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
