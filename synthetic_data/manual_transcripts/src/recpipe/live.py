"""Planning helpers behind ``rec run``: the full plan, the scenarios to write, and the settings record of a run."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from recpipe.config import PipelineConfig
from recpipe.lexicon import Lexicons
from recpipe.planner import ClipSlot, Planner, ScenarioPlan
from recpipe.prompting import GenerationSettings
from recpipe.sizing import compute_sizing
from recpipe.taxonomy import Taxonomy


def make_plan(cfg: PipelineConfig, tax: Taxonomy, lex: Lexicons) -> tuple[list[ScenarioPlan], dict[str, list[ClipSlot]]]:
    sz = compute_sizing(cfg)
    plan = Planner(cfg, tax, lex.verb_pairs).plan(sz.scenarios_main, sz.scenarios_reserve)
    slots: dict[str, list[ClipSlot]] = defaultdict(list)
    for c in plan.clips:
        slots[c.scenario_id].append(c)
    return sorted(plan.scenarios, key=lambda s: s.scenario_id), slots


def pick_scenarios(scenarios: list[ScenarioPlan], count: int, ids: list[str] | None) -> list[ScenarioPlan]:
    """Explicit ids, or the first ``count`` scenarios taken round-robin over domains (so a pilot touches as many domains as it can)."""
    if ids:
        by_id = {s.scenario_id: s for s in scenarios}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ValueError(f"unknown scenario ids: {missing}")
        return [by_id[i] for i in ids]
    per_domain: dict[str, list[ScenarioPlan]] = defaultdict(list)
    for s in scenarios:
        per_domain[s.domain].append(s)
    chosen: list[ScenarioPlan] = []
    depth = 0
    while len(chosen) < count and any(len(v) > depth for v in per_domain.values()):
        for d in sorted(per_domain):
            if len(per_domain[d]) > depth and len(chosen) < count:
                chosen.append(per_domain[d][depth])
        depth += 1
    return chosen


def save_settings(out: Path, settings: GenerationSettings, base_url: str, key_env: str | None, cfg: PipelineConfig) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "live_settings.json").write_text(json.dumps({**asdict(settings), "base_url": base_url, "key_env": key_env, "config_version": cfg.config_version},
                                                        indent=2, sort_keys=True) + "\n", encoding="utf-8")
