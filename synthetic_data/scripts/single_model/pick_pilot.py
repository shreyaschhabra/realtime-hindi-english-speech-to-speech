"""Pick a small, balanced pilot from the full plan (1 Nov 2026). No model, no network.

The pilot slots are real slots of the full 140 h plan (same ids, same seeds), chosen so a short run touches every domain, every
duration band, every hard part, both pair halves, every mode and every digit style in about the plan's proportions.

    python scripts/single_model/pick_pilot.py --minutes 30 > runs/pilot_slots.txt
    python scripts/single_model/bplus_run.py --config-dir config --run-dir runs/pilot --only "$(cat runs/pilot_slots.txt)"

Prints the comma list on stdout and a coverage table on stderr.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sdg.config import ConfigManager
from sdg.people import PeopleTagger
from sdg.planner import Planner
from sdg.cards import ScenarioBank, ScenarioChecker

AXES = {
    "band": lambda p: p.duration_band,
    "hard": lambda p: p.hard_case_type.value,
    "mode": lambda p: p.mode.value,
    "digit": lambda p: p.digit_style.value,
    "gender": lambda p: p.profile.gender.value,
    "age": lambda p: p.profile.age_band.value,
    "domain": lambda p: p.domain,
    "pair": lambda p: "pair_half" if p.pair_half else "single",
}


def pick(plans: list, seconds: float) -> list:
    share = {ax: Counter(f(p) for p in plans) for ax, f in AXES.items()}
    total = len(plans)
    groups: dict[str, list] = defaultdict(list)  # a minimal pair is picked whole
    for p in plans:
        groups[p.variant_group_id or p.slot_id].append(p)
    chosen: list = []
    have = {ax: Counter() for ax in AXES}
    used: set[str] = set()
    while sum(p.target_s for p in chosen) < seconds:
        n = len(chosen) + 1

        def gain(group) -> float:
            g = 0.0
            for ax, f in AXES.items():
                for p in group:
                    v = f(p)
                    want = share[ax][v] / total * (n + len(group))
                    g += max(0.0, want - have[ax][v]) / max(want, 0.5)
            return g / len(group)

        best_key, best = None, -1.0
        for key, group in groups.items():  # deterministic: plan order breaks ties
            if key in used:
                continue
            s = gain(group)
            if s > best:
                best_key, best = key, s
        used.add(best_key)
        for p in groups[best_key]:
            chosen.append(p)
            for ax, f in AXES.items():
                have[ax][f(p)] += 1
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", type=Path, default=Path("config"))
    ap.add_argument("--bank", type=Path, default=Path("data/scenarios/v3"))
    ap.add_argument("--resources", type=Path, default=Path("data/resources"))
    ap.add_argument("--minutes", type=float, default=30.0, help="target audio minutes (sum of slot targets)")
    a = ap.parse_args()
    loaded = ConfigManager(a.config_dir).load()
    bank = ScenarioBank(a.bank, loaded.pipeline.scenario_set_version, ScenarioChecker([d.name for d in loaded.domains.domains]))
    bank.load()
    plans = Planner(loaded, PeopleTagger.from_directory(a.resources)).plan(tuple(bank.cards), bank_counts=bank.manifest().domain_counts)
    chosen = pick(plans, a.minutes * 60)
    print(",".join(p.slot_id for p in chosen))
    secs = sum(p.target_s for p in chosen)
    print(f"{len(chosen)} slots, {secs / 60:.1f} min of targets, {len({p.scenario_id for p in chosen})} scenarios, "
          f"{len({p.domain for p in chosen})} domains, {sum(1 for p in chosen if p.pair_half)} pair halves", file=sys.stderr)
    for ax, f in AXES.items():
        if ax == "domain":
            continue
        c = Counter(f(p) for p in chosen)
        print(f"  {ax:7s} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
