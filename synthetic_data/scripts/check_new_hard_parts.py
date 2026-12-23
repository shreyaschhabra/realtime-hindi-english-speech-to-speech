"""Plan-level check for the refusal_confirmation and approximate_relative hard parts (read-only, no model). Written 31 Oct 2026.

Reports slot counts per hard-case type, and for approximate_relative slots whether the scenario card describes an amount, a time or a date
(otherwise the brief can have no target and the slot would be retried or rejected). Exit code 1 if any such slot has no target type on its card.
"""
import sys
from collections import Counter
from pathlib import Path

from sdg.cards import ScenarioBank
from sdg.config import ConfigManager
from sdg.models import HardCaseType, SlotType
from sdg.people import PeopleTagger
from sdg.planner import Planner

REPO = Path(__file__).resolve().parents[1]
config = ConfigManager(REPO / "config").load()
bank = ScenarioBank(REPO / "data/scenarios/v3", config.pipeline.scenario_set_version)
cards = bank.load()
by_id = {c.scenario_id: c for c in cards}
plans = Planner(config, PeopleTagger.from_directory(REPO / "data/resources")).plan(cards, bank_counts=bank.manifest().domain_counts)
slots = plans.slots if hasattr(plans, "slots") else plans
kinds = Counter(s.hard_case_type.value for s in slots)
total = len(slots)
print(f"slots {total}")
for k, n in sorted(kinds.items(), key=lambda kv: -kv[1]):
    print(f"  {k:24s} {n:6d}  {n / total:6.1%}")
fit = {SlotType.AMOUNT_INR, SlotType.TIME, SlotType.DATE}
approx = [s for s in slots if s.hard_case_type is HardCaseType.APPROXIMATE_RELATIVE]
no_target = [s for s in approx if not ({e.type for e in by_id[s.scenario_id].entities} & fit)]
print(f"approximate_relative slots: {len(approx)}; on cards with no amount, time or date entity: {len(no_target)} across {len({s.scenario_id for s in no_target})} scenarios")
by_type = Counter(t.value for s in approx for t in ({e.type for e in by_id[s.scenario_id].entities} & fit))
print("  target types available on those cards (count of slots x type):", dict(by_type))
sys.exit(1 if no_target else 0)
