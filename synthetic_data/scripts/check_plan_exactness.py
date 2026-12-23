"""Re-measure plan exactness (tests/validation/x04 T1) and the age-voice check (q03) on the current config and bank. No model, no network, read-only.

Usage: python scripts/check_plan_exactness.py [config_dir] [bank_dir] [resources_dir]      (defaults: config, data/scenarios/v3, data/resources)
Prints PASS or FAIL per check with counts; exit code 1 if any check fails. Written 31 Oct 2026 for the 140 h plan on scen-v2 (STATE E30).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sdg.cards import ScenarioBank
from sdg.config import ConfigManager
from sdg.models import AgeBand, Gender
from sdg.people import PeopleTagger
from sdg.planner import Planner

REPO = Path(__file__).resolve().parents[1]
config_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "config"
bank_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "data/scenarios/v3"
res_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else REPO / "data/resources"
config = ConfigManager(config_dir).load()
p = config.pipeline
bank = ScenarioBank(bank_dir, p.scenario_set_version)
cards = bank.load()
by_id = {c.scenario_id: c for c in cards}
counts = bank.manifest().domain_counts
tagger = PeopleTagger.from_directory(res_dir)
planner = Planner(config, tagger)
plans_a = planner.plan(cards, bank_counts=counts)
plans_b = planner.plan(cards, bank_counts=counts)
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    results.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


q = p.quotas
AXES = {"gender": (lambda s: s.profile.gender.value, {k.value: v for k, v in q.gender.items()}),
        "speech_register": (lambda s: s.profile.speech_register.value, {k.value: v for k, v in q.speech_register.items()}),
        "age_band": (lambda s: s.profile.age_band.value, {k.value: v for k, v in q.age_band.items()}),
        "mode": (lambda s: s.mode.value, {k.value: v for k, v in q.mode.items()}),
        "duration_band": (lambda s: s.duration_band, {b.name: b.share for b in p.duration_bands}),
        "digit_style": (lambda s: s.digit_style.value, {k.value: v for k, v in q.digit_style.items()})}
dump = lambda ps: json.dumps([s.model_dump(mode="json") for s in ps], sort_keys=True)  # noqa: E731
n = len(plans_a)
hours = sum(s.target_s for s in plans_a) / 3600
by_domain, by_scen = defaultdict(list), defaultdict(list)
for s in plans_a:
    by_domain[s.domain].append(s)
    by_scen[s.scenario_id].append(s)

check("1 determinism", dump(plans_a) == dump(plans_b), "two plans from the same config and bank are identical" if dump(plans_a) == dump(plans_b) else "plans differ")
check("2 size and hours", abs(hours - p.budget.hours_total) < 0.1, f"{n} slots, {hours:.3f} h from targets against hours_total {p.budget.hours_total:g}")
check("3 unique slot ids", len({s.slot_id for s in plans_a}) == n, f"{len({s.slot_id for s in plans_a})} unique of {n}")
cap = p.budget.max_scripts_per_scenario
sizes = [len(v) for v in by_scen.values()]
check("4 slots per scenario within the cap", max(sizes) <= cap and len(by_scen) == len(cards), f"{len(by_scen)} scenarios, {min(sizes)} to {max(sizes)} slots each, cap {cap}")
worst = 0.0
for d, ss in by_domain.items():
    for axis, (fn, share) in AXES.items():
        got = Counter(fn(s) for s in ss)
        for k, sh in share.items():
            worst = max(worst, abs(got[k] - sh * len(ss)))
check("5 per-domain count per axis near the quota", worst <= 1.0, f"largest gap {worst:.2f} slots over {len(by_domain)} domains x 6 axes (rule: at most 1.0)")
# voiceability per card: which (gender, age) cells cannot be voiced at all
unvoiceable = {(c.scenario_id, g.value, a.value) for c in cards for g in Gender for a in AgeBand if not tagger.roles_for(c, g, a)}
cant_gender = {(c.scenario_id, g.value) for c in cards for g in Gender if not tagger.roles_for(c, g)}
worst_s, worst_where, excused = 0.0, "", 0
for sid, ss in by_scen.items():
    d_slots = by_domain[ss[0].domain]
    for axis, (fn, share) in AXES.items():
        dom = Counter(fn(s) for s in d_slots)
        got = Counter(fn(s) for s in ss)
        for k in share:
            dev = abs(got[k] - len(ss) * dom[k] / len(d_slots))
            if dev > 1.0 and ((axis == "gender" and any(x[0] == sid for x in cant_gender)) or (axis == "age_band" and any(x[0] == sid for x in unvoiceable))):
                excused += 1
                continue
            if dev > worst_s:
                worst_s, worst_where = dev, f"{sid} {axis}={k}"
check("6 per-scenario deviation", worst_s <= 1.0, f"largest {worst_s:.2f} slots{' at ' + worst_where if worst_where else ''}; {excused} deviations excused where a gender or age cannot be voiced (rule: at most 1.0)")
bands = {b.name: b for b in p.duration_bands}
bad = [s.slot_id for s in plans_a if not (bands[s.duration_band].min_s <= s.target_s <= (bands[s.duration_band].target_max_s or bands[s.duration_band].max_s))]
check("7 target inside its band", not bad, f"{n - len(bad)} of {n} inside; band 40-60 stops at {bands['d40_60'].target_max_s}")
bad = [s.slot_id for s in plans_a if tuple(s.entity_count_range) != tuple(p.entities_per_band[s.duration_band])]
check("8 entity range equals the band's", not bad, f"{n - len(bad)} of {n} equal")
allowed = {m.value if hasattr(m, 'value') else m: set(b) for m, b in p.mode_allowed_bands.items()}
bad = [s.slot_id for s in plans_a if s.mode.value in allowed and s.duration_band not in allowed[s.mode.value]]
check("9 mode only in its allowed bands", not bad, f"{sum(1 for s in plans_a if s.mode.value in allowed)} restricted-mode slots, {len(bad)} outside their bands")
groups = defaultdict(list)
for s in plans_a:
    if s.variant_group_id:
        groups[s.variant_group_id].append(s)
pair_bad = [g for g, ss in groups.items() if not (len(ss) == 2 and {x.pair_half for x in ss} == {"a", "b"} and len({x.scenario_id for x in ss}) == 1 and len({(x.mode, x.duration_band, x.target_s, x.profile, x.digit_style) for x in ss}) == 1)]
check("10 minimal pairs", not pair_bad, f"{len(groups)} pairs, {sum(len(v) for v in groups.values())} halves, {len(pair_bad)} malformed or different in mode, band, target, profile or digit style")
bad = [s.slot_id for s in plans_a if s.position is not None and s.hard_case_type.value == "none"]
check("11 position only on hard-case slots", not bad, f"{sum(1 for s in plans_a if s.position is not None)} slots carry a position, {len(bad)} of them plain")
# age-voice check (q03): is there a person in the scenario who can voice each slot's gender and age band?
no_voice = [s.slot_id for s in plans_a if not tagger.roles_for(by_id[s.scenario_id], s.profile.gender, s.profile.age_band)]
check("12 age-voice: every slot has a fitting speaker role", not no_voice, f"{len(no_voice)} of {n} slots have no role that fits their gender and age band {no_voice[:3]}")
check("13 domain totals per axis unchanged by swaps", worst <= 1.0, "covered by check 5 (the planner swaps ages or genders inside a scenario, so domain totals stay at the quota)")
print(f"\nunvoiceable gender+age cells in the bank: {len(unvoiceable)} across {len({u[0] for u in unvoiceable})} scenarios; scenarios with a gender no role can voice: {sorted({c[0] for c in cant_gender})}")
print(f"age bands: {dict(Counter(s.profile.age_band.value for s in plans_a))}; gender: {dict(Counter(s.profile.gender.value for s in plans_a))}")
fails = [r for r in results if not r[1]]
print(f"\n{len(results) - len(fails)} of {len(results)} checks pass")
sys.exit(1 if fails else 0)
