"""Planner: hours-driven sizing, exact stratified dealing, minimal pairs, targets, gender feasibility, swap."""

import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from sdg.cards import ScenarioBank
from sdg.config import MINIMAL_PAIR_KEY, ConfigManager
from sdg.models import PAIR_HALF_TYPES, AgeBand, Gender, HardCaseType, Mode, ReviewStatus, SlotPlan
from sdg.people import PeopleTagger
from sdg.planner import AXES, Planner, PlannerError, largest_remainder, round_matrix

REPO = Path(__file__).resolve().parents[1]
AXIS_FIELDS = {"gender": lambda s: s.profile.gender.value, "speech_register": lambda s: s.profile.speech_register.value,
               "age_band": lambda s: s.profile.age_band.value, "mode": lambda s: s.mode.value,
               "duration_band": lambda s: s.duration_band, "digit_style": lambda s: s.digit_style.value}


@pytest.fixture(scope="module")
def config():
    return ConfigManager(REPO / "config").load()


@pytest.fixture(scope="module")
def tagger():
    return PeopleTagger.from_directory(REPO / "data" / "resources")


@pytest.fixture(scope="module")
def cards():
    return ScenarioBank(REPO / "data" / "scenarios" / "v3", "scen-v3").load()


@pytest.fixture(scope="module")
def counts():
    return ScenarioBank(REPO / "data" / "scenarios" / "v3", "scen-v3").manifest().domain_counts


@pytest.fixture(scope="module")
def planner(config, tagger):
    return Planner(config, tagger)


@pytest.fixture(scope="module")
def plans(planner, cards, counts):
    return planner.plan(cards, bank_counts=counts)


def by(items, key):
    out = defaultdict(list)
    for x in items:
        out[key(x)].append(x)
    return out


def shares(config, axis):
    q = config.pipeline.quotas
    return {"gender": {k.value: v for k, v in q.gender.items()},
            "speech_register": {k.value: v for k, v in q.speech_register.items()},
            "age_band": {k.value: v for k, v in q.age_band.items()}, "mode": {k.value: v for k, v in q.mode.items()},
            "duration_band": {b.name: b.share for b in config.pipeline.duration_bands},
            "digit_style": {k.value: v for k, v in q.digit_style.items()}}[axis]


# ---- apportionment helpers -------------------------------------------------- #


def test_largest_remainder():
    assert largest_remainder(10, {"a": 0.5, "b": 0.3, "c": 0.2}) == {"a": 5, "b": 3, "c": 2}
    assert largest_remainder(1, {"a": 0.5, "b": 0.5}) == {"a": 1, "b": 0}  # tie -> earlier key
    assert sum(largest_remainder(623, {"x": 1 / 3, "y": 1 / 3, "z": 1 / 3}).values()) == 623
    with pytest.raises(PlannerError):
        largest_remainder(-1, {"a": 1.0})


@pytest.mark.parametrize("seed", range(20))
def test_round_matrix_keeps_margins_and_floor_ceiling(seed):
    rng = random.Random(seed)
    rows = [rng.randint(5, 25) for _ in range(rng.randint(3, 40))]
    weights = {f"v{i}": rng.random() + 0.05 for i in range(rng.randint(2, 7))}
    cols = largest_remainder(sum(rows), weights)
    out = round_matrix(rows, cols, random.Random(seed))
    total = sum(rows)
    for r, row in zip(rows, out):
        assert sum(row.values()) == r
        for v, c in row.items():
            assert abs(c - r * cols[v] / total) < 1
    for v in cols:
        assert sum(row[v] for row in out) == cols[v]


def test_round_matrix_forbidden_cells():
    rows, cols = [10, 10, 10], {"f": 15, "m": 15}
    out = round_matrix(rows, cols, random.Random(1), forbidden=frozenset({(0, "f")}))
    assert out[0] == {"f": 0, "m": 10}
    assert sum(r["f"] for r in out) == 15 and all(sum(r.values()) == 10 for r in out)
    with pytest.raises(PlannerError, match="forbidden"):
        round_matrix([5], {"f": 5}, random.Random(1), forbidden=frozenset({(0, "f")}))
    with pytest.raises(PlannerError):  # 15 female slots cannot fit in the one row that allows them
        round_matrix([10, 10], {"f": 15, "m": 5}, random.Random(1), forbidden=frozenset({(0, "f")}))
    with pytest.raises(PlannerError, match="row sums"):
        round_matrix([1], {"a": 2}, random.Random(1))


# ---- sizing --------------------------------------------------------------- #


def test_sizing_is_hours_driven(planner, plans, config):
    s = planner.sizing()
    assert s.mean_target_s == pytest.approx(29.125)  # 0.05*7.5 + 0.25*15 + 0.45*30 + 0.25*46
    assert s.scripts_total == 17305 and len(plans) == 17305  # 140 h at 29.125 s
    assert sum(s.domains.values()) == 17305  # domain shares follow scenario counts, so domains differ in size
    per_domain = Counter(p.domain for p in plans)
    assert dict(per_domain) == s.domains
    for domain, slots in by(plans, lambda p: p.domain).items():
        per_scenario = Counter(p.scenario_id for p in slots).values()
        assert max(per_scenario) - min(per_scenario) <= 1
        assert max(per_scenario) <= config.pipeline.budget.max_scripts_per_scenario
    telecom = Counter(p.scenario_id for p in plans if p.domain == "telecom")
    assert len(telecom) == 35 and set(telecom.values()) <= {17, 18}  # scen-v3, 995 cards at 140 h, mean 29.5 s


def test_cap_per_scenario_is_enforced(config, tagger, cards, counts):
    tight = config.model_copy(update={"pipeline": config.pipeline.model_copy(update={
        "budget": config.pipeline.budget.model_copy(update={"max_scripts_per_scenario": 15})})})
    with pytest.raises(PlannerError, match="max_scripts_per_scenario"):
        Planner(tight, tagger).plan(cards, bank_counts=counts)  # telecom needs ~18 per scenario


def test_struck_cards_are_skipped_and_others_absorb(planner, cards, counts):
    telecom = [c for c in cards if c.domain == "telecom"]
    struck = [telecom[0].model_copy(update={"review_status": ReviewStatus.STRIKE}), *telecom[1:]]
    out = planner.plan(tuple(struck), bank_counts=counts)
    assert telecom[0].scenario_id not in {p.scenario_id for p in out}
    assert len(out) == planner.sizing().domains["telecom"]


# ---- determinism ------------------------------------------------------------ #


def test_plan_is_deterministic_and_domain_slices_match(planner, plans, cards, counts):
    assert planner.plan(cards, bank_counts=counts) == plans
    assert planner.plan(tuple(reversed(cards)), bank_counts=counts) == plans
    for domain in ("telecom", "social_family"):
        alone = planner.plan(tuple(c for c in cards if c.domain == domain), bank_counts=counts)
        assert alone == tuple(p for p in plans if p.domain == domain)


def test_a_partial_domain_is_refused_and_only_selects_rows(planner, plans, cards, counts):
    telecom = [c for c in cards if c.domain == "telecom"]
    with pytest.raises(PlannerError, match="34 of 35 scenarios given"):
        planner.plan(tuple(telecom[1:]), bank_counts=counts)
    with pytest.raises(PlannerError, match="not in the bank counts"):
        planner.plan(tuple(telecom), bank_counts={})
    one = telecom[3].scenario_id
    rows = planner.plan(tuple(telecom), bank_counts=counts, only={one})
    assert rows and rows == tuple(p for p in plans if p.scenario_id == one)  # same count and axes as the full plan
    with pytest.raises(PlannerError, match="not in cards"):
        planner.plan(tuple(telecom), bank_counts=counts, only={"education-001"})


def test_rows_are_valid_and_well_formed(plans, config):
    ids = [p.slot_id for p in plans]
    assert len(set(ids)) == len(ids)
    assert ids == sorted(ids)  # domain -> scenario -> slot order
    for p in plans:
        assert re.fullmatch(rf"{re.escape(p.scenario_id)}-\d\d", p.slot_id)
        assert p.seed == f"{config.pipeline.planner_version}:{p.slot_id}"
        assert p.entity_count_range == tuple(config.pipeline.entities_per_band[p.duration_band])
        assert SlotPlan.model_validate_json(p.model_dump_json()) == p
    for sid, slots in by(plans, lambda p: p.scenario_id).items():
        assert [int(p.slot_id[-2:]) for p in slots] == list(range(1, len(slots) + 1))


# ---- exact totals and balance -------------------------------------------- #


def test_domain_totals_are_exact_on_every_axis(plans, config):
    for domain, slots in by(plans, lambda p: p.domain).items():
        for axis in AXES:
            got = Counter(AXIS_FIELDS[axis](s) for s in slots)
            want = {k: v for k, v in largest_remainder(len(slots), shares(config, axis)).items() if v}
            assert dict(got) == want, (domain, axis)


def test_hard_cases_and_pairs_are_exact(plans, config):
    hard = dict(config.pipeline.quotas.hard_case)
    pair_share = hard.pop(MINIMAL_PAIR_KEY)
    for domain, slots in by(plans, lambda p: p.domain).items():
        halves = [s for s in slots if s.pair_half]
        assert len(halves) == 2 * math.floor(len(slots) * pair_share / 2 + 0.5)
        singles = [s for s in slots if not s.pair_half]
        got = Counter(s.hard_case_type.value for s in singles)
        assert dict(got) == {k: v for k, v in largest_remainder(len(singles), hard).items() if v}
        kinds = Counter(s.pair_differs_in for s in halves if s.pair_half == "a")
        assert dict(kinds) == largest_remainder(len(halves) // 2, dict(config.pipeline.quotas.pair_differs_in))


def test_every_scenario_is_within_one_of_proportional(plans, tagger, cards):
    one_gender = {c.scenario_id for c in cards if not all(tagger.roles_for(c, g) for g in Gender)}
    one_age = {c.scenario_id for c in cards if not all(tagger.roles_for(c, None, a) for a in AgeBand)}
    for domain, slots in by(plans, lambda p: p.domain).items():
        totals = {a: Counter(AXIS_FIELDS[a](s) for s in slots) for a in AXES}
        singles = [s for s in slots if not s.pair_half]
        hard_totals = Counter(s.hard_case_type for s in singles)
        skip_gender = any(s.scenario_id in one_gender for s in slots)  # refitted ideals, checked separately
        skip_age = any(s.scenario_id in one_age for s in slots)  # a scenario that cannot voice an age band
        for sid, sc in by(slots, lambda p: p.scenario_id).items():
            for axis in AXES:
                if (axis == "gender" and skip_gender) or (axis == "age_band" and skip_age):
                    continue
                c = Counter(AXIS_FIELDS[axis](s) for s in sc)
                for v, m in totals[axis].items():
                    assert abs(c[v] - len(sc) * m / len(slots)) < 1, (sid, axis, v)
            ss = [s for s in sc if not s.pair_half]
            c = Counter(s.hard_case_type for s in ss)
            for v, m in hard_totals.items():
                assert abs(c[v] - len(ss) * m / len(singles)) < 1, (sid, "hard_case", v)
            assert len(Counter(s.duration_band for s in sc)) >= 3  # never all one bucket
            assert len(Counter(s.mode for s in sc)) >= 4


# ---- gender feasibility ------------------------------------------------------ #


def test_no_slot_gets_a_gender_its_scenario_cannot_voice(plans, tagger, cards):
    card_by_id = {c.scenario_id: c for c in cards}
    for p in plans:
        assert tagger.roles_for(card_by_id[p.scenario_id], p.profile.gender), p.slot_id
    for sid in ("social_family-016", "social_family-045"):
        assert {p.profile.gender for p in plans if p.scenario_id == sid} == {Gender.MALE}


# ---- pairs, position, joint constraints, targets ------------------------------ #


def test_minimal_pair_halves(plans):
    index = {p.slot_id: i for i, p in enumerate(plans)}
    groups = by([p for p in plans if p.variant_group_id], lambda p: p.variant_group_id)
    assert groups
    for group, (a, b) in groups.items():
        assert (a.pair_half, b.pair_half) == ("a", "b") and index[b.slot_id] == index[a.slot_id] + 1
        assert group.startswith(a.scenario_id + "-vg")
        assert (a.hard_case_type, b.hard_case_type) == PAIR_HALF_TYPES[a.pair_differs_in]
        keep = {"slot_id", "seed", "pair_half", "hard_case_type", "position"}
        assert a.model_dump(exclude=keep) == b.model_dump(exclude=keep)
        assert b.position == (None if b.hard_case_type is HardCaseType.NONE else a.position)


def test_position_only_on_hard_case_slots(plans):
    for p in plans:
        assert (p.position is None) == (p.hard_case_type is HardCaseType.NONE), p.slot_id


def test_joint_constraint_voice_note_never_short(plans, config):
    allowed = config.pipeline.mode_allowed_bands[Mode.VOICE_NOTE]
    voice = [p for p in plans if p.mode is Mode.VOICE_NOTE]
    assert voice and all(p.duration_band in allowed for p in voice)


def test_targets_cover_each_band(plans, config):
    bands = {b.name: b for b in config.pipeline.duration_bands}
    assert max(p.target_s for p in plans) <= 55
    for domain, slots in by(plans, lambda p: p.domain).items():
        for name, band in bands.items():
            low, high = band.target_range
            ts = [p.target_s for p in slots if p.duration_band == name]
            assert all(low <= t <= high and t * 2 == int(t * 2) for t in ts)
            fifths = Counter(min(int((t - low) / (high - low) * 5), 4) for t in ts)
            assert all(fifths[i] for i in range(5)), (domain, name, fifths)


def test_report(planner, plans, cards):
    r = planner.report(plans, cards)
    assert r["slots"] == len(plans) and r["hours_from_targets"] == pytest.approx(140, abs=0.5)
    tel = r["domains"]["telecom"]
    assert tel["slots"] == 609 and max(tel["max_scenario_deviation"].values()) < 1
    assert set(tel["bands"]) == {"d05_10", "d10_20", "d20_40", "d40_60"}
    detail = r["domains"]["social_family"]["scenario_detail"]["social_family-016"]
    assert detail["roles_by_gender"]["female"] == []
    assert r["warning_count"] == sum(len(sc["warnings"]) for d in r["domains"].values()
                                     for sc in d["scenario_detail"].values())


# ---- swap -------------------------------------------------------------------- #


def axis_totals(plans):
    return {a: Counter((p.domain, AXIS_FIELDS[a](p)) for p in plans) for a in AXES} | {
        "hard": Counter((p.domain, p.hard_case_type) for p in plans)}


# ---- storage and CLI ---------------------------------------------------------- #


def test_run_store_appends_canonical_lines(tmp_path, plans):
    from sdg.storage import RunStore

    store = RunStore(tmp_path, "r1")
    path = store.append_slot_plans(plans[:3])
    store.append_slot_plans(plans[3:5])
    raw = path.read_bytes()
    assert b"\r\n" not in raw and raw.count(b"\n") == 5
    assert store.read_slot_plans() == plans[:5]
    with pytest.raises(ValueError, match="plain directory name"):
        RunStore(tmp_path, "../escape")


def test_cli_plan_writes_run_and_refuses_reuse(tmp_path, capsys, config_dir, plans):
    import json

    from sdg.cli import main
    from sdg.config import ConfigManager as CM
    from sdg.storage import RunStore

    args = ["--config-dir", str(config_dir), "plan", "--run-id", "t1", "--runs-root", str(tmp_path),
            "--bank", str(REPO / "data" / "scenarios" / "v3"), "--resources", str(REPO / "data" / "resources"),
            "--domain", "telecom"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "planned 609 slots in 1 domains" in out and "telecom: 609 slots, 35 scenarios" in out
    run = tmp_path / "t1"
    assert RunStore(tmp_path, "t1").read_slot_plans() == tuple(p for p in plans if p.domain == "telecom")
    report = json.loads((run / "plan_report.json").read_text(encoding="utf-8"))
    assert report["slots"] == 609 and list(report["domains"]) == ["telecom"]
    assert CM.load_snapshot(run / "config_snapshot.json").fingerprint == report["config_fingerprint"]
    assert main(args) == 1
    assert "already exists" in capsys.readouterr().err
    other = [a if a != "t1" else "t2" for a in args]
    assert main([*other[:-1], "nowhere"]) == 1
    assert "unknown domains" in capsys.readouterr().err and not (tmp_path / "t2").exists()


def test_cli_plan_is_atomic_and_a_crash_leaves_the_run_id_free(tmp_path, capsys, config_dir, monkeypatch):
    from sdg.cli import main
    from sdg.storage import RunStore

    args = ["--config-dir", str(config_dir), "plan", "--run-id", "crash", "--runs-root", str(tmp_path),
            "--bank", str(REPO / "data" / "scenarios" / "v3"), "--resources", str(REPO / "data" / "resources"),
            "--domain", "telecom"]

    def boom(self, plans):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(RunStore, "append_slot_plans", boom)
        assert main(args) == 1  # the config snapshot was already written in staging when this failed
    assert "disk full" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []  # no run folder, no staging left behind
    assert main(args) == 0  # same run id works
    assert sorted(p.name for p in (tmp_path / "crash").iterdir()) == [
        "config_snapshot.json", "plan_report.json", "slots.jsonl"]
    (tmp_path / "other").mkdir()
    assert main([a if a != "crash" else "other" for a in args]) == 1  # any existing folder is refused


def test_every_slot_has_a_speaker_role_that_fits_its_gender_and_age(plans, cards, tagger):
    """The plan never asks for a speaker nobody in the scenario can voice (measured 0 of 18,327 slots on scen-v2 at 140 h, 31 Oct).

    Before the pair repair was extended, 2 slots of social_family-021 (a minimal pair dealt to a woman aged 18-30, a cell no role of that card
    can voice, with no other pair to swap with) broke this."""
    by_id = {c.scenario_id: c for c in cards}
    unfit = [s.slot_id for s in plans if not tagger.roles_for(by_id[s.scenario_id], s.profile.gender, s.profile.age_band)]
    assert unfit == []
    # the repair swaps age bands only, so every age total stays exact per domain
    per_domain = defaultdict(Counter)
    for s in plans:
        per_domain[s.domain][s.profile.age_band.value] += 1
    for domain, c in per_domain.items():
        n = sum(c.values())
        assert all(abs(c[k.value] - v * n) <= 1.0 for k, v in plan_age_shares().items()), domain


def plan_age_shares():
    return {k: v for k, v in ConfigManager(REPO / "config").load().pipeline.quotas.age_band.items()}
