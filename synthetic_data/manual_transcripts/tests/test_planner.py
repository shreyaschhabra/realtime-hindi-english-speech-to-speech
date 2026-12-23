import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest
import yaml

from recpipe.cli import main
from recpipe.config import load_config
from recpipe.lexicon import load_lexicons
from recpipe.planner import MOMENT_PREFERENCE, PAIR_KINDS, Planner, PlannerError
from recpipe.rounding import largest_remainder
from recpipe.runs import RunError, write_plan
from recpipe.sizing import compute_sizing
from recpipe.taxonomy import domain_counts, load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "tests" / "fixtures" / "pipeline_5clip.yaml"


@pytest.fixture(scope="module")
def world():
    loaded = load_config(CONFIG)
    tax = load_taxonomy(ROOT / "config" / "taxonomy.yaml").taxonomy
    lex = load_lexicons(ROOT / "data" / "lexicons", tax).lexicons
    return loaded.pipeline, tax, lex, compute_sizing(loaded.pipeline)


@pytest.fixture(scope="module")
def plan(world):
    cfg, tax, lex, sz = world
    return Planner(cfg, tax, lex.verb_pairs).plan(sz.scenarios_main, sz.scenarios_reserve)


def config_with(tmp_path, mutate):
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    mutate(raw)
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return load_config(path).pipeline


def pool(plan, name):
    return [c for c in plan.clips if c.pool == name]


def test_sizes_match_the_plan(plan, world):
    _, _, _, sz = world
    assert len(plan.scenarios) == sz.scenarios_total == 947 and len(plan.clips) == 4735
    main = pool(plan, "main")
    assert len(main) == sz.clips_main == 4115 and Counter(c.band for c in main) == sz.band_clips
    assert abs(sum(c.target_s for c in main) / 3600 - 40.0) < 0.02


def test_the_plan_is_deterministic(plan, world):
    cfg, tax, lex, sz = world
    again = Planner(cfg, tax, lex.verb_pairs).plan(sz.scenarios_main, sz.scenarios_reserve)
    assert again.fingerprint == plan.fingerprint and again.clips == plan.clips and again.scenarios == plan.scenarios


def test_a_different_seed_gives_a_different_but_equally_exact_plan(world, tmp_path):
    cfg, tax, lex, sz = world
    other = config_with(tmp_path, lambda d: d["planner"].update(seed="another-seed"))
    plan2 = Planner(other, tax, lex.verb_pairs).plan(sz.scenarios_main, sz.scenarios_reserve)
    base = Planner(cfg, tax, lex.verb_pairs).plan(sz.scenarios_main, sz.scenarios_reserve)
    assert plan2.fingerprint != base.fingerprint
    assert Counter(c.phenomenon for c in plan2.clips) == Counter(c.phenomenon for c in base.clips)


def test_every_scenario_has_five_uniquely_named_clips(plan):
    assert all(len(s.clip_ids) == 5 for s in plan.scenarios)
    assert len({c.clip_id for c in plan.clips}) == len(plan.clips) and len({s.scenario_id for s in plan.scenarios}) == len(plan.scenarios)
    by = defaultdict(list)
    for c in plan.clips:
        by[c.scenario_id].append(c.clip_index)
    assert all(sorted(v) == [1, 2, 3, 4, 5] for v in by.values())


def test_domain_counts_are_exact_and_reserve_ids_continue_the_numbering(plan, world):
    _, tax, _, sz = world
    main_counts, reserve_counts = domain_counts(tax, sz.scenarios_main), domain_counts(tax, sz.scenarios_reserve)
    for d in tax.domains:
        mine = [s for s in plan.scenarios if s.domain == d.id]
        assert sum(s.pool == "main" for s in mine) == main_counts[d.id] and sum(s.pool == "reserve" for s in mine) == reserve_counts[d.id]
        ids = sorted(int(s.scenario_id.rsplit("-", 1)[1]) for s in mine)
        assert ids == list(range(1, len(mine) + 1))
        assert all(s.pool == ("main" if int(s.scenario_id.rsplit("-", 1)[1]) <= main_counts[d.id] else "reserve") for s in mine)


@pytest.mark.parametrize("axis,attr", [("gender", "gender"), ("age_band", "age_band"), ("speech_register", "speech_register"), ("tech_familiarity", "tech_familiarity"),
                                       ("listener", "listener"), ("code_mix", "code_mix"), ("phenomenon", "phenomenon")])
def test_every_axis_is_exact_in_each_pool_and_within_one_in_each_domain(plan, world, axis, attr):
    cfg, tax, _, _ = world
    shares = getattr(cfg.quotas, axis)
    for name in ("main", "reserve"):
        clips = pool(plan, name)
        want = largest_remainder(len(clips), shares)
        assert dict(Counter(getattr(c, attr) for c in clips)) == want
        for d in tax.domains:
            dc = [c for c in clips if c.domain == d.id]
            counts = Counter(getattr(c, attr) for c in dc)
            assert all(abs(counts[v] - len(dc) * shares[v]) < 1.2 for v in shares), (name, d.id, axis)


def test_every_scenario_stays_within_one_of_proportional(plan, world):
    cfg, _, _, _ = world
    by = defaultdict(list)
    for c in plan.clips:
        by[c.scenario_id].append(c)
    for axis, cap in (("gender", 3), ("age_band", 3), ("speech_register", 3), ("tech_familiarity", 3), ("code_mix", 3), ("band", 2), ("phenomenon", 1)):
        assert max(max(Counter(getattr(c, axis) for c in group).values()) for group in by.values()) <= cap, axis


def test_the_five_moments_of_a_scenario_are_distinct_and_moments_are_exactly_even(plan, world):
    _, tax, _, _ = world
    by = defaultdict(list)
    for c in plan.clips:
        by[c.scenario_id].append(c.moment)
    assert all(len(set(v)) == 5 for v in by.values())
    for name in ("main", "reserve"):
        counts = Counter(c.moment for c in pool(plan, name))
        assert set(counts) == {m.id for m in tax.moment_types} and max(counts.values()) - min(counts.values()) <= 1


def test_moments_fit_the_phenomenon_better_than_chance_without_breaking_evenness(plan):
    fit = sum(c.moment in MOMENT_PREFERENCE[c.phenomenon] for c in plan.clips)
    wanted = sum(bool(MOMENT_PREFERENCE[c.phenomenon]) for c in plan.clips)
    assert fit / wanted > 0.60  # measured 0.75; chance alone would give about 0.25


def test_scenario_axes_are_dealt_evenly_within_each_domain(plan, world):
    _, tax, _, _ = world
    for d in tax.domains:
        mine = [s for s in plan.scenarios if s.domain == d.id]
        for attr in ("situation_type", "occupation"):
            counts = Counter(getattr(s, attr) for s in mine)
            k = 12 if attr == "situation_type" else 9
            assert max(counts.values()) - min(counts.get(v, 0) for v in {getattr(s, attr) for s in plan.scenarios}) <= 2 or len(mine) < k


def test_targets_words_and_entities_are_inside_their_band(plan, world):
    cfg, _, _, _ = world
    bands = {b.name: b for b in cfg.duration_bands}
    for c in plan.clips:
        b = bands[c.band]
        assert b.lo <= c.target_s < b.hi
        assert c.word_target == max(1, round(c.target_s * cfg.words.per_second))
        assert c.word_min <= c.word_target <= c.word_max
        assert c.word_min >= c.word_target * (1 - cfg.words.tolerance) - 1 and c.word_max <= c.word_target * (1 + cfg.words.tolerance) + 1
        assert c.entity_range == b.entities and b.entities[0] <= c.entity_count <= b.entities[1]


def test_entity_counts_are_even_inside_each_band(plan, world):
    cfg, _, _, _ = world
    for name in ("main", "reserve"):
        for b in cfg.duration_bands:
            counts = Counter(c.entity_count for c in pool(plan, name) if c.band == b.name)
            assert max(counts.values()) - min(counts.values()) <= 1 and set(counts) == set(range(b.entities[0], b.entities[1] + 1))


def test_dictation_digit_strings_styles_and_positions_follow_the_rules(plan, world):
    cfg, _, _, _ = world
    for name in ("main", "reserve"):
        clips = pool(plan, name)
        assert abs(sum(c.digit_string for c in clips) - 0.6 * len(clips)) <= 1
        assert abs(sum(c.person_or_org for c in clips) - 0.5 * len(clips)) <= 1
    assert all(c.digit_string for c in plan.clips if c.phenomenon == "dictation")
    assert all(c.person_or_org for c in plan.clips if c.phenomenon == "role_swap")  # a role swap needs two people
    assert all((c.digit_style is not None) == c.digit_string for c in plan.clips)
    assert all((c.position is None) == (c.phenomenon == "none") for c in plan.clips)
    for name in ("main", "reserve"):
        digit = [c for c in pool(plan, name) if c.digit_string]
        assert dict(Counter(c.digit_style for c in digit)) == largest_remainder(len(digit), cfg.quotas.digit_style)
        hard = [c for c in pool(plan, name) if c.phenomenon != "none"]
        assert dict(Counter(c.position for c in hard)) == largest_remainder(len(hard), cfg.quotas.position)


def test_a_scenario_has_a_verb_pair_exactly_when_it_has_a_decisive_verb_clip(plan, world):
    _, _, lex, _ = world
    pairs = {p.id: p for p in lex.verb_pairs}
    decisive = {c.scenario_id for c in plan.clips if c.phenomenon == "decisive_final_verb"}
    for s in plan.scenarios:
        assert (s.verb_pair_id is not None) == (s.scenario_id in decisive)
        if s.verb_pair_id:
            p = pairs[s.verb_pair_id]
            assert s.domain in p.domains or "any" in p.domains


def test_verb_pairs_are_spread_not_piled_on_one_pair(plan):
    counts = Counter(s.verb_pair_id for s in plan.scenarios if s.verb_pair_id)
    assert len(counts) >= 25 and max(counts.values()) <= 60


def test_report_numbers_match_the_plan(plan):
    r = plan.report
    assert r["scenarios"] == 947 and r["clips"] == 4735 and r["pools"]["main"]["clips"] == 4115
    assert abs(r["pools"]["main"]["hours_from_targets"] - 40.0) < 0.02
    assert 12 < r["entities_per_minute"] < 14.5 and r["scenarios_with_repeated_moment"] == 0 and r["moments"]["max_gap_from_even"] < 2
    assert r["contrast_pairs"] == {"enabled": False, "pairs": 0}
    assert all(a["max_share_gap"] < 0.0005 for a in r["axes"].values())


def test_nothing_in_the_plan_is_text_or_a_value(plan):
    """The planner decides structure only: no transcripts, no entity values, no names."""
    forbidden = {"text", "transcript", "value", "name", "values"}
    assert not forbidden & set(plan.clips[0].model_dump()) and not forbidden & set(plan.scenarios[0].model_dump())


# ---------------------------------------------------------------- contrast pairs (switched on)
@pytest.fixture(scope="module")
def paired(world, tmp_path_factory):
    cfg, tax, lex, sz = world
    on = config_with(tmp_path_factory.mktemp("pairs"), lambda d: d["contrast_pairs"].update(enabled=True))
    return on, Planner(on, tax, lex.verb_pairs).plan(sz.scenarios_main, sz.scenarios_reserve)


def test_contrast_pairs_when_on_cover_thirty_percent_of_scenarios(paired):
    _, p = paired
    assert sum(s.has_contrast_pair and s.pool == "main" for s in p.scenarios) == 247
    assert p.report["contrast_pairs"]["enabled"] is True
    by = defaultdict(list)
    for c in p.clips:
        if c.pair_id:
            by[c.pair_id].append(c)
    assert all(len(v) == 2 and {x.pair_role for x in v} == {"a", "b"} for v in by.values())


def test_a_contrast_pair_has_the_planned_phenomena_and_identical_everything_else(paired):
    _, p = paired
    by = defaultdict(dict)
    for c in p.clips:
        if c.pair_id:
            by[c.pair_id][c.pair_role] = c
    kinds = {c["a"].pair_kind for c in by.values()}
    assert kinds == set(PAIR_KINDS)
    for pair in by.values():
        a, b = pair["a"], pair["b"]
        assert (a.phenomenon, b.phenomenon) == PAIR_KINDS[a.pair_kind] and a.scenario_id == b.scenario_id
        for attr in ("band", "target_s", "word_target", "entity_count", "gender", "age_band", "speech_register", "tech_familiarity", "listener",
                     "code_mix", "digit_string", "digit_style", "person_or_org", "moment"):
            assert getattr(a, attr) == getattr(b, attr), attr


def test_with_pairs_the_phenomenon_deck_stays_exact(paired, world):
    cfg, _, _, _ = world
    _, p = paired
    for name in ("main", "reserve"):
        clips = [c for c in p.clips if c.pool == name]
        assert dict(Counter(c.phenomenon for c in clips)) == largest_remainder(len(clips), cfg.quotas.phenomenon)


def test_too_many_pairs_for_the_phenomenon_deck_is_an_error(world, tmp_path):
    _, tax, lex, sz = world
    heavy = config_with(tmp_path, lambda d: d["contrast_pairs"].update(enabled=True, scenario_share=1.0))
    with pytest.raises(PlannerError, match="contrast pairs need"):
        Planner(heavy, tax, lex.verb_pairs).plan(sz.scenarios_main, sz.scenarios_reserve)


def test_a_digit_string_share_below_the_dictation_share_is_an_error(world, tmp_path):
    _, tax, lex, sz = world
    low = config_with(tmp_path, lambda d: d["coverage"].update(digit_string_clip_share=0.05))
    with pytest.raises(PlannerError, match="digit_string share"):
        Planner(low, tax, lex.verb_pairs).plan(sz.scenarios_main, sz.scenarios_reserve)


# ---------------------------------------------------------------- run folders and the command
def test_a_run_is_written_whole_and_never_overwritten(plan, tmp_path):
    target = write_plan(tmp_path, "r1", plan, {"x": 1})
    assert sorted(p.name for p in target.iterdir()) == ["plan.jsonl", "plan_report.json", "scenarios.jsonl", "snapshot.json"]
    extra = write_plan(tmp_path, "r2", plan, {"x": 1}, {"seed_briefs.jsonl": "{}\n"})
    assert (extra / "seed_briefs.jsonl").read_text(encoding="utf-8") == "{}\n"
    assert len((target / "plan.jsonl").read_text(encoding="utf-8").splitlines()) == 4735
    assert json.loads((target / "snapshot.json").read_text(encoding="utf-8"))["plan_fingerprint"] == plan.fingerprint
    with pytest.raises(RunError, match="already exists"):
        write_plan(tmp_path, "r1", plan, {})
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".partial")]
    for bad in ("", "../x", ".hidden", "a/b"):
        with pytest.raises(RunError):
            write_plan(tmp_path, bad, plan, {})


def test_plan_command_writes_a_run_and_reports(capsys, tmp_path):
    args = ["--config", str(CONFIG), "--taxonomy", str(ROOT / "config" / "taxonomy.yaml"), "--lexicons", str(ROOT / "data" / "lexicons"), "plan",
            "--run-id", "t1", "--runs-root", str(tmp_path)]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "planned 947 scenarios, 4735 clips" in out and "main: 823 scenarios, 4115 clips, 40.00 h" in out and "unreviewed" in out
    assert not (tmp_path / "t1" / "seed_briefs.jsonl").exists() and (tmp_path / "t1" / "plan.jsonl").is_file()
    snap = json.loads((tmp_path / "t1" / "snapshot.json").read_text(encoding="utf-8"))
    assert snap["config_version"] == "rec-v3-2026-10-30" and snap["lexicons_reviewed"] is False
    assert main(args) == 1 and "already exists" in capsys.readouterr().err


def test_a_sample_of_the_first_scenarios_is_representative(plan, world):
    """Matrix rounding breaks ties in row order; scenario order is shuffled before dealing, so a pilot built from the first scenario of each
    domain still contains every phenomenon, every band and both genders in reasonable amounts."""
    _, tax, _, _ = world
    firsts = {}
    for s in sorted(plan.scenarios, key=lambda s: s.scenario_id):
        firsts.setdefault(s.domain, s.scenario_id)
    ids = set(firsts.values())
    sample = [c for c in plan.clips if c.scenario_id in ids]
    phen = Counter(c.phenomenon for c in sample)
    assert len(ids) == 29 and set(phen) == {p.id for p in tax.phenomena} and min(phen.values()) >= 5
    assert {c.band for c in sample} == {"b20_30", "b30_40", "b40_50"} and {c.gender for c in sample} == {"female", "male"}
