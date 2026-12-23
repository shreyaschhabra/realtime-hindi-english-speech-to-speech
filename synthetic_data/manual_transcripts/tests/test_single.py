import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fakes import FakeSingleModel, Scripted, block, user_text  # noqa: E402,F401

from recpipe.checks import TranscriptChecker  # noqa: E402
from recpipe.config import load_config  # noqa: E402
from recpipe.lexicon import load_lexicons  # noqa: E402
from recpipe.live import make_plan, pick_scenarios  # noqa: E402
from recpipe.overlap import OverlapIndex  # noqa: E402
from recpipe.single import build_menus, build_request, parse_reply, run_scenario, run_stage, settings_from_config  # noqa: E402
from recpipe.taxonomy import load_taxonomy  # noqa: E402
import threading  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def world():
    loaded = load_config(ROOT / "config" / "pipeline.yaml")
    cfg = loaded.pipeline
    tax = load_taxonomy(ROOT / "config" / "taxonomy.yaml").taxonomy
    lex = load_lexicons(ROOT / "data" / "lexicons", tax).lexicons
    scenarios, slots = make_plan(cfg, tax, lex)
    return loaded, cfg, tax, lex, scenarios, slots


def test_the_single_call_config_is_the_thirty_hour_four_clip_design(world):
    loaded, cfg, *_ = world
    fp = json.loads((ROOT / "config" / "fingerprints.json").read_text(encoding="utf-8"))
    assert cfg.config_version == "rec-v4-2026-10-30" and fp[cfg.config_version] == loaded.fingerprint
    assert cfg.budget.hours_target == 30.0 and cfg.budget.clips_per_scenario == 4
    s = settings_from_config(cfg)
    assert s.model == "meta/muse-spark-1.3-contributor" and s.temperature == 0.8 and s.max_retries == 2 and cfg.generation.reasoning_max_tokens == 8000


def test_the_plan_has_four_clips_per_scenario_and_thirty_hours(world):
    _, cfg, _, _, scenarios, slots = world
    main = [s for s in scenarios if s.pool == "main"]
    assert len(main) == 772 and all(len(slots[s.scenario_id]) == 4 for s in scenarios)
    assert abs(sum(sl.target_s for s in main for sl in slots[s.scenario_id]) / 3600 - 30.0) < 0.1


def test_menus_are_reproducible_and_offer_what_the_clips_need(world):
    _, cfg, tax, lex, scenarios, slots = world
    sample = pick_scenarios([s for s in scenarios if s.pool == "main"], 29, None)
    a, b = build_menus(sample, slots, cfg, tax, lex), build_menus(sample, slots, cfg, tax, lex)
    assert {k: m.block() for k, m in a.items()} == {k: m.block() for k, m in b.items()}
    for sc in sample:
        m = a[sc.scenario_id]
        classes = {i.value.cls for i in m.items}
        assert {"person", "org", "place", "product", "amount", "number", "date", "time"} <= classes
        assert len({i.ref for i in m.items}) == len(m.items) and len({i.surface for i in m.items}) == len(m.items)
        for sl in slots[sc.scenario_id]:
            if sl.digit_string:
                assert any(i.value.cls in ("phone", "account_id") and i.value.attrs["style"] == sl.digit_style for i in m.items)
            if sl.phenomenon == "self_correction":
                assert m.wrong_value is not None and m.wrong_clip == sl.clip_id and m.wrong_value.surface not in {i.surface for i in m.items}
        assert any(i.tag == "approximate" for i in m.items)


def test_the_system_message_is_identical_for_every_call_and_the_user_part_has_the_scenario(world):
    _, cfg, tax, lex, scenarios, slots = world
    settings = settings_from_config(cfg)
    sample = pick_scenarios([s for s in scenarios if s.pool == "main"], 10, None)
    menus = build_menus(sample, slots, cfg, tax, lex)
    reqs = [build_request(sc, slots[sc.scenario_id][:1], menus[sc.scenario_id], cfg, tax, lex, settings, "sess") for sc in sample]
    assert len({r.messages[0]["content"] for r in reqs}) == 1 and len(reqs[0].messages[0]["content"]) > 6000  # long enough to be worth caching
    for sc, r in zip(sample, reqs):
        user = r.messages[1]["content"]
        assert "{{" not in user and sc.scenario_id in user and user.count("\nCLIP ") == 1 and menus[sc.scenario_id].items[0].ref in user
        for sl in slots[sc.scenario_id][:1]:
            assert f"EXACTLY {sl.entity_count} from the menu" in user and f"{sl.word_min} to {sl.word_max} words" in user
        assert r.params["session_id"] == "sess" and r.params["reasoning"] == {"max_tokens": 8000} and r.params["max_tokens"] == 16000
    assert "{{" not in reqs[0].messages[0]["content"] and "account=अकाउंट" in reqs[0].messages[0]["content"]


def test_calls_of_one_scenario_share_a_cacheable_prefix_and_later_clips_see_earlier_ones(world):
    scenarios = world[4]
    sc = next(s for s in scenarios if s.pool == "main")
    model = FakeSingleModel()
    res, menu = _run(world, sc, model)
    users = [r.messages[1]["content"] for r in model.requests]
    shared = users[0].split("\nCLIPS\n")[0]
    assert all(u.startswith(shared.split("\nEARLIER")[0]) for u in users) and menu.block() in users[0]
    assert "EARLIER CLIPS" not in users[0] and users[3].count("- " + sc.scenario_id) == 3 and "wanted: wants the matter settled" in users[3]


def _run(world, scenario, model, retries=2):
    _, cfg, tax, lex, scenarios, slots = world
    settings = settings_from_config(cfg)
    settings = type(settings)(settings.model, settings.temperature, settings.max_output_tokens, retries)
    menus = build_menus([scenario], slots, cfg, tax, lex)
    return run_scenario(model, settings, scenario, slots[scenario.scenario_id], menus[scenario.scenario_id], cfg, tax, lex, TranscriptChecker(cfg, tax, lex), OverlapIndex(),
                        threading.Lock(), "sess"), menus[scenario.scenario_id]


def test_every_domain_gets_four_accepted_clips_in_one_call(world):
    _, cfg, tax, lex, scenarios, slots = world
    for sc in pick_scenarios([s for s in scenarios if s.pool == "main"], 29, None):
        model = FakeSingleModel()
        res, _ = _run(world, sc, model)
        assert all(r.ok and len(r.attempts) == 1 for r in res.values()), (sc.scenario_id, {k: v.attempts[-1].messages for k, v in res.items() if not v.ok})
        assert model.calls == 4  # one call per clip


def test_only_the_failed_clip_is_asked_for_again_with_its_reasons_and_previous_reply(world):
    scenarios, slots = world[4], world[5]
    sc = next(s for s in scenarios if s.pool == "main" and s.verb_pair_id is None)
    victim = slots[sc.scenario_id][1].clip_id
    model = FakeSingleModel(break_clips=(victim,))
    res, _ = _run(world, sc, model)
    assert all(r.ok for r in res.values()) and [a.ok for a in res[victim].attempts] == [False, True]
    assert model.calls == 5  # four clips plus one retry of the failed clip
    retry = model.requests[2].messages[1]["content"]
    assert f"REJECTED {victim}" in retry and "format_chars" in retry and "Your previous reply for it" in retry
    assert retry.count("\nCLIP ") + retry.startswith("CLIP ") == 1 and model.requests[0].messages[0] == model.requests[2].messages[0]


def test_a_clip_that_never_passes_is_rejected_after_the_retries(world):
    scenarios = world[4]
    sc = next(s for s in scenarios if s.pool == "main")
    client = Scripted(["not json"])
    res, _ = _run(world, sc, client)
    assert not any(r.ok for r in res.values()) and all(len(r.attempts) == 3 for r in res.values()) and len(client.requests) == 12  # 4 clips x 3 calls


def test_menu_mistakes_are_named(world):
    scenarios, slots = world[4], world[5]
    sc = next(s for s in scenarios if s.pool == "main")
    sl = slots[sc.scenario_id][0]
    reply = {"clips": [{"clip_id": sl.clip_id, "entities": ["E99", "E99"], "text": "ठीक है।", "phenomenon": {"type": sl.phenomenon, "span": ""}}]}
    res, _ = _run(world, sc, Scripted([json.dumps(reply)]), retries=0)
    msgs = " ".join(res[sl.clip_id].attempts[0].messages)
    assert "menu_ref" in msgs


def test_a_stage_run_writes_files_resumes_and_reports(world, tmp_path):
    _, cfg, tax, lex, scenarios, slots = world
    settings = settings_from_config(cfg)
    chosen = pick_scenarios([s for s in scenarios if s.pool == "main"], 6, None)
    model = FakeSingleModel()
    rep = run_stage(model, settings, chosen, slots, cfg, tax, lex, tmp_path, workers=3)
    assert rep["clips_accepted"] == 24 and rep["clips_rejected"] == 0 and rep["model_calls"] == 24 and rep["first_try_pass_rate"] == 1.0
    rows = [json.loads(line) for line in (tmp_path / "transcripts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 24 and all(r["entities"] and r["slot"]["entity_count"] == len(r["entities"]) for r in rows)
    again = FakeSingleModel()
    rep2 = run_stage(again, settings, chosen, slots, cfg, tax, lex, tmp_path, workers=3)
    assert again.calls == 0 and rep2["clips_accepted"] == 24 and len((tmp_path / "transcripts.jsonl").read_text(encoding="utf-8").splitlines()) == 24


def test_parse_reply_needs_a_clips_list():
    assert parse_reply('{"clips": [{"clip_id": "a"}]}') == {"a": {"clip_id": "a"}}
    with pytest.raises(Exception):
        parse_reply('{"x": 1}')


def test_clean_only_fixes_spacing():
    from recpipe.single import clean

    assert clean("मैं आया हूँ । क्या आप हैं ?  ठीक है !") == "मैं आया हूँ। क्या आप हैं? ठीक है!"


def test_phrase_ledger_limits_openings_and_five_word_phrases():
    from recpipe.single import PhraseLedger

    led = PhraseLedger(opening_max=2, phrase_max=2)
    text = "देखिए मैं आज सुबह दुकान गया था और बहुत देर रुका।"
    assert led.problems(text, []) == []
    led.add(text, [])
    led.add(text, [])
    msgs = led.problems(text, [])
    assert any(m.startswith("repeat_opening") for m in msgs) and any(m.startswith("repeat_phrase") for m in msgs)
    assert led.problems("एक बिलकुल अलग बात है जो पहले नहीं कही गई थी।", []) == []
    # an entity surface is masked, so a name shared by clips of one scenario does not count as a repeated phrase
    led2 = PhraseLedger(opening_max=9, phrase_max=1)
    led2.add("मैंने रमेश कुमार शर्मा से कल बात की थी।", ["रमेश कुमार शर्मा"])
    assert led2.problems("आज रमेश कुमार शर्मा से कुछ और पूछा है।", ["रमेश कुमार शर्मा"]) == []


def test_every_clip_block_has_an_opening_style_and_the_styles_vary(world):
    _, cfg, tax, lex, scenarios, slots = world
    settings = settings_from_config(cfg)
    sample = pick_scenarios([s for s in scenarios if s.pool == "main"], 29, None)
    menus = build_menus(sample, slots, cfg, tax, lex)
    lines = []
    for sc in sample:
        for sl in slots[sc.scenario_id]:
            user = build_request(sc, [sl], menus[sc.scenario_id], cfg, tax, lex, settings, "s").messages[1]["content"]
            lines += [ln for ln in user.splitlines() if ln.startswith("- Opening:")]
    assert len(lines) == 116 and len(set(lines)) >= 6 and sum("no greeting" in x for x in lines) > 10 and sum("short greeting" in x for x in lines) < 30
