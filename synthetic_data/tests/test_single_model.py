"""Tests for the single-model (B+) harness in scripts/single_model: gates, repairs, prompt template, views. No network.

Run from the repository root:   python -m pytest tests/test_single_model.py -q
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "single_model"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bplus_checks as B  # noqa: E402
import bplus_run as R  # noqa: E402
import gemini_tags as G  # noqa: E402
from sdg.models import AnnotatedTranscript, SlotType  # noqa: E402

CLONE = Path(__file__).resolve().parents[1]


def tr(*sentences, gender="female"):
    return AnnotatedTranscript.model_validate({"sentences": [{"segments": list(s)} for s in sentences],
                                               "speaker_gender_used": gender, "mode_used": "straight"})


T = lambda t: {"kind": "text", "t": t}  # noqa: E731
E = lambda sid, t, v="correct": {"kind": "entity", "slot_id": sid, "t": t, "variant": v}  # noqa: E731
D = lambda tag: {"kind": "delivery", "tag": tag}  # noqa: E731
DIS = lambda ty, t: {"kind": "disfluency", "type": ty, "t": t}  # noqa: E731


# ------------------------------------------------------------------ spelling
def test_canon_surface_strips_nukta_but_keeps_zero():
    assert R.canon_surface("फ़ाइव फ़ोर") == "फाइव फोर"
    assert "ज़ीरो" in R.canon_surface("ज़ीरो")
    assert R.canon_surface("दो सौ उनचालीस रुपये") == "दो सौ उनतालीस रुपये"
    assert R.canon_surface("अट्ठारह सौ") == "अठारह सौ"
    assert R.canon_surface("बाइस क्विंटल") == "बाईस क्विंटल"
    assert R.canon_surface("उनतीस") == "उनतीस"  # a canonical word is left alone
    assert R.canon_surface("सौ पचीस") == "सौ पच्चीस"
    for keep in ("साढ़े तीन लीटर", "दो करोड़", "हज़ार", "ज़ीरो"):  # nukta kept where the reader's own words have it
        assert R.canon_surface(keep) == keep


# ------------------------------------------------------------------ level 1
def test_level1_rejects_digits_latin_and_non_hindi_symbols():
    ok = tr([T("जी बात करनी थी।")])
    assert B.level1(ok, "जी बात करनी थी।")[0]
    assert B.level1(tr([T("जी, बात करनी थी।")]), "जी, बात करनी थी।")[0]  # a comma is Hindi punctuation (1 Nov 2026)
    assert not B.level1(tr([T("जी * बात करनी थी।")]), "जी * बात करनी थी।")[0]
    assert not B.level1(tr([T("जी 5 बजे।")]), "जी 5 बजे।")[0]
    assert not B.level1(tr([T("जी बात करनी थी")]), "जी बात करनी थी")[0]  # no sentence-final mark


# ------------------------------------------------------------------ delivery tags
def test_delivery_budget_scales_with_length():
    assert B.delivery_budget(30) == (1, 5)
    assert B.delivery_budget(100) == (3, 8)


def test_delivery_gate_needs_official_tags_in_budget():
    good = tr([D("<sigh>"), T("जी।")], [T("ठीक है"), D("<short pause>"), T("चलिए।")])
    assert B.delivery_issues(good, 30) == []
    assert B.delivery_issues(tr([T("जी।")]), 30)  # none at all
    assert any("forbidden" in i for i in B.delivery_issues(tr([D("[uhm]"), T("जी।")]), 30))
    assert any("not Gemini" in i for i in B.delivery_issues(tr([D("[sigh]"), T("जी।")]), 30))
    assert B.delivery_issues(tr([D("[sigh]"), T("जी।")]), 30, strict=False) == []  # arm A's own syntax is only flagged
    assert any("pause" in i and "segment" in i for i in B.delivery_issues(tr([{"kind": "pause", "duration_ms": 300}, T("जी।")]), 30))


def test_gemini_schema_shim_keeps_old_rows_valid():
    tr([D("[sigh]"), T("जी।")])
    tr([D("<sigh>"), T("जी।")])
    assert G.is_official("<long pause>") and not G.is_official("[long pause]") and not G.is_official("<medium pause>")


# ------------------------------------------------------------------ entities, disfluency
def test_entity_tagging_requires_segments_not_just_text():
    slots = [{"slot_id": "amount_inr_1", "type": "amount_inr", "surface": "दो सौ रुपये"}]
    assert B.entity_tagging(tr([T("दो सौ रुपये भेजिए।")]), slots)
    assert not B.entity_tagging(tr([E("amount_inr_1", "दो सौ रुपये"), T("भेजिए।")]), slots)


def test_disfluency_budget():
    band = {"min_count": 1, "max_count": 2, "allowed": ["filled_pause", "repetition"]}
    assert B.disfluency_issues(tr([DIS("filled_pause", "अ"), T("जी।")]), band) == []
    assert B.disfluency_issues(tr([T("जी।")]), band)
    assert B.disfluency_issues(tr([DIS("prolongation", "आ"), T("जी।")]), band)


# ------------------------------------------------------------------ hard case by slot type
TYPES = {"amount_inr_1": SlotType.AMOUNT_INR, "person_name_1": SlotType.PERSON_NAME}


def neg(pol, words):
    return {"kind": "negation", "polarity": pol, "segments": [T(words)]}


def test_hard_case_none_forbids_hard_tags():
    assert B.hard_case_issues(tr([T("जी।")]), TYPES, "none", None) == []
    assert B.hard_case_issues(tr([neg("negated", "मैंने नहीं दिया")]), TYPES, "none", None)


def test_hard_case_negation_polarity_and_negator():
    assert B.hard_case_issues(tr([neg("negated", "मैंने नहीं दिया"), T("।")]), TYPES, "negation", "negated") == []
    assert B.hard_case_issues(tr([neg("negated", "मैंने दिया"), T("।")]), TYPES, "negation", "negated")  # no negator
    assert B.hard_case_issues(tr([neg("affirmed", "मैंने नहीं दिया"), T("।")]), TYPES, "negation", "affirmed")  # negator in affirmed
    assert B.hard_case_issues(tr([neg("affirmed", "मैंने दिया"), T("।")]), TYPES, "negation", "negated")  # wrong polarity


def test_hard_case_condition_target_and_not_met():
    cond = lambda ante: {"kind": "condition", "relation": "if_then", "target_slot_id": "amount_inr_1",  # noqa: E731
                         "antecedent": ante, "consequent": [T("तो रुकूँगा")]}
    ok = tr([cond([T("अगर"), E("amount_inr_1", "दो सौ रुपये"), T("आएँ")]), T("।")])
    assert B.hard_case_issues(ok, TYPES, "condition", "met") == []
    assert B.hard_case_issues(ok, TYPES, "condition", "not_met")  # needs a negator
    bad_target = tr([{"kind": "condition", "relation": "if_then", "target_slot_id": "person_name_1",
                      "antecedent": [E("person_name_1", "राजेश कुमार")], "consequent": [T("तो")]}, T("।")])
    assert B.hard_case_issues(bad_target, TYPES, "condition", "met")


def test_hard_case_self_correction_with_a_value_reader():
    rep = lambda wrong, right: {"kind": "repair", "reparandum": [E("amount_inr_1", wrong, "wrong")], "edit": "सॉरी",  # noqa: E731
                                "repair": [E("amount_inr_1", right)]}
    reader = lambda t, s: {"दो सौ रुपये": "200", "तीन सौ रुपये": "300", "दो सौ रुपए": "200"}[s]  # noqa: E731
    ok = tr([rep("तीन सौ रुपये", "दो सौ रुपये"), T("।")])
    assert B.hard_case_issues(ok, TYPES, "self_correction_entity", None, reader) == []
    same = tr([rep("दो सौ रुपये", "दो सौ रुपये"), T("।")])
    assert B.hard_case_issues(same, TYPES, "self_correction_entity", None, reader)
    unreadable = tr([rep("कुछ भी", "दो सौ रुपये"), T("।")])
    assert any("not a readable" in i for i in B.hard_case_issues(unreadable, TYPES, "self_correction_entity", None, reader))
    assert B.hard_case_issues(tr([T("जी।")]), TYPES, "self_correction_entity", None)  # no repair at all


# ------------------------------------------------------------------ flags
def test_flags_ignore_digit_strings_and_ambiguous_words(monkeypatch):
    monkeypatch.setenv("SDG_GATE_ADDRESS", "0")  # v9: address_style is a gate by default; off, it is reported as a flag
    digits = tr([T("पिन"), E("reference_id_1", "फोर वन वन जीरो"), T("है।")])
    assert [f for f in B.flags(digits, "female") if f.startswith("unintended_repeat")] == []
    assert not [f for f in B.flags(tr([T("आप काउंटर दो पर जाइए।")]), "female") if f.startswith("address_style")]
    assert [f for f in B.flags(tr([T("आप जाओ।")]), "female") if f.startswith("address_style")]
    assert [f for f in B.flags(tr([T("मैं बोलता हूँ।")], gender="female"), "female") if f.startswith("gender_agreement")]


# ------------------------------------------------------------------ repairs
def test_normalize_wraps_flat_negation_and_fixes_short_slot_ids():
    obj = {"sentences": [{"segments": [{"kind": "negation", "polarity": "negated", "object_slot_id": "amount_inr_1", "t": "मैंने नहीं दिया"},
                                       {"kind": "entity", "slot_id": "count_1", "t": "तीन"}]}]}
    events = R.normalize(obj, {"amount_inr_1", "count_or_ordinal_1"})
    seg = obj["sentences"][0]["segments"]
    assert seg[0]["segments"] == [{"kind": "text", "t": "मैंने नहीं दिया"}] and seg[0]["object_slot_id"] is None
    assert seg[1]["slot_id"] == "count_or_ordinal_1"
    assert len(events) == 2


def test_normalize_leaves_ambiguous_ids_alone():
    obj = {"sentences": [{"segments": [{"kind": "entity", "slot_id": "amount_1", "t": "x"}]}]}
    assert R.normalize(obj, {"amount_inr_1", "amount_inr_2", "amount_foo_1"}) == []


def test_canon_entities_only_touches_coded_slots():
    obj = {"sentences": [{"segments": [{"kind": "entity", "slot_id": "reference_id_1", "t": "फ़ाइव"},
                                       {"kind": "entity", "slot_id": "place_1", "t": "फ़रीदाबाद"}]}]}
    R.canon_entities(obj, {"reference_id_1"})
    assert obj["sentences"][0]["segments"][0]["t"] == "फाइव"
    assert obj["sentences"][0]["segments"][1]["t"] == "फ़रीदाबाद"


# ------------------------------------------------------------------ template
@pytest.fixture()
def prompts(tmp_path):
    shutil.copytree(CLONE / "config" / "prompts", tmp_path / "prompts")
    return tmp_path / "prompts"


def test_full_menu_is_used_only_without_trim(monkeypatch):
    monkeypatch.setenv("SDG_NO_MENU", "0")  # v9 hides the menu by default
    fake = SimpleNamespace(a=SimpleNamespace(trim_menu=False), menu="FULL")
    assert R.Run.menu_for(fake, SimpleNamespace(entities=[])) == "FULL"


def test_hard_case_line_mentions_polarity_and_tag_shapes():
    plan = SimpleNamespace(hard_case_type=SimpleNamespace(value="negation"))
    assert "polarity negated" in R.hard_case_line(plan, "negated")
    assert "polarity affirmed" in R.hard_case_line(plan, "affirmed")
    assert R.hard_case_line(SimpleNamespace(hard_case_type=SimpleNamespace(value="none")), None).startswith("none")
    assert "variant wrong" in R.hard_case_line(SimpleNamespace(hard_case_type=SimpleNamespace(value="self_correction_entity")), None)
    assert "NOT met" in R.hard_case_line(SimpleNamespace(hard_case_type=SimpleNamespace(value="condition")), "not_met")


def test_drop_empty_text_segments():
    obj = {"sentences": [{"segments": [{"kind": "text", "t": "जी"}, {"kind": "text", "t": ""}, {"kind": "text", "t": "   "},
                                       {"kind": "negation", "polarity": "negated", "segments": [{"kind": "text", "t": ""}, {"kind": "text", "t": "नहीं"}]}]}]}
    events = R.drop_empty_text(obj)
    segs = obj["sentences"][0]["segments"]
    assert [s["t"] for s in segs if s["kind"] == "text"] == ["जी"]
    assert obj["sentences"][0]["segments"][-1]["segments"] == [{"kind": "text", "t": "नहीं"}]
    assert events


def test_build_views_carries_tags_spans_and_sentence_ends():
    t = tr([D("<sigh>"), T("जी"), E("amount_inr_1", "दो सौ रुपये"), T("भेजिए।")], [T("ठीक है"), D("<short pause>"), T("चलिए।")])
    rows = [{"slot_id": "amount_inr_1", "type": "amount_inr", "surface": "दो सौ रुपये", "value": "200"}]
    v = R.build_views(t, rows)
    assert v["verbatim_l1"] == "जी दो सौ रुपये भेजिए। ठीक है चलिए।"           # tags never reach the verbatim line
    assert v["tts_spoken"].startswith("<sigh>") and "<short pause>" in v["tts_spoken"]
    assert v["entity_spans"][0]["value"] == "200" and v["entity_spans"][0]["type"] == "amount_inr"
    assert v["sim_text"] == "जी <amount_inr> भेजिए। ठीक है चलिए।"
    assert len(v["sentence_ends"]) == 2
    assert [s["hi_text"] for s in R.sentence_stub(t)] == ["जी दो सौ रुपये भेजिए।", "ठीक है चलिए।"]


def test_build_views_reads_the_wrong_value_of_a_correction():
    rep = {"kind": "repair", "reparandum": [E("amount_inr_1", "तीन सौ रुपये", "wrong")], "edit": "सॉरी", "repair": [E("amount_inr_1", "दो सौ रुपये")]}
    rows = [{"slot_id": "amount_inr_1", "type": "amount_inr", "surface": "दो सौ रुपये", "value": "200"}]
    v = R.build_views(tr([rep, T("।")]), rows, lambda ty, s: {"तीन सौ रुपये": "300", "दो सौ रुपये": "200"}[s])
    assert sorted(e["value"] for e in v["entity_spans"]) == ["200", "300"]


def test_value_reader_reads_real_amounts_and_codes_with_the_real_catalog():
    from sdg.entities import EntityCatalog
    from sdg.models import DigitStyle

    catalog = EntityCatalog.from_directory(CLONE / "data" / "resources")
    rd = R.make_reader(catalog, DigitStyle.HINDI_NAMES)
    assert rd(SlotType.AMOUNT_INR, "पचास हज़ार रुपये") == "50000"      # the 1 h audit found every amount rejected
    assert rd(SlotType.AMOUNT_INR, "तीन सौ पचास रुपये") == "350"
    assert rd(SlotType.AMOUNT_INR, "चालीस रुपये") == "40"
    assert rd(SlotType.COUNT_OR_ORDINAL, "तीन") == "3"
    assert rd(SlotType.REFERENCE_ID, "तीन आठ दो शून्य सात पाँच") == "382075"
    with pytest.raises(Exception):
        rd(SlotType.AMOUNT_INR, "कुछ भी")


# ---- speech batch, local endpoint, variants ------------------------------------------------------------------------------
def test_batch_dry_run_writes_inline_requests_with_tags_and_keys(tmp_path):
    import json, subprocess, sys
    run = tmp_path / "run"
    run.mkdir()
    row = {"script_id": "a-001-01", "views": {"tts_input": [{"text": "<sigh> नमस्ते।", "pause_after_ms": 0}], "verbatim_l1": "नमस्ते।"},
           "domain": "a", "slot": {"hard_case_type": "none"}}
    (run / "handoff.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    tool = CLONE / "scripts" / "single_model" / "tts_batch.py"
    subprocess.run([sys.executable, str(tool), "submit", "--run-dir", str(run), "--out-dir", str(tmp_path / "o"), "--dry-run"], check=True)
    body = json.loads((tmp_path / "o" / "dry_run_1.json").read_text(encoding="utf-8"))
    req = body["batch"]["input_config"]["requests"]["requests"][0]
    assert req["metadata"]["key"] == "a-001-01" and req["request"]["contents"][0]["parts"][0]["text"] == "<sigh> नमस्ते।"
    assert req["request"]["generationConfig"]["responseModalities"] == ["AUDIO"]
    subprocess.run([sys.executable, str(CLONE / "scripts" / "single_model" / "export_variants.py"), "--run-dir", str(run), "--out-dir", str(tmp_path / "v")], check=True)
    assert "<sigh>" in (tmp_path / "v" / "transcripts_with_tags.jsonl").read_text(encoding="utf-8")
    assert "<sigh>" not in (tmp_path / "v" / "transcripts_without_tags.jsonl").read_text(encoding="utf-8")


def test_local_vllm_endpoint_needs_no_key_and_sends_a_plain_message(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("llm_provider_t", CLONE / "scripts" / "llm_provider.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("SDG_LLM_BASE_URL", "http://10.0.0.5:8000/v1/")
    assert mod.read_gateway() == ("http://10.0.0.5:8000/v1", "EMPTY")
    msgs = mod.messages_for("http://10.0.0.5:8000/v1", "rules\n@@CACHE@@\nclip")
    assert msgs == [{"role": "user", "content": "rules\n\nclip"}]


# ------------------------------------------------------------------ hard parts added 31 Oct 2026


def test_refusal_confirmation_needs_plain_words_and_no_hard_tags():
    assert B.act_for("seed-a") in ("refuse", "confirm") and B.act_for("seed-a") == B.act_for("seed-a")
    assert {B.act_for(f"s{i}") for i in range(20)} == {"refuse", "confirm"}
    refuse = tr([T("नहीं, मुझे यह प्लान नहीं चाहिए।")])
    confirm = tr([T("हाँ, ठीक है, कर दीजिए।")])
    assert B.hard_case_issues(refuse, TYPES, "refusal_confirmation", None, act="refuse") == []
    assert B.hard_case_issues(confirm, TYPES, "refusal_confirmation", None, act="confirm") == []
    assert B.hard_case_issues(confirm, TYPES, "refusal_confirmation", None, act="refuse")  # no refusal word
    assert B.hard_case_issues(tr([neg("negated", "मैंने नहीं लिया"), T("।")]), TYPES, "refusal_confirmation", None, act="refuse")


def test_approximate_relative_word_must_sit_next_to_the_value():
    amount = tr([T("बिल करीब"), E("amount_inr_1", "दो सौ रुपये"), T("आया।")])
    plain = tr([T("बिल"), E("amount_inr_1", "दो सौ रुपये"), T("आया।")])
    assert B.hard_case_issues(amount, TYPES, "approximate_relative", None) == []
    assert B.hard_case_issues(plain, TYPES, "approximate_relative", None)
    line = R.hard_case_line(SimpleNamespace(hard_case_type=SimpleNamespace(value="approximate_relative"), seed="x"), None)
    assert "करीब" in line and "के बाद" in line


def test_opening_key_is_the_first_three_words_without_marks():
    assert R.opening_key("जी, मैं कल बैंक गई थी।") == "जी मैं कल"
    assert R.opening_key("हाँ।") == "हां"  # chandrabindu folded


def test_similarity_gate_needs_high_cosine_and_a_shared_four_word_run():
    import collections, threading
    import similarity_record as S

    class Fake:
        table = {"a": [1.0, 0.0], "b": [0.96, 0.28], "c": [0.0, 1.0]}

        def encode(self, texts, normalize_embeddings=True):
            return [self.table[t.split("|")[0]] for t in texts]

    rec = S.SimilarityRecorder.__new__(S.SimilarityRecorder)
    rec.model_name, rec._model, rec._lock, rec._by_domain = "fake", Fake(), threading.Lock(), collections.defaultdict(list)
    same = "a| मैं कल बैंक गया था और <amount_inr> जमा किए"
    blocked, info, _ = rec.check_and_add("t-1", "telecom", None, same, 0.93, 1, True)
    assert not blocked and info["max_cos"] is None
    # cosine 0.96 and a shared real 4-word run -> blocked, and not added
    blocked, info, near = rec.check_and_add("t-2", "telecom", None, "b| मैं कल बैंक गया था और फिर", 0.93, 1, True)
    assert blocked and info["blocked_by"] == "t-1" and info["blocked_shared_4grams"] >= 1 and near == same
    assert len(rec._by_domain["telecom"]) == 1
    # cosine 0.96 but no shared real 4-word run -> passes
    blocked, info, _ = rec.check_and_add("t-3", "telecom", None, "b| बिलकुल अलग बात <amount_inr> आज", 0.93, 1, True)
    assert not blocked and info["max_cos"] == 0.96
    # record_only never blocks; other domains and pair partners are not compared
    blocked, _, _ = rec.check_and_add("t-4", "telecom", None, "b| मैं कल बैंक गया था और फिर", 0.93, 1, False)
    assert not blocked
    blocked, info, _ = rec.check_and_add("h-1", "healthcare", None, same, 0.93, 1, True)
    assert not blocked and info["max_cos"] is None
    blocked, _, _ = rec.check_and_add("t-5", "telecom", "vg-1", same, 0.93, 1, True)
    assert blocked  # t-1 is not its partner
    rec.check_and_add("p-a", "sports", "vg-2", same, 0.93, 1, True)
    blocked, _, _ = rec.check_and_add("p-b", "sports", "vg-2", same, 0.93, 1, True)
    assert not blocked  # minimal-pair halves are exempt from each other


def test_four_grams_skip_entity_masks():
    import similarity_record as S
    assert S.four_grams("मैं <amount_inr> दूँगा कल सुबह पक्का") == {("दूँगा", "कल", "सुबह", "पक्का")}


def test_approximate_slot_without_a_value_entity_gets_amount_time_and_date(monkeypatch):
    monkeypatch.setenv("SDG_NO_PLACEHOLDER", "0")  # the pre-v9 path; v9 widens or changes the hard case instead
    from types import SimpleNamespace
    from sdg.models import ScenarioCard, SlotType
    card = ScenarioCard.model_validate({"scenario_id": "events_entertainment-001", "domain": "events_entertainment", "title": "t", "setting": "s",
                                        "scenario": "x", "people": [{"role": "a", "description": "b"}],
                                        "entities": [{"type": "person_name", "description": "a name"}]})
    approx = SimpleNamespace(hard_case_type=SimpleNamespace(value="approximate_relative"))
    out = R.Run.card_for_slot(card, approx)
    assert [e.type for e in out.entities[1:]] == [SlotType.AMOUNT_INR, SlotType.TIME, SlotType.DATE]
    plain = SimpleNamespace(hard_case_type=SimpleNamespace(value="negation"))
    assert R.Run.card_for_slot(card, plain) is card




def test_english_refusal_confirmation_and_approximate_words_pass_the_gates():
    assert B.hard_case_issues(tr([T("नो, मुझे यह प्लान नहीं चाहिए।")]), TYPES, "refusal_confirmation", None, act="refuse") == []
    assert B.hard_case_issues(tr([T("यस, ओके, आप कर दीजिए।")]), TYPES, "refusal_confirmation", None, act="confirm") == []
    assert B.hard_case_issues(tr([T("बिल अराउंड"), E("amount_inr_1", "फाइव हंड्रेड रुपीज़"), T("आया।")]), TYPES, "approximate_relative", None) == []



# ------------------------------------------------------------------ gates that must not reject correct transcripts (1 Nov 2026)
import hard_case_nlp as H  # noqa: E402


@pytest.mark.parametrize("words", ["मैंने पैसे नहीं भेजे", "उन्होंने बिना रसीद के पैसे ले लिए", "मैंने कभी नहीं कहा", "बैंक ने मना कर दिया",
                                   "उसने इनकार कर दिया", "आई डिड नॉट पे", "पैसे न मिले न रसीद"])
def test_negated_claims_in_many_shapes_pass(words):
    assert B.hard_case_issues(tr([neg("negated", words), T("।")]), TYPES, "negation", "negated") == []


@pytest.mark.parametrize("words", ["पैसे आ गए हैं ना", "आप जल्दी भेज दीजिए न", "मैंने पूरे पैसे दे दिए", "बिना किसी दिक्कत के पैसे आ गए",
                                   "नो प्रॉब्लम पैसे मिल गए"])
def test_affirmed_claims_with_the_tag_particle_pass(words):
    assert B.hard_case_issues(tr([neg("affirmed", words), T("?")]), TYPES, "negation", "affirmed") == []


def test_affirmed_claim_with_a_real_negation_still_fails():
    assert B.hard_case_issues(tr([neg("affirmed", "मैंने पैसे नहीं दिए"), T("।")]), TYPES, "negation", "affirmed")
    assert B.hard_case_issues(tr([neg("affirmed", "उसने न पैसे दिए"), T("।")]), TYPES, "negation", "affirmed")


def test_counterfactual_and_bina_count_as_a_condition_not_met():
    cond = lambda ante, cons: {"kind": "condition", "relation": "if_then", "target_slot_id": "amount_inr_1",  # noqa: E731
                               "antecedent": ante, "consequent": [T(cons)]}
    cf = tr([cond([T("अगर"), E("amount_inr_1", "दो सौ रुपये"), T("समय पर आते")], "तो मैं रुक जाता"), T("।")])
    assert B.hard_case_issues(cf, TYPES, "condition", "not_met") == []
    bina = tr([cond([E("amount_inr_1", "दो सौ रुपये"), T("जमा किए बिना")], "काम नहीं होगा"), T("।")])
    assert B.hard_case_issues(bina, TYPES, "condition", "not_met") == []


@pytest.mark.parametrize("text,act", [("रहने दीजिए, मुझे यह प्लान नहीं चाहिए।", "refuse"), ("मैं यह नहीं लूँगी।", "refuse"),
                                      ("माफ़ कीजिए, ज़रूरत नहीं है।", "refuse"), ("जी हाँ, कर दीजिए।", "confirm"), ("चलेगा, फ़ाइनल कर दो।", "confirm")])
def test_refusal_and_confirmation_phrases_pass(text, act):
    assert B.hard_case_issues(tr([T(text)]), TYPES, "refusal_confirmation", None, act=act) == []


@pytest.mark.parametrize("before,surface,after", [("बिल", "दो सौ रुपये", "के आसपास आया।"), ("बिल लगभग", "दो सौ रुपये", "आया।"),
                                                  ("बिल", "दो सौ रुपये", "से ज़्यादा आया।"), ("खर्चा कोई", "दो सौ रुपये", "होगा।")])
def test_approximation_before_or_after_the_value_passes(before, surface, after):
    t = tr([T(before), E("amount_inr_1", surface), T(after)])
    assert B.hard_case_issues(t, TYPES, "approximate_relative", None) == []


def test_word_count_has_a_floor_of_four_words_on_short_clips():
    t = tr([T("जी मैं आज आ रहा हूँ आप देख लीजिए बस इतना ही।")])  # 11 words
    rows = {c["name"]: c for c in B.run_checks(t, [], 15, 0.25, "none", None)}
    assert rows["word_count"]["status"] == "pass"  # 15 +- 4 (25% would be 11.25 to 18.75: 11 would fail)


def test_disfluency_one_over_is_flagged_not_failed():
    t = tr([DIS("filled_pause", "अ"), T("जी"), DIS("filled_pause", "अ"), T("ठीक है।")])
    band = {"min_count": 1, "max_count": 1, "allowed": ["filled_pause"]}
    assert B.disfluency_issues(t, band) == []
    rows = B.run_checks(t, [], 5, 0.25, "none", None, band=band)
    assert any(r["name"] == "disfluency_over_by_one" and r["status"] == "flag" for r in rows)


def test_hindi_punctuation_is_kept_and_laid_out():
    obj = {"sentences": [{"segments": [{"kind": "text", "t": "जी , मैंने \"कल\" पैसे भेजे !"}]},
                         {"segments": [{"kind": "text", "t": "रुकिए... डॉ. शर्मा (अभी) आए नहीं."}]}]}
    R.clean_marks(obj)
    assert obj["sentences"][0]["segments"][0]["t"] == 'जी, मैंने "कल" पैसे भेजे!'
    assert obj["sentences"][1]["segments"][0]["t"] == "रुकिए… डॉ॰ शर्मा अभी आए नहीं।"


def test_punctuation_gate_accepts_hindi_marks_and_rejects_errors():
    ok = tr([T("हाँ, मैंने उनसे कहा: \"धीरे-धीरे चलिए\"; पर वे नहीं रुके!")])
    assert B.level1(ok, B.verbatim_text(ok))[0]
    for bad in ('उन्होंने कहा "रुकिए।', "पैसे / रसीद भेजिए।", "मैं आ रही हूँ,"):
        t = tr([T(bad)])
        assert not B.level1(t, B.verbatim_text(t))[0], bad


def test_spaced_full_stop_becomes_purn_viram():
    import hindi_punct as P
    assert P.tidy("भेजे थे .") == "भेजे थे।" and P.tidy("डॉ. शर्मा आए.") == "डॉ॰ शर्मा आए।"


def test_marks_are_not_words():
    assert B._words("जी, मैंने — हाँ… \"कल\" भेजे।") == ["जी", "मैंने", "हाँ", "कल", "भेजे"]


def test_json_with_trailing_commas_and_curly_quotes_is_read():
    from sdg.prompts import json_object
    assert json_object('{"plan": {"goal": “g”,}, "sentences": [],}') == {"plan": {"goal": "g"}, "sentences": []}


def test_real_conditions_are_not_taken_for_counterfactuals():
    assert H.is_counterfactual("अगर पैसे समय पर आते", "तो मैं रुक जाता")
    assert not H.is_counterfactual("अगर खाते में पैसे हैं", "तो भेज दीजिए")
    assert not H.is_counterfactual("अगर आप पैसे भेजते हैं", "तो रसीद मिलेगी")


def test_plain_ji_is_not_a_confirmation():
    assert not H.act_cues("जी मैं कल आऊँगी।", "confirm")
    assert H.act_cues("जी हाँ मैं कल आऊँगी।", "confirm")


def test_missing_sentence_end_is_added_not_retried():
    obj = {"sentences": [{"segments": [{"kind": "text", "t": "कुल रकम"}, {"kind": "entity", "slot_id": "amount_inr_1", "t": "दो सौ रुपये"},
                                       {"kind": "delivery", "tag": "<sigh>"}]},
                         {"segments": [{"kind": "text", "t": "ठीक है."}]}, {"segments": [{"kind": "text", "t": "भेज दीजिए |"}]}]}
    R.clean_marks(obj)
    s0, s1, s2 = (x["segments"] for x in obj["sentences"])
    assert s0[2] == {"kind": "text", "t": "।"} and s1[0]["t"] == "ठीक है।" and s2[0]["t"].endswith("।")


def test_opening_key_skips_fillers_and_punctuation():
    assert R.opening_key("अ, जी मैं कल") == R.opening_key("जी मैं कल आई") == "जी मैं कल"


def test_rupaye_spellings_match_for_presence():
    from sdg import validation as V
    assert V._norm("दो सौ रुपए") == V._norm("दो सौ रुपये")


def test_filler_only_sentence_is_merged_not_ended():
    obj = {"sentences": [{"segments": [{"kind": "text", "t": "खर्च अलग जोड़ रहे हैं।"}]},
                         {"segments": [{"kind": "disfluency", "type": "filled_pause", "t": "अ"}, {"kind": "text", "t": "।"}]},
                         {"segments": [{"kind": "text", "t": "मुझे जल्दी है।"}]}]}
    R.clean_marks(obj)
    assert len(obj["sentences"]) == 2
    assert obj["sentences"][1]["segments"][0] == {"kind": "disfluency", "type": "filled_pause", "t": "अ"}


def test_tag_before_a_dependent_word_moves_to_the_next_break():
    obj = {"sentences": [{"segments": [{"kind": "text", "t": "पन्ना अटक"}, {"kind": "delivery", "tag": "<short pause>"},
                                       {"kind": "text", "t": "गया है, आप देखिए।"}]}]}
    R.clean_marks(obj)
    segs = obj["sentences"][0]["segments"]
    assert [x.get("t") or x.get("tag") for x in segs] == ["पन्ना अटक", "गया है,", "<short pause>", "आप देखिए।"]


def test_tag_at_a_natural_break_stays():
    obj = {"sentences": [{"segments": [{"kind": "text", "t": "भैंस अभी भी पड़ी है,"}, {"kind": "delivery", "tag": "<sigh>"},
                                       {"kind": "text", "t": "साँस भारी है।"}]}]}
    R.clean_marks(obj)
    assert obj["sentences"][0]["segments"][1] == {"kind": "delivery", "tag": "<sigh>"}


def test_count_with_its_noun_is_trimmed():
    assert R.trim_count("दूसरी जमात") == "दूसरी" and R.trim_count("तीन सौ लोग") == "तीन सौ" and R.trim_count("बयालीस") == "बयालीस"


def test_entity_text_with_extra_words_is_split():
    obj = {"sentences": [{"segments": [{"kind": "entity", "slot_id": "count_or_ordinal_1", "t": "दूसरी जमात"}, {"kind": "text", "t": "रुकेगी।"}]}]}
    R.split_entity_tails(obj, {"count_or_ordinal_1": "दूसरी"})
    assert obj["sentences"][0]["segments"][:2] == [{"kind": "entity", "slot_id": "count_or_ordinal_1", "t": "दूसरी"}, {"kind": "text", "t": "जमात"}]


@pytest.mark.parametrize("broken", [
    '{"plan": {"goal": "g", "moment": "m", "entities": [{"ref": "E1"}]}, "sentences": [{"segments": [{"kind": "text", "t": "जी।"}]}]}隐患, "mode_used": "straight"}',
    '{"plan": {"goal": "g", "moment": "m", "entities": [{"ref": "E1"}]}, "sentences": [{"segments": [{"kind": "text", "t": "जी।"} balanced: true}], "mode_used": "x"}',
    '{"plan": {"goal": "g", "moment": "m", "entities": [{"ref": "E1"}]}}, "sentences": [{"segments": [{"kind": "text", "t": "जी।"}]}]}',
    '{"plan": {"goal": "g", "moment": "m"}, "entities": [{"ref": "E1"}], "sentences": [{"segments": [{"kind": "text", "t": "जी।"}]}]}',
])
def test_reply_glitches_from_the_pilot_are_repaired(broken):
    from sdg.prompts import json_object
    o = json_object(broken)
    assert o["plan"]["entities"] == [{"ref": "E1"}] and o["sentences"][0]["segments"][0]["t"] == "जी।"


def test_partner_claim_is_the_negated_claim_of_half_a():
    a = tr([T("सुनिए,"), neg("negated", "हम आपको अकेला नहीं छोड़ेंगे"), T("।")])
    assert R.partner_claim(a, "negation") == "हम आपको अकेला नहीं छोड़ेंगे"
    assert R.partner_claim(a, "condition") is None


def test_v9_no_menu_and_no_placeholder_by_default(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.delenv("SDG_V9", raising=False)
    fake = SimpleNamespace(a=SimpleNamespace(trim_menu=False), menu="FULL")
    assert R.Run.menu_for(fake, SimpleNamespace(entities=[])) == ""
