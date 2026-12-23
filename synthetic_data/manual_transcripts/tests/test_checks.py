import math
import shutil
from pathlib import Path

import pytest

from recpipe.checks import (
    ClipSpec,
    ExpectedEntity,
    Marker,
    Script,
    ScriptEntity,
    TranscriptChecker,
    occurrences,
    spelling_variants,
    split_sentences,
    summarize,
    tokens,
)
from recpipe.config import load_config
from recpipe.lexicon import load_lexicons
from recpipe.planner import ClipSlot
from recpipe.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def world():
    cfg = load_config(ROOT / "tests" / "fixtures" / "pipeline_5clip.yaml").pipeline
    tax = load_taxonomy(ROOT / "config" / "taxonomy.yaml").taxonomy
    lex = load_lexicons(ROOT / "data" / "lexicons", tax).lexicons
    return cfg, tax, lex


@pytest.fixture(scope="module")
def checker(world):
    return TranscriptChecker(*world)


def slot_for(text, entities, phenomenon, *, gender="male", digit_string=False, person_or_org=True, position=None, band="b30_40"):
    n = len(tokens(text))
    return ClipSlot(
        clip_id="t-c1", scenario_id="t", clip_index=1, domain="banking_payments", pool="main", moment="opening_report", gender=gender,
        age_band="age_31_50", speech_register="casual", tech_familiarity="medium", listener="service_agent", code_mix="medium", band=band,
        target_s=35.0, word_target=n, word_min=math.floor(n * 0.8), word_max=math.ceil(n * 1.2), entity_range=(4, 12), entity_count=len(entities),
        phenomenon=phenomenon, position=position, digit_string=digit_string, digit_style="hindi_names" if digit_string else None,
        person_or_org=person_or_org, pair_id=None, pair_kind=None, pair_role=None)


def build(text, entities, marker, *, gender="male", digit_string=False, person_or_org=True, verb_pair_id=None, position=None):
    spec = ClipSpec(slot=slot_for(text, entities, marker.type, gender=gender, digit_string=digit_string, person_or_org=person_or_org, position=position),
                    entities=tuple(ExpectedEntity(cls=c, surface=s) for c, s in entities), verb_pair_id=verb_pair_id)
    script = Script(clip_id="t-c1", text=text, entities=tuple(ScriptEntity(cls=c, surface=s) for c, s in entities), phenomenon=marker)
    return spec, script


PERSON, ORG = ("person", "रमेश यादव"), ("org", "नवजीवन बैंक")
INTRO = "नमस्ते, मेरा नाम रमेश यादव है। नवजीवन बैंक में मेरा अकाउंट है। "

GOOD = {
    "none": dict(
        text=INTRO + "मैंने कल पच्चीस हज़ार रुपये ट्रांसफर किए थे। ट्रांज़ैक्शन का नंबर नौ आठ सात छह पाँच चार तीन दो है।",
        entities=[PERSON, ORG, ("date", "कल"), ("amount", "पच्चीस हज़ार रुपये"), ("account_id", "नौ आठ सात छह पाँच चार तीन दो")],
        marker=Marker(type="none"), digit_string=True),
    "negation": dict(
        text=INTRO + "मैंने वह पच्चीस हज़ार रुपये कल ट्रांसफर नहीं किए थे। फिर भी अकाउंट से पैसे कट गए।",
        entities=[PERSON, ORG, ("amount", "पच्चीस हज़ार रुपये"), ("date", "कल")],
        marker=Marker(type="negation", span="ट्रांसफर नहीं किए थे")),
    "condition": dict(
        text=INTRO + "अगर पच्चीस हज़ार रुपये कल तक अकाउंट में वापस नहीं आए तो मैं बैंक में कंप्लेंट करूँगा।",
        entities=[PERSON, ORG, ("amount", "पच्चीस हज़ार रुपये"), ("date", "कल")],
        marker=Marker(type="condition", span="अगर पच्चीस हज़ार रुपये कल तक अकाउंट में वापस नहीं आए तो मैं बैंक में कंप्लेंट करूँगा")),
    "self_correction": dict(
        text=INTRO + "मैंने कल पाँच हज़ार नहीं, मतलब छह हज़ार रुपये भेजे थे।",
        entities=[PERSON, ORG, ("date", "कल"), ("amount", "छह हज़ार रुपये")],
        marker=Marker(type="self_correction", span="पाँच हज़ार नहीं, मतलब छह हज़ार रुपये", abandoned="पाँच हज़ार", final="छह हज़ार रुपये")),
    "refusal_or_confirmation": dict(
        text=INTRO + "बैंक वालों ने मुझे पच्चीस हज़ार रुपये का लोन ऑफर किया, लेकिन मैंने मना कर दिया।",
        entities=[PERSON, ORG, ("amount", "पच्चीस हज़ार रुपये"), ("product", "लोन")],
        marker=Marker(type="refusal_or_confirmation", span="मैंने मना कर दिया")),
    "role_swap": dict(
        text=INTRO + "मैंने विकास को कल पच्चीस हज़ार रुपये दिए थे। उसने मुझे कोई रसीद नहीं दी।",
        entities=[PERSON, ORG, ("person", "विकास"), ("date", "कल"), ("amount", "पच्चीस हज़ार रुपये")],
        marker=Marker(type="role_swap", span="मैंने विकास को कल पच्चीस हज़ार रुपये दिए थे", subject="मैंने", object="विकास", verb="दिए")),
    "decisive_final_verb": dict(
        text=INTRO + "मैंने परसों अपना पुराना बैंक खाता जो मेरे नाम पर था सुबह बंद करवा दिया। उसमें पचास हज़ार रुपये थे।",
        entities=[PERSON, ORG, ("date", "परसों"), ("amount", "पचास हज़ार रुपये")],
        marker=Marker(type="decisive_final_verb", sentence="मैंने परसों अपना पुराना बैंक खाता जो मेरे नाम पर था सुबह बंद करवा दिया।", pair_id="open_close", side="b"),
        verb_pair_id="open_close"),
    "approximate_or_relative": dict(
        text=INTRO + "मैं अगले बुधवार शाम को पाँच बजे के बाद बैंक आऊँगा। तब तक दो तीन हज़ार रुपये का इंतज़ाम कर लूँगा।",
        entities=[PERSON, ORG, ("date", "अगले बुधवार"), ("time", "शाम को पाँच बजे के बाद"), ("amount", "दो तीन हज़ार रुपये")],
        marker=Marker(type="approximate_or_relative", span="दो तीन हज़ार रुपये")),
    "dictation": dict(
        text=INTRO + "मेरा फोन नंबर लिख लीजिए, नौ आठ सात छह पाँच चार तीन दो एक शून्य।",
        entities=[PERSON, ORG, ("phone", "नौ आठ सात छह पाँच चार तीन दो एक शून्य")],
        marker=Marker(type="dictation", span="नौ आठ सात छह पाँच चार तीन दो एक शून्य"), digit_string=True),
    "question_vs_statement": dict(
        text=INTRO + "क्या मेरे अकाउंट में पच्चीस हज़ार रुपये कल जमा हुए थे?",
        entities=[PERSON, ORG, ("amount", "पच्चीस हज़ार रुपये"), ("date", "कल")],
        marker=Marker(type="question_vs_statement", span="क्या मेरे अकाउंट में पच्चीस हज़ार रुपये कल जमा हुए थे?")),
}


def make(name, **override):
    g = {**GOOD[name], **override}
    return build(g["text"], g["entities"], g["marker"], gender=g.get("gender", "male"), digit_string=g.get("digit_string", False),
                 person_or_org=g.get("person_or_org", True), verb_pair_id=g.get("verb_pair_id"), position=g.get("position"))


def codes(result, severity=None):
    return {i.code for i in result.issues if severity is None or i.severity == severity}


@pytest.mark.parametrize("name", list(GOOD))
def test_a_well_formed_transcript_for_each_phenomenon_has_no_errors(checker, name):
    spec, script = make(name)
    result = checker.check(spec, script)
    assert result.ok, [(i.code, i.message) for i in result.errors]


# ---------------------------------------------------------------- format
@pytest.mark.parametrize("bad,expect", [
    ("मैंने 500 रुपये भेजे।", "digits"), ("मैंने ५०० रुपये भेजे।", "digits"), ("मैंने account खोला।", "Latin"), ("मैंने वाई-फ़ाई लगवाया।", "hyphens"),
    ("मैंने (शायद) भेजा।", "symbols or brackets"),
])
def test_forbidden_characters_are_caught(checker, bad, expect):
    spec, script = make("none")
    script = script.model_copy(update={"text": bad})
    result = checker.check(spec, script)
    assert "format_chars" in codes(result) and expect in " ".join(i.message for i in result.errors)


def test_the_transcript_must_end_with_a_sentence_mark_and_not_double_them(checker):
    spec, script = make("none")
    for text in (script.text.rstrip("।"), script.text + "।", script.text[:-1] + "?।"):
        assert "format_marks" in codes(checker.check(spec, script.model_copy(update={"text": text})))


def test_extra_spaces_and_line_breaks_are_caught(checker):
    spec, script = make("none")
    for text in (script.text.replace("मेरा नाम", "मेरा  नाम"), script.text + "\n", " " + script.text):
        assert "format_chars" in codes(checker.check(spec, script.model_copy(update={"text": text})))


def test_a_non_canonical_english_spelling_is_flagged_with_the_right_one(checker):
    spec, script = make("none")
    bad = script.model_copy(update={"text": script.text.replace("अकाउंट", "अकाउन्ट")})
    result = checker.check(spec, bad)
    assert "english_spelling" in codes(result) and any("अकाउंट" in i.message for i in result.errors)


def test_a_number_word_outside_any_entity_is_a_stray_number(checker):
    spec, script = make("none")
    bad = script.model_copy(update={"text": script.text.replace("नमस्ते,", "नमस्ते, पिछले तीन सौ दिन से", 1)})
    assert "stray_number" in codes(checker.check(spec, bad))


def test_the_abandoned_value_of_a_self_correction_may_contain_number_words(checker):
    spec, script = make("self_correction")
    assert "stray_number" not in codes(checker.check(spec, script))


# ---------------------------------------------------------------- entities and coverage
def test_a_missing_or_extra_annotation_is_caught(checker):
    spec, script = make("none")
    missing = script.model_copy(update={"entities": script.entities[:-1]})
    assert {"entity_set", "entity_count"} <= codes(checker.check(spec, missing))
    extra = script.model_copy(update={"entities": (*script.entities, ScriptEntity(cls="place", surface="जयपुर"))})
    assert {"entity_set", "entity_count", "entity_missing"} <= codes(checker.check(spec, extra))


def test_an_annotated_entity_that_is_not_in_the_text_is_caught(checker):
    spec, script = make("none")
    entities = (*script.entities[:-1], ScriptEntity(cls="account_id", surface="एक दो तीन"))
    assert "entity_missing" in codes(checker.check(spec, script.model_copy(update={"entities": entities})))


def test_entity_surfaces_must_match_as_whole_phrases(checker):
    spec, script = make("none")
    bad = script.model_copy(update={"text": script.text.replace("कल ", "कलम ", 1)})
    assert "entity_missing" in codes(checker.check(spec, bad))


def test_coverage_rules(checker):
    spec, script = make("none")
    one_class = [("amount", "पच्चीस हज़ार रुपये")] * 1
    text = "मैंने पच्चीस हज़ार रुपये ट्रांसफर किए थे।"
    s2, sc2 = build(text, one_class, Marker(type="none"), person_or_org=False)
    assert {"coverage_classes", "coverage_share"} <= codes(checker.check(s2, sc2))
    s3, sc3 = build("मैंने नवजीवन बैंक का नाम सुना है।", [("org", "नवजीवन बैंक")] * 1, Marker(type="none"))
    assert "coverage_numeric" in codes(checker.check(s3, sc3))
    # a planned digit string without a phone or account entity, a planned person or org without one
    s4, sc4 = build("मैंने कल पच्चीस हज़ार रुपये भेजे थे।", [("date", "कल"), ("amount", "पच्चीस हज़ार रुपये")], Marker(type="none"), digit_string=True, person_or_org=True)
    assert {"coverage_digit_string", "coverage_person_org"} <= codes(checker.check(s4, sc4))


# ---------------------------------------------------------------- length and reader limits
def test_word_count_outside_the_slot_range_is_an_error(checker):
    spec, script = make("none")
    longer = script.model_copy(update={"text": script.text[:-1] + " और मुझे इसके बारे में पूरी जानकारी चाहिए, कृपया जल्दी बताइए कि क्या हुआ है।" * 3})
    assert "length_words" in codes(checker.check(spec, longer))
    shorter = script.model_copy(update={"text": "नमस्ते।"})
    assert "length_words" in codes(checker.check(spec, shorter), "error") or "format_marks" in codes(checker.check(spec, shorter))


def test_a_clip_that_would_read_outside_its_band_is_a_warning_not_an_error(checker, world):
    cfg, _, _ = world
    spec, script = make("none")
    short_slot = spec.slot.model_copy(update={"word_min": 1, "word_max": 500})
    result = checker.check(spec.model_copy(update={"slot": short_slot}), script)
    seconds = len(tokens(script.text)) / cfg.words.per_second
    band = next(b for b in cfg.duration_bands if b.name == "b30_40")
    assert ("length_band" in codes(result, "warning")) == (not band.lo <= seconds <= band.hi)
    assert result.ok


def test_a_sentence_over_thirty_words_and_a_long_unbroken_stretch_are_caught(checker):
    spec, script = make("none")
    long_sentence = INTRO + " ".join(["मैंने कल पच्चीस हज़ार रुपये ट्रांसफर किए थे"] + ["और फिर बैंक गया"] * 7) + "।"
    r = checker.check(spec, script.model_copy(update={"text": long_sentence}))
    assert "reader_sentence" in codes(r) and "reader_unbroken" in codes(r)


def test_a_long_run_of_number_words_is_caught(checker):
    spec, script = make("none")
    run = " ".join(["एक दो तीन चार पाँच छह सात आठ नौ एक दो तीन चार"])
    bad = script.model_copy(update={"text": script.text.replace("नौ आठ सात छह पाँच चार तीन दो", run), "entities": (*script.entities[:-1], ScriptEntity(cls="account_id", surface=run))})
    spec2 = spec.model_copy(update={"entities": (*spec.entities[:-1], ExpectedEntity(cls="account_id", surface=run))})
    assert "reader_number_run" in codes(checker.check(spec2, bad))


def test_tongue_twisters_and_triple_repeats_are_caught(checker):
    spec, script = make("none")
    twister = script.model_copy(update={"text": script.text.replace("नमस्ते,", "नमस्ते, बहुत बड़ी बैंक बात बताता", 1)})
    assert "reader_twister" in codes(checker.check(spec, twister))
    triple = script.model_copy(update={"text": script.text.replace("नमस्ते,", "नमस्ते, हाँ हाँ हाँ", 1)})
    assert "reader_triple" in codes(checker.check(spec, triple))


# ---------------------------------------------------------------- language purity and safety
def test_a_word_from_another_language_fails(checker):
    spec, script = make("none")
    bad = script.model_copy(update={"text": script.text.replace("नमस्ते,", "नमस्ते, रउआ", 1)})
    result = checker.check(spec, bad)
    assert "other_language" in codes(result) and any("bhojpuri" in i.message for i in result.errors)


def test_a_banned_term_fails_once_the_list_has_content(world, tmp_path):
    cfg, tax, _ = world
    copy_dir = tmp_path / "lex"
    shutil.copytree(ROOT / "data" / "lexicons", copy_dir)
    (copy_dir / "banned_terms.txt").write_text("# test list\nनिषिद्ध\n", encoding="utf-8")
    checker = TranscriptChecker(cfg, tax, load_lexicons(copy_dir, tax).lexicons)
    spec, script = make("none")
    assert "banned_term" in codes(checker.check(spec, script.model_copy(update={"text": script.text.replace("नमस्ते,", "नमस्ते, निषिद्ध", 1)})))
    assert "banned_term" not in codes(checker.check(spec, script))


def test_the_shipped_banned_list_is_empty_so_the_safety_check_protects_nothing_yet(world):
    assert world[2].banned_terms == ()


# ---------------------------------------------------------------- gender agreement
def test_gender_agreement_on_first_person_forms(checker):
    text = INTRO + "मैं कल बैंक गई हूँ। मैंने पच्चीस हज़ार रुपये भेजे थे।"
    entities = [PERSON, ORG, ("date", "कल"), ("amount", "पच्चीस हज़ार रुपये")]
    male = build(text, entities, Marker(type="none"), gender="male")
    female = build(text, entities, Marker(type="none"), gender="female")
    assert "gender_agreement" in codes(checker.check(*male), "error")
    assert "gender_agreement" not in codes(checker.check(*female))
    masc = text.replace("गई हूँ", "गया हूँ")
    assert "gender_agreement" in codes(checker.check(*build(masc, entities, Marker(type="none"), gender="female")), "error")
    assert "gender_agreement" not in codes(checker.check(*build(masc, entities, Marker(type="none"), gender="male")))


def test_a_was_form_next_to_main_is_only_a_warning(checker):
    text = INTRO + "मैं कल बैंक गई थी। मैंने पच्चीस हज़ार रुपये भेजे थे।"
    entities = [PERSON, ORG, ("date", "कल"), ("amount", "पच्चीस हज़ार रुपये")]
    r = checker.check(*build(text, entities, Marker(type="none"), gender="male"))
    assert "gender_agreement" in codes(r, "warning") and r.ok


# ---------------------------------------------------------------- phenomena
def test_the_script_must_mark_the_planned_phenomenon(checker):
    spec, script = make("negation")
    assert "phenomenon_type" in codes(checker.check(spec, script.model_copy(update={"phenomenon": Marker(type="condition", span="x")})))
    assert "phenomenon_span" in codes(checker.check(spec, script.model_copy(update={"phenomenon": Marker(type="negation", span="कोई और वाक्य")})))


@pytest.mark.parametrize("name,marker,expect", [
    ("negation", Marker(type="negation", span="कल ट्रांसफर"), "phenomenon_negation"),
    ("condition", Marker(type="condition", span="पच्चीस हज़ार रुपये कल तक अकाउंट में वापस नहीं आए"), "phenomenon_condition"),
    ("refusal_or_confirmation", Marker(type="refusal_or_confirmation", span="लोन ऑफर किया"), "phenomenon_refusal"),
    ("approximate_or_relative", Marker(type="approximate_or_relative", span="का इंतज़ाम कर लूँगा"), "phenomenon_approximate"),
    ("dictation", Marker(type="dictation", span="फोन नंबर लिख लीजिए"), "phenomenon_dictation"),
    ("question_vs_statement", Marker(type="question_vs_statement", span="मेरे अकाउंट में"), None),
])
def test_marker_cues_are_required(checker, name, marker, expect):
    spec, script = make(name)
    r = checker.check(spec, script.model_copy(update={"phenomenon": marker}))
    if expect:
        assert expect in codes(r)
    else:
        assert r.ok  # the question phenomenon is proved by a '?' sentence in the text, not by the span


def test_a_question_clip_without_a_question_mark_fails(checker):
    spec, script = make("question_vs_statement")
    marker = script.phenomenon.model_copy(update={"span": "क्या मेरे अकाउंट में पच्चीस हज़ार रुपये कल जमा हुए थे"})
    bad = script.model_copy(update={"text": script.text[:-1] + "।", "phenomenon": marker})
    assert "phenomenon_question" in codes(checker.check(spec, bad))


@pytest.mark.parametrize("change,expect", [
    ({"abandoned": "छह हज़ार रुपये"}, "phenomenon_correction"),                       # abandoned equals final
    ({"abandoned": "सात हज़ार"}, "phenomenon_correction"),                              # abandoned not in the text
    ({"abandoned": "छह हज़ार रुपये", "final": "पाँच हज़ार"}, "phenomenon_correction"),  # final before abandoned
])
def test_self_correction_structure(checker, change, expect):
    spec, script = make("self_correction")
    marker = script.phenomenon.model_copy(update=change)
    assert expect in codes(checker.check(spec, script.model_copy(update={"phenomenon": marker})))


def test_self_correction_needs_a_repair_cue_and_an_abandoned_value_that_is_not_an_entity(checker):
    spec, script = make("self_correction")
    no_cue = script.model_copy(update={"text": script.text.replace("नहीं, मतलब ", ""),
                                       "phenomenon": script.phenomenon.model_copy(update={"span": "पाँच हज़ार छह हज़ार रुपये"})})
    assert "phenomenon_correction" in codes(checker.check(spec, no_cue))
    annotated = script.model_copy(update={"entities": (*script.entities, ScriptEntity(cls="amount", surface="पाँच हज़ार"))})
    assert "phenomenon_correction" in codes(checker.check(spec, annotated))


def test_the_abandoned_value_must_not_come_back_as_a_fact(checker):
    spec, script = make("self_correction")
    again = script.model_copy(update={"text": script.text[:-1] + " और पाँच हज़ार रुपये बाकी हैं।"})
    assert "phenomenon_correction" in codes(checker.check(spec, again))


def test_role_swap_needs_both_parties_and_the_verb_in_one_sentence(checker):
    spec, script = make("role_swap")
    split = script.model_copy(update={"phenomenon": script.phenomenon.model_copy(update={"verb": "रसीद"})})
    assert "phenomenon_role" in codes(checker.check(spec, split))
    same = script.model_copy(update={"phenomenon": script.phenomenon.model_copy(update={"object": "मैंने"})})
    assert "phenomenon_role" in codes(checker.check(spec, same))


def test_the_decisive_verb_must_be_in_the_last_words_and_on_the_right_side(checker):
    spec, script = make("decisive_final_verb")
    wrong_side = script.model_copy(update={"phenomenon": script.phenomenon.model_copy(update={"side": "a"})})
    assert "phenomenon_decisive" in codes(checker.check(spec, wrong_side))
    wrong_pair = spec.model_copy(update={"verb_pair_id": "send_receive"})
    assert "phenomenon_decisive" in codes(checker.check(wrong_pair, script))
    moved = script.model_copy(update={"text": script.text.replace("सुबह बंद करवा दिया", "बंद करवा दिया सुबह में ही"),
                                      "phenomenon": script.phenomenon.model_copy(update={"sentence": "मैंने परसों अपना पुराना बैंक खाता जो मेरे नाम पर था बंद करवा दिया सुबह में ही।"})})
    assert "phenomenon_decisive" in codes(checker.check(spec, moved))


def test_a_short_decisive_sentence_is_rejected(checker):
    text = INTRO + "मैंने परसों खाता बंद करवा दिया। उसमें पचास हज़ार रुपये थे।"
    entities = [PERSON, ORG, ("date", "परसों"), ("amount", "पचास हज़ार रुपये")]
    spec, script = build(text, entities, Marker(type="decisive_final_verb", sentence="मैंने परसों खाता बंद करवा दिया।", pair_id="open_close", side="b"), verb_pair_id="open_close")
    r = checker.check(spec, script)
    assert any("at least 10" in i.message for i in r.errors)


def test_both_verbs_in_the_last_three_words_is_ambiguous_and_fails(checker):
    sentence = "मैंने परसों अपना पुराना बैंक खाता जो मेरे नाम पर था बंद खोल दिया।"
    text = INTRO + sentence + " उसमें पचास हज़ार रुपये थे।"
    entities = [PERSON, ORG, ("date", "परसों"), ("amount", "पचास हज़ार रुपये")]
    marker = Marker(type="decisive_final_verb", sentence=sentence, pair_id="open_close", side="a")
    r = checker.check(*build(text, entities, marker, verb_pair_id="open_close"))
    assert any("opposite verb" in i.message for i in r.errors)


def test_a_decisive_stem_earlier_in_the_sentence_is_only_a_warning(checker):
    sentence = "मैंने परसों अपना पुराना बैंक खाता जो मेरे नाम पर था बंद करके दोबारा खोल दिया।"
    text = INTRO + sentence + " उसमें पचास हज़ार रुपये थे।"
    entities = [PERSON, ORG, ("date", "परसों"), ("amount", "पचास हज़ार रुपये")]
    marker = Marker(type="decisive_final_verb", sentence=sentence, pair_id="open_close", side="a")
    r = checker.check(*build(text, entities, marker, verb_pair_id="open_close"))
    assert r.ok and any("earlier in the sentence" in i.message for i in r.issues if i.severity == "warning")


def test_position_mismatch_is_a_warning_only(checker):
    spec, script = make("negation", position="early")
    r = checker.check(spec, script)
    assert r.ok and ("phenomenon_position" in codes(r, "warning")) == (script.text.find(script.phenomenon.span) / len(script.text) >= 1 / 3)


def test_a_plain_clip_needs_only_the_plain_marker(checker):
    spec, script = make("none")
    assert checker.check(spec, script.model_copy(update={"phenomenon": Marker(type="negation", span="x")})).errors


# ---------------------------------------------------------------- helpers, metrics, batches
def test_metrics_report_style_numbers(checker):
    spec, script = make("none")
    m = checker.check(spec, script).metrics
    assert m["words"] == len(tokens(script.text)) and m["sentences"] == 4 and m["questions"] == 0
    assert 0 < m["english_share"] < 0.5 and m["predicted_seconds"] == round(m["words"] / 2.6, 1) and m["longest_segment_words"] <= 12


def test_a_wrong_clip_id_is_reported(checker):
    spec, script = make("none")
    assert "clip_id" in codes(checker.check(spec, script.model_copy(update={"clip_id": "other"})))


def test_a_transcript_with_format_errors_skips_the_later_checks_and_still_reports(checker):
    spec, script = make("none")
    r = checker.check(spec, script.model_copy(update={"text": "मैंने 500 रुपये भेजे"}))
    assert {"format_chars", "format_marks"} <= codes(r) and "entity_missing" not in codes(r)


def test_summarize_counts_error_and_warning_codes(checker):
    good = checker.check(*make("none"))
    spec, script = make("none")
    bad = checker.check(spec, script.model_copy(update={"text": script.text.replace("अकाउंट", "अकाउन्ट")}))
    s = summarize([good, bad])
    assert s["clips"] == 2 and s["ok"] == 1 and s["pass_rate"] == 0.5 and s["errors"]["english_spelling"] == 1


def test_helpers_split_text_the_way_the_checks_need():
    assert tokens("क्या, ठीक है?") == ["क्या", "ठीक", "है"]
    assert split_sentences("एक बात। दूसरी बात है? हाँ!") == ["एक बात।", "दूसरी बात है?", "हाँ!"]
    assert occurrences("कल कलम कल", "कल") == [(0, 2), (7, 9)]


def test_spelling_variants_cover_the_usual_alternative_spellings(world):
    variants = spelling_variants(world[2].english_words)
    assert variants["अकाउन्ट"] == "अकाउंट"
    assert variants.get("ओफर") == "ऑफर" and variants.get("आफर") == "ऑफर"
    assert "अकाउंट" not in variants  # a canonical spelling is never a variant


def test_ordinary_hindi_words_that_look_like_variants_are_not_flagged(checker, world):
    """बोस (a surname) and माल (goods) are systematic variants of बॉस and मॉल but are real Hindi words in the lexicons."""
    assert "बोस" not in checker._variants and "माल" not in checker._variants
    spec, script = make("none")
    text = script.text.replace("नमस्ते,", "नमस्ते, माल पहुँच गया,", 1)
    assert "english_spelling" not in codes(checker.check(spec, script.model_copy(update={"text": text})))
    assert "अकाउन्ट" in checker._variants  # real misspellings are still caught


def test_every_lexicon_phrase_already_obeys_the_spelling_and_purity_rules(checker, world):
    """Organisations, products, towns and landmarks are spliced into transcripts, so they must not trip the checks themselves."""
    _, _, lex = world
    canonical = set(lex.english_words.values())
    phrases = [o.name for o in lex.orgs] + [p for _, p in lex.products] + [t.name for t in lex.towns] + list(lex.landmarks)
    bad = [(ph, t) for ph in phrases for t in tokens(ph) if (t in checker._variants and t not in canonical) or t in lex.other_language_markers]
    assert bad == []


def test_transcripts_built_around_drawn_values_pass_the_entity_and_format_checks(checker, world):
    """Generators and checks must agree: 300 random draws of five entity classes, spliced into a fixed skeleton, give no error."""
    from recpipe.values import ValueFactory

    factory = ValueFactory(*world)
    for i in range(300):
        gender = "female" if i % 2 else "male"
        style = ("hindi_names", "english_names", "grouped", "english_grouped")[i % 4]
        person = factory.draw("person", "full", key=f"p{i}", gender=gender)
        org = factory.draw("org", "company", key=f"o{i}", domain=world[1].domains[i % len(world[1].domains)].id)  # all domains, as in the real set
        date = factory.draw("date", "relative", key=f"d{i}")
        amount = factory.draw("amount", "rupees", key=f"a{i}")
        phone = factory.draw("phone", "mobile_10_digit", key=f"ph{i}", digit_style=style)
        text = (f"नमस्ते, मेरा नाम {person.surface} है। {org.surface} में मेरा अकाउंट है। मैंने {date.surface} {amount.surface} ट्रांसफर किए थे। "
                f"मेरा फोन नंबर {phone.surface} है।")
        ents = [("person", person.surface), ("org", org.surface), ("date", date.surface), ("amount", amount.surface), ("phone", phone.surface)]
        result = checker.check(*build(text, ents, Marker(type="none"), gender=gender, digit_string=True))
        assert result.ok, (i, text, [(x.code, x.message) for x in result.errors])


def test_dictation_of_a_grouped_style_number_is_accepted_when_it_is_the_planned_entity(checker):
    """Grouped digit styles read '१२ ३४' as two-digit words, which are not digit names; the planned entity itself is the proof."""
    grouped = "बारह चौंतीस छप्पन अठहत्तर नब्बे"
    text = INTRO + f"मेरा फोन नंबर लिख लीजिए, {grouped}।"
    entities = [PERSON, ORG, ("phone", grouped)]
    spec, script = build(text, entities, Marker(type="dictation", span=grouped), digit_string=True)
    assert "phenomenon_dictation" not in codes(checker.check(spec.model_copy(update={"target": ExpectedEntity(cls="phone", surface=grouped)}), script))
    assert "phenomenon_dictation" in codes(checker.check(spec, script))  # without a planned target the digit-name rule still applies


def test_the_planned_verb_side_is_enforced(checker):
    spec, script = make("decisive_final_verb")
    planned = spec.model_copy(update={"verb_side": "a"})
    assert any("plan chose" in i.message for i in checker.check(planned, script).errors)
    assert checker.check(spec.model_copy(update={"verb_side": "b"}), script).ok
