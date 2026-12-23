"""General prompt-contract checks, using constructed examples rather than run outputs."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/single_model"))
import bplus_checks as B
import bplus_run as R
import md_reply as M
from sdg.models import AnnotatedTranscript
from sdg.prompts import ReplyError


def transcript(text):
    obj = M.md_object("## Clip\n" + text)
    obj.pop("plan")
    return AnnotatedTranscript.model_validate({**obj, "speaker_gender_used": "female", "mode_used": "straight"})


def checks(text, slots=(), kind="none", band=None):
    return B.run_checks(transcript("<breath> " + text), list(slots), 30, 1, kind, None, general_contract=True, band=band)


def row(results, name):
    return next(r for r in results if r["name"] == name)


@pytest.mark.parametrize("text", ["अरे, सुनिए, वैसे मैं कल आऊँगी।", "नीलिमा ने कहा कि वह आएँगे।"])
def test_v17_does_not_execute_lexical_grammar_guesses(text, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("sample-tuned heuristic was executed")
    monkeypatch.setattr(B.F, "address_issues", forbidden)
    monkeypatch.setattr(B.V12, "case_agreement_issues", forbidden)
    monkeypatch.setattr(B, "flags", forbidden)
    result = checks(text)
    assert row(result, "manual_review")["status"] == "flag"
    assert not any(r["status"] == "fail" for r in result)


@pytest.mark.parametrize("text", ["मैं call करूँगी।", "मैं 三 दिन रहूँगी।", "मैं ३ दिन रहूँगी।", "मैं पूछूँगी: आप आएँगे?"])
def test_general_character_and_punctuation_contract(text):
    assert row(checks(text), "level1_format")["status"] == "fail"


def test_marked_surface_cannot_hide_behind_correct_words_elsewhere():
    result = checks("{amount_inr_1|तीन सौ रुपये} दिए, दो सौ रुपये नहीं।",
                    [{"slot_id": "amount_inr_1", "type": "amount_inr", "surface": "दो सौ रुपये"}])
    assert row(result, "entity_surfaces")["status"] == "fail"


def test_exact_entity_repetition_is_not_capped():
    text = "{place_1|नई जगह} जाऊँगी।\n{place_1|नई जगह} देखूँगी।\n{place_1|नई जगह} अच्छी है।"
    result = checks(text, [{"slot_id": "place_1", "type": "place", "surface": "नई जगह"}])
    assert not any(r["status"] == "fail" for r in result)


def test_refusal_meaning_is_manual_not_a_keyword_test(monkeypatch):
    monkeypatch.setattr(B.H, "act_cues", lambda *a: pytest.fail("keyword check executed"))
    result = checks("यह प्रस्ताव स्वीकार करना मेरे लिए संभव कहाँ है?", kind="refusal_confirmation")
    assert row(result, "hard_case_structure")["status"] == "pass"
    assert row(result, "manual_review")["status"] == "flag"


def test_condition_target_must_be_in_the_antecedent():
    with pytest.raises(ValueError, match="target_slot_id must appear"):
        checks("(if: amount_inr_1 | पैसे आएँ | तो {amount_inr_1|दो सौ रुपये} दूँगी)।",
               [{"slot_id": "amount_inr_1", "type": "amount_inr", "surface": "दो सौ रुपये"}], "condition")


def test_strict_count_is_part_of_the_v17_policy():
    result = checks("[filled_pause: अं] मैं [discourse_filler: मतलब] कल आऊँगी।", band={
        "min_count": 1, "max_count": 1, "allowed": ["filled_pause", "discourse_filler"]})
    assert row(result, "disfluency_budget")["status"] == "fail"


REPLY = """## Plan
goal: ask for the file
moment: at the counter
## Entities
none
## Draft
फ़ाइल चाहिए।
## Check
naturalness: no issue found
continuity: no issue found
consistency: no issue found
compliance: no issue found
## Clip
फ़ाइल चाहिए।
"""


LENGTH_REPLY = REPLY.replace(
    "naturalness: no issue found\ncontinuity: no issue found\nconsistency: no issue found\ncompliance: no issue found",
    "continuity: no issue found\nconsistency: no issue found\ncompliance: no issue found\nlength: 2 = 2; allowed 1 to 4; within range",
)


def test_v17_requires_the_current_reply_sections():
    assert M.md_object(REPLY, strict_contract=True)["sentences"]
    assert M.md_object(LENGTH_REPLY, strict_contract=True)["sentences"]
    mixed = LENGTH_REPLY.replace("## Check\n", "## Check\nnaturalness: no issue found\n")
    assert M.md_object(mixed, strict_contract=True)["sentences"]
    for bad in [REPLY.replace("## Check", "## Score"), REPLY.replace("## Check", "## Draft"),
                REPLY.replace("moment: at the counter", ""), "```markdown\n" + REPLY + "```",
                REPLY.replace("continuity: no issue found", "")]:
        with pytest.raises(ReplyError):
            M.md_object(bad, strict_contract=True)
    assert M.md_object("## Clip\nफ़ाइल चाहिए।")["sentences"]  # legacy behavior retained


def test_runner_skips_v17_tense_and_unit_regexes(monkeypatch):
    monkeypatch.setattr(R.C11, "run", lambda *a: pytest.fail("legacy semantic checks executed"))
    run = R.Run.__new__(R.Run)
    run.template = "writer_single_v17.md"
    assert run.consistency_checks(None, None, None, None, None) == []


@pytest.mark.parametrize("text", ["<sigh><breath> फ़ाइल चाहिए।", "[filled_pause: अं][discourse_filler: मतलब] फ़ाइल चाहिए।",
                                 "मैं [repetition: कल] आऊँगी।"])
def test_annotation_relationships_are_generic(text):
    assert B.annotation_structure_issues(transcript(text))


@pytest.mark.parametrize("word", ["मैं", "वह", "अभी"])
def test_repetition_accepts_any_matching_word(word):
    assert B.annotation_structure_issues(transcript(f"{word} [repetition: {word}] आएँगे।")) == []
