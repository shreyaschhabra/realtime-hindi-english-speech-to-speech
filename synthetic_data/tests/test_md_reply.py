"""v13 markdown reply parser: marks -> the same segment dicts the JSON reply gave, and the real schema accepts them."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "single_model"))
import md_reply as M  # noqa: E402
from sdg.models import AnnotatedTranscript  # noqa: E402
from sdg.prompts import ReplyError  # noqa: E402

BASIC = """## Plan
goal: get the officer to stop the debit
moment: at the counter

## Entities
E2 | C3
E5 | गुप्ता मेडिकल स्टोर | Gupta Medical Store | male

## Clip
जी, [filled_pause: अं] {amount_inr_1|पाँच सौ रुपये} कट गए।
मैं [repetition: मैं] कल आऊँगा।
<short pause> आपको मिले?
"""


def kinds(sentence):
    return [s["kind"] for s in sentence["segments"]]


def test_basic_reply():
    obj = M.md_object(BASIC)
    assert obj["plan"]["goal"].startswith("get the officer")
    assert obj["plan"]["entities"] == [
        {"ref": "E2", "catalog_id": "C3"},
        {"ref": "E5", "created_surface": "गुप्ता मेडिकल स्टोर", "created_value": "Gupta Medical Store", "person_gender": "male"}]
    s = obj["sentences"]
    assert len(s) == 3
    assert kinds(s[0]) == ["text", "disfluency", "entity", "text"]
    assert s[0]["segments"][2] == {"kind": "entity", "slot_id": "amount_inr_1", "t": "पाँच सौ रुपये"}
    assert s[1]["segments"][1] == {"kind": "disfluency", "type": "repetition", "t": "मैं"}
    assert kinds(s[2]) == ["delivery", "text"]
    assert s[2]["segments"][0]["tag"] == "<short pause>"


def test_hard_parts():
    obj = M.md_object("""## Clip
तारीख (repair: {date_1|दस तारीख} | मतलब | {date_1|पंद्रह तारीख}) की थी।
(not: amount_inr_1 | {amount_inr_1|दो हज़ार रुपये} नहीं कटे हैं)।
(if: amount_inr_1 | अगर {amount_inr_1|दो हज़ार रुपये} से ऊपर हो | तो मैं मना कर दूँगा)।
""")
    rep = obj["sentences"][0]["segments"][1]
    assert rep["kind"] == "repair" and rep["edit"] == "मतलब"
    assert rep["reparandum"][0]["variant"] == "wrong" and rep["repair"][0]["variant"] == "correct"
    neg = obj["sentences"][1]["segments"][0]
    assert neg["kind"] == "negation" and neg["polarity"] == "negated" and neg["object_slot_id"] == "amount_inr_1"
    cond = obj["sentences"][2]["segments"][0]
    assert cond["kind"] == "condition" and cond["relation"] == "if_then" and cond["target_slot_id"] == "amount_inr_1"
    assert [s["kind"] for s in cond["consequent"]] == ["text"]


def test_dash_edit_is_none():
    obj = M.md_object("## Clip\n(repair: {date_1|दस} | - | {date_1|पंद्रह})।\n")
    assert obj["sentences"][0]["segments"][0]["edit"] is None


def test_result_is_valid_schema():
    obj = M.md_object(BASIC)
    obj["speaker_gender_used"] = "male"
    obj["mode_used"] = "straight"
    obj.pop("plan")
    # delivery tags are normalised by the pipeline before validation, so leave them out of this schema check
    for s in obj["sentences"]:
        s["segments"] = [x for x in s["segments"] if x["kind"] != "delivery"]
    obj["sentences"] = [s for s in obj["sentences"] if s["segments"]]
    AnnotatedTranscript.model_validate(obj)


def test_fenced_reply_and_bullets():
    obj = M.md_object("```markdown\n## Clip\n- पहली बात।\n2. दूसरी बात?\n```")
    assert [s["segments"][0]["t"] for s in obj["sentences"]] == ["पहली बात।", "दूसरी बात?"]


@pytest.mark.parametrize("bad", ["", "no headings at all", "## Clip\n\n", "## Clip\n[stammer: क]।",
                                 "## Clip\n(repair: a | b)।", "## Entities\nfoo | bar\n## Clip\nठीक है।"])
def test_bad_replies_raise(bad):
    with pytest.raises(ReplyError):
        M.md_object(bad)


def _placeholders(name):
    import re
    return set(re.findall(r"\$\{[a-z_0-9]+\}", (Path(__file__).resolve().parents[1] / "config" / "prompts" / name).read_text(encoding="utf-8")))


V14 = """## Plan
goal: g
moment: m

## Entities
none

## Draft
पहली बात।
दूसरी बात।

## Score
MUST: facts 12/12
total: 87

## Clip
{amount_inr_1|पाँच सौ रुपये} की बात है।
"""


def test_v14_draft_and_score_are_skipped_and_total_is_read():
    obj = M.md_object(V14)
    assert [s["segments"][0]["kind"] for s in obj["sentences"]] == ["entity"]
    assert obj["plan"]["self_score"] == 87 and obj["plan"]["entities"] == []


def test_unknown_entity_marks_become_plain_words():
    obj = M.md_object("## Clip\nजी, {phone_number_1|नौ आठ सात} पर {amount_inr_1|पाँच सौ रुपये} (repair: {media_entity_1|यू ट्यूब} | नहीं | {amount_inr_1|टीवी}) आया।\n")
    notes = M.demote_unknown_entities(obj, {"amount_inr_1"})
    assert len(notes) == 2 and "phone_number_1" in notes[0] and "media_entity_1" in notes[1]
    segs = obj["sentences"][0]["segments"]
    assert segs[1] == {"kind": "text", "t": "नौ आठ सात"}
    assert segs[3]["kind"] == "entity" and segs[3]["slot_id"] == "amount_inr_1"
    assert segs[4]["reparandum"][0] == {"kind": "text", "t": "यू ट्यूब"}


def test_word_count_issue_window():
    import bplus_checks as B
    text = " ".join(["शब्द"] * 77)
    assert "too long" in B.word_count_issue(text, 62, 0.10, 0.10)
    assert B.word_count_issue(" ".join(["शब्द"] * 62), 62, 0.10, 0.10) == ""


def test_v17_check_does_not_leak_into_entities_or_transcript():
    obj = M.md_object("""## Plan
goal: ask for a refund
moment: after the debit
## Entities
E2 | रीना | Reena | female
## Draft
पहली बात।
## Check
naturalness: replace a stiff phrase
continuity: no issue found
consistency: clarify who paid
compliance: keep the required counts
## Clip
{person_name_1|रीना} ने पैसे दिए।
""")
    assert obj["plan"]["entities"] == [{"ref": "E2", "created_surface": "रीना", "created_value": "Reena", "person_gender": "female"}]
    assert len(obj["sentences"]) == 1
    assert obj["sentences"][0]["segments"][0]["slot_id"] == "person_name_1"
    assert "self_score" not in obj["plan"]
