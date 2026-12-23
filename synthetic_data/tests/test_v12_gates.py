"""v12 gates: cases come from the 31 h review (case errors after वाला, a man saying मेरा पति)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "single_model"))
import v12_gates as G  # noqa: E402


def test_wala_before_postposition_rejected():
    for t in ["मैं सेक्टर वाला टावर में खड़ा हूँ।", "वो सुबह वाला इंटरव्यू के लिए आया।", "हमने मानसरोवर वाला फ़्लैट पर बात की।"]:
        assert G.case_agreement_issues(t), t


def test_correct_forms_pass():
    for t in ["मैं सेक्टर वाले टावर में खड़ा हूँ।", "कैब वाला गेट पर खड़ा है।", "नॉर्मल वाला गेहूँ का आटा चाहिए।",
              "मुझे नया वाला लेने के लिए जाना है।", "सुनो बेटा, कल आना।", "बेटे को साथ रखिए।", "पापा और बेटा का नाम लिखा है।"]:
        assert not G.case_agreement_issues(t), t


def test_masculine_a_noun_before_postposition():
    assert G.case_agreement_issues("आप छोटा भाई को मत बताइए।")
    assert G.case_agreement_issues("यह चचेरा भाई के सामने ठीक नहीं।")
    assert not G.case_agreement_issues("आप छोटे भाई को मत बताइए।")


def test_speaker_role():
    assert G.speaker_role_issues("मेरा पति बाहर है।", "male")
    assert not G.speaker_role_issues("मेरा पति बाहर है।", "female")
    assert G.speaker_role_issues("मेरी पत्नी घर पर है।", "female")
    assert not G.speaker_role_issues("मेरी पत्नी घर पर है।", "male")
    assert not G.speaker_role_issues("मेरा पति बाहर है।", None)



def test_possessive_gate():
    import v12_gates as G
    assert G.possessive_issues("आपकी डिपॉज़िट नंबर सात दो छह पर बात कीजिए।")
    assert not G.possessive_issues("आपका फ़ोन नंबर सात दो छह है।")


def test_condition_only_on_comparable_slot_types():
    import v9_features as F
    from sdg.models import SlotType
    allowed = F.condition_targets()
    for t in (SlotType.AMOUNT_INR, SlotType.COUNT_OR_ORDINAL, SlotType.PERCENTAGE, SlotType.QUANTITY_UNIT):
        assert t in allowed
    for t in (SlotType.DATE, SlotType.TIME, SlotType.REFERENCE_ID, SlotType.PHONE_NUMBER, SlotType.OTP_CODE, SlotType.PIN_CODE):
        assert t not in allowed
        assert F.condition_target_issue(t)


def test_qty_unit_gate():
    assert G.qty_unit_issues("मेरा पुराना पावर बयालीस पीस है")
    assert not G.qty_unit_issues("दो पीस भेज दीजिए")


def test_condition_not_on_date_or_time(monkeypatch):
    import v9_features as F
    from sdg.models import SlotType
    monkeypatch.setenv("SDG_COND_NO_DATETIME", "1")
    assert not F.condition_targets() & F.DATETIME_TARGETS
    assert SlotType.AMOUNT_INR in F.condition_targets()
    assert F.condition_target_issue(SlotType.DATE)
