"""Unit checks for scripts/single_model/v9_features.py (offline)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "single_model"))
import v9_features as F  # noqa: E402


def test_switches_default_on_and_off(monkeypatch):
    assert F.on("CODE_VALUES")
    monkeypatch.setenv("SDG_CODE_VALUES", "0")
    assert not F.on("CODE_VALUES")
    monkeypatch.delenv("SDG_CODE_VALUES")
    monkeypatch.setenv("SDG_V9", "0")
    assert not any(F.switch_state().values())


def test_pronoun_split():
    assert F.pronoun_split_issues("मैं मैं ने चार टिकट लिए।")
    assert F.pronoun_split_issues("मैं को नहीं पता।")
    assert not F.pronoun_split_issues("मैं मैंने चार टिकट लिए।")
    assert not F.pronoun_split_issues("मैं तो वहीं था। आप पर भरोसा है।")


def test_address():
    assert F.address_issues("आप सब सुनो, बस आ गई।")
    assert F.address_issues("तुम्हारी गली में आप काम समेट लीजिए।")
    assert not F.address_issues("आप दो पार्सल एक साथ ले लीजिए।")  # दो is two, not an imperative
    assert not F.address_issues("तू बता अब क्या करना है।")


def test_listener_gender():
    assert F.listener_gender_issues("आप हमें ढूँढ नहीं पाईं।", "male")
    assert not F.listener_gender_issues("आप हमें ढूँढ नहीं पाईं।", "female")
    assert not F.listener_gender_issues("आप नहीं करें।", "male")
    assert not F.listener_gender_issues("आपकी माँ आईं।", "male")


def test_magnitude():
    assert F.magnitude_range("the day thali price, a few tens of rupees") == (20, 90)
    assert F.magnitude_range("the premium price, a few hundreds of rupees") == (200, 500)
    assert F.magnitude_range("the loan, in lakhs of rupees") == (100000, 999999)
    assert F.magnitude_range("the land price, tens of lakhs") == (1000000, 9999999)
    assert F.magnitude_range("the higher night price, a little above the day price") is None
    assert F.relation("the higher night price, a little above the day price") == (1.04, 1.2)


def test_english_words():
    assert F.en_dev(250000) == "टू लाख फिफ्टी थाउज़ेंड"
    assert F.en_gloss(3575) == "three thousand five hundred seventy five"
