from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/single_model"))
from grammar_nlp import agreement_findings, GrammarAnalyzer


@pytest.mark.parametrize("adjective,noun", [("X", "Y"), ("अनजानविशेषण", "अनजानसंज्ञा")])
def test_modifier_check_uses_features_not_vocabulary(adjective, noun):
    words = [{"id": 1, "text": adjective, "upos": "ADJ", "head": 2, "deprel": "amod",
              "feats": "Gender=Masc|Number=Sing|Case=Nom"},
             {"id": 2, "text": noun, "upos": "NOUN", "head": 0, "deprel": "root",
              "feats": "Gender=Fem|Number=Sing|Case=Nom"}]
    assert agreement_findings(words)[0]["feature"] == "Gender"
    words[0]["feats"] = "Gender=Fem|Number=Sing|Case=Nom"
    assert agreement_findings(words) == []
    words[0]["feats"] = ""
    assert agreement_findings(words) == []


def test_first_person_rule_abstains_on_ergative_and_plural_subjects():
    subject = {"id": 1, "text": "X", "upos": "PRON", "head": 2, "deprel": "nsubj",
               "feats": "Case=Nom|Number=Sing|Person=1"}
    predicate = {"id": 2, "text": "Y", "upos": "VERB", "head": 0, "deprel": "root", "feats": "Gender=Masc"}
    assert agreement_findings([subject, predicate], "female")
    for feats in ["Case=Erg|Number=Sing|Person=1", "Case=Nom|Number=Plur|Person=1", "Person=1"]:
        assert agreement_findings([{**subject, "feats": feats}, predicate], "female") == []


def test_missing_model_does_not_claim_grammar_pass(tmp_path):
    result = GrammarAnalyzer(tmp_path)("पाठ")
    assert result["available"] is False
