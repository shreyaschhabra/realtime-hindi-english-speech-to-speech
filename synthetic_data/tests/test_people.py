"""PeopleTagger: gender tags of scenario people from role words, with overrides and pronoun hints."""

from pathlib import Path

import pytest

from sdg.cards import ScenarioBank
from sdg.cli import main
from sdg.models import AgeBand, Gender, RoleGender, ScenarioCard
from sdg.people import AGE_FILE, OVERRIDES_FILE, WORDS_FILE, PeopleError, PeopleTagger

REPO = Path(__file__).resolve().parents[1]
RESOURCES = REPO / "data" / "resources"


@pytest.fixture(scope="module")
def tagger() -> PeopleTagger:
    return PeopleTagger.from_directory(RESOURCES)


@pytest.fixture(scope="module")
def cards() -> tuple[ScenarioCard, ...]:
    return ScenarioBank(REPO / "data" / "scenarios" / "v1", "scen-v1").load()


def card(*people: tuple[str, str], sid: str = "social_family-001") -> ScenarioCard:
    return ScenarioCard(
        scenario_id=sid, domain=sid.rsplit("-", 1)[0], title="t", setting="s", scenario="story",
        people=[{"role": r, "description": d} for r, d in people],
        entities=[{"type": "amount_inr", "description": "the amount"}])


@pytest.mark.parametrize("role,gender", [
    ("father", RoleGender.MALE), ("elder_brother", RoleGender.MALE), ("woman_customer", RoleGender.FEMALE),
    ("groom_mother", RoleGender.FEMALE),  # the head (last word) decides
    ("elder_sons_wife", RoleGender.FEMALE), ("boy_aunt", RoleGender.FEMALE),  # head beats a modifier
    ("wife_lawyer", RoleGender.NEUTRAL),  # her lawyer: a head word that is not last does not count
    ("fathers_cousin", RoleGender.NEUTRAL), ("member_with_daughter", RoleGender.NEUTRAL),
    ("son's teacher", RoleGender.NEUTRAL), ("father of the bride", RoleGender.MALE),
    ("brother-in-law", RoleGender.MALE), ("sister_in_law", RoleGender.FEMALE), ("son_abroad", RoleGender.MALE),
    ("manager", RoleGender.NEUTRAL), ("salesperson", RoleGender.NEUTRAL), ("mason", RoleGender.NEUTRAL),
    ("Widow Pensioner", RoleGender.FEMALE), ("man_woman", RoleGender.NEUTRAL),  # mixed modifiers
])
def test_role_words_decide_gender(tagger, role, gender):
    tag = tagger.tag_role(role)
    assert tag.gender is gender
    assert (tag.basis == "role_word") == (gender is not RoleGender.NEUTRAL)


def test_pronouns_are_hints_never_tags(tagger):
    tag = tagger.tag_role("shopkeeper", "sold his son a phone")
    assert tag.gender is RoleGender.NEUTRAL and tag.pronoun_hint == "male"
    assert tagger.tag_role("clerk", "he says she signed").pronoun_hint == "mixed"
    assert tagger.tag_role("clerk", "stamps the form").pronoun_hint is None
    c = card(("shopkeeper", "sold his son a phone"), ("mother", "says he lied"), ("wife", "wants her money"))
    warnings = tagger.warnings(c)
    assert len(warnings) == 2 and "'shopkeeper' is neutral" in warnings[0] and "'mother' is female" in warnings[1]


def test_roles_for_gender(tagger):
    c = card(("father", "x"), ("mother", "y"), ("clerk", "z"))
    assert tagger.roles_for(c, Gender.FEMALE) == ("mother", "clerk")
    assert tagger.roles_for(c, Gender.MALE) == ("father", "clerk")
    assert tagger.roles_for(card(("father", "x"), ("son", "y")), Gender.FEMALE) == ()


def write_resources(tmp_path, overrides: str) -> Path:
    d = tmp_path / "res"
    d.mkdir()
    (d / WORDS_FILE).write_bytes((RESOURCES / WORDS_FILE).read_bytes())
    (d / AGE_FILE).write_bytes((RESOURCES / AGE_FILE).read_bytes())
    (d / OVERRIDES_FILE).write_text(f"version: test\noverrides:\n{overrides}", encoding="utf-8")
    return d


def test_overrides_win_and_are_checked(tmp_path, tagger):
    d = write_resources(tmp_path, "  social_family-001:\n    clerk: female\n    father: neutral\n")
    t = PeopleTagger.from_directory(d)
    c = card(("father", "x"), ("clerk", "z"))
    tags = {x.role: x for x in t.tag(c)}
    assert tags["clerk"].gender is RoleGender.FEMALE and tags["clerk"].basis == "override"
    assert tags["father"].gender is RoleGender.NEUTRAL and tags["father"].words == ()
    assert t.fingerprint != tagger.fingerprint
    t.check_overrides((c,))
    with pytest.raises(PeopleError, match="unknown roles"):
        t.check_overrides((card(("father", "x")),))
    with pytest.raises(PeopleError, match="unknown scenario"):
        t.check_overrides((card(("father", "x"), ("clerk", "z"), sid="telecom-001"),))


def test_malformed_resources_are_errors(tmp_path):
    d = write_resources(tmp_path, "  social_family-001: {clerk: other}\n")
    with pytest.raises(PeopleError, match="cannot load"):
        PeopleTagger.from_directory(d)
    words = (d / WORDS_FILE).read_text(encoding="utf-8").replace("female: [woman,", "female: [man, woman,")
    (d / WORDS_FILE).write_text(words, encoding="utf-8")
    (d / OVERRIDES_FILE).write_text("version: t\noverrides: {}\n", encoding="utf-8")
    with pytest.raises(PeopleError, match="both genders"):
        PeopleTagger.from_directory(d)


def test_real_bank(tagger, cards):
    tagger.check_overrides(cards)
    tags = [t for c in cards for t in tagger.tag(c)]
    assert len(tags) == 4275
    gendered = [t for t in tags if t.gender is not RoleGender.NEUTRAL]
    assert 1100 < len(gendered) < 1350  # ~28 %: father, son, mother, wife ... (ARCHITECTURE.md §7)
    one_gender = sorted((c.scenario_id, g.value) for c in cards for g in Gender if not tagger.roles_for(c, g))
    assert one_gender == [("social_family-016", "female"), ("social_family-045", "female")]
    assert tagger.tag(next(c for c in cards if c.scenario_id == "legal_documents-025"))  # override applies


def test_cli_people(capsys, config_dir):
    assert main(["--config-dir", str(config_dir), "scenarios", "people", "--warnings"]) == 0
    out = capsys.readouterr().out
    assert "social_family-016: no person fits a female speaker" in out
    assert "people=4657" in out and "fingerprint=" in out  # scen-v3: 1029 cards after the 2026-11-06 refresh (4,110 people in the 883 of scen-v2)


@pytest.mark.parametrize("role,bands", [
    ("grandmother", {"age_51_plus"}), ("elderly_mother", {"age_51_plus"}), ("young_mother", {"age_18_30"}),
    ("mother", {"age_31_50", "age_51_plus"}), ("student", {"age_18_30"}), ("retired_teacher", {"age_51_plus"}),
    ("family_elder", {"age_51_plus"}), ("senior_citizen", {"age_51_plus"}), ("grandson", {"age_18_30"}),
    ("senior_engineer", {"age_18_30", "age_31_50", "age_51_plus"}),  # rank, not age
    ("elder_son", {"age_18_30", "age_31_50", "age_51_plus"}),  # birth order, not age
    ("clerk", {"age_18_30", "age_31_50", "age_51_plus"}),
    ("neighbour_child", set()), ("boy", set()), ("teenage_boy", set()),  # minors never speak
    ("childs_father", {"age_31_50", "age_51_plus"}), ("baby_mother", {"age_31_50", "age_51_plus"}),
])
def test_age_bands_of_roles(tagger, role, bands):
    assert {b.value for b in tagger.age_bands(role)} == bands


def test_roles_for_gender_and_age(tagger):
    c = card(("grandfather", "x"), ("student", "y"), sid="social_family-001")
    assert tagger.roles_for(c, Gender.MALE, AgeBand.SENIOR) == ("grandfather",)
    assert tagger.roles_for(c, Gender.FEMALE, AgeBand.SENIOR) == ()  # the only elder is a man
    assert tagger.roles_for(c, Gender.FEMALE, AgeBand.YOUNG) == ("student",)
    assert tagger.roles_for(c, None, AgeBand.ADULT) == ()


def test_age_override_wins(tmp_path):
    d = write_resources(tmp_path, " {}\n")
    age = (d / AGE_FILE).read_text(encoding="utf-8").replace("overrides: {}", "overrides:\n  social_family-001:\n    mother: [age_18_30]")
    (d / AGE_FILE).write_text(age, encoding="utf-8")
    t = PeopleTagger.from_directory(d)
    assert t.age_bands("mother", "social_family-001") == {AgeBand.YOUNG}
    assert t.age_bands("mother", "telecom-001") == {AgeBand.ADULT, AgeBand.SENIOR}


def test_real_bank_age_fit(tagger, cards):
    """Counts the scenarios that cannot voice an age band, so a change to the word list shows up here."""
    no_age = sorted((c.scenario_id, a.value) for c in cards for a in AgeBand if not tagger.roles_for(c, None, a))
    assert len(no_age) <= 2, no_age
    assert all(any(tagger.age_bands(p.role, c.scenario_id) for p in c.people) for c in cards)  # someone can speak
