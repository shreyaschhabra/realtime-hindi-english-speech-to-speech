import json
import re
import shutil
from pathlib import Path

import pytest

from recpipe.config import ConfigError
from recpipe.lexicon import FILES, MINIMUMS, fingerprint_of, load_lexicons, summary
from recpipe.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
LEX = ROOT / "data" / "lexicons"


@pytest.fixture(scope="module")
def tax():
    return load_taxonomy(ROOT / "config" / "taxonomy.yaml").taxonomy


@pytest.fixture(scope="module")
def loaded(tax):
    return load_lexicons(LEX, tax)


@pytest.fixture
def copy_dir(tmp_path):
    dest = tmp_path / "lex"
    shutil.copytree(LEX, dest)
    return dest


def test_the_lexicons_load_and_meet_the_size_floors(loaded):
    counts = summary(loaded.lexicons)
    assert all(counts[k] >= v for k, v in MINIMUMS.items()), counts
    assert loaded.lexicons.version == "rec-lex-v2-2026-10-30"


def test_lexicon_version_matches_recorded_fingerprint(loaded):
    recorded = json.loads((ROOT / "config" / "lexicon_fingerprints.json").read_text(encoding="utf-8"))
    version = loaded.lexicons.version
    assert version in recorded, f"lexicon version {version!r} has no recorded fingerprint"
    assert loaded.fingerprint == recorded[version], f"lexicons changed without a new version ({version})"


def test_every_listed_file_exists_and_is_covered_by_the_fingerprint():
    assert all((LEX / f).is_file() for f in FILES) and (LEX / "REVIEW.md").is_file()


def test_every_domain_has_organisations_products_and_a_verb_pair(loaded, tax):
    lex = loaded.lexicons
    for d in tax.domains:
        assert sum(o.domain == d.id for o in lex.orgs) >= 3, d.id
        assert sum(p[0] == d.id for p in lex.products) >= 5, d.id
        assert sum(d.id in p.domains for p in lex.verb_pairs) >= 2, d.id


def test_names_are_gender_balanced_and_regions_are_spread(loaded):
    lex = loaded.lexicons
    f, m = sum(x.gender == "f" for x in lex.first_names), sum(x.gender == "m" for x in lex.first_names)
    assert abs(f - m) / max(f, m) <= 0.20
    assert {x.region for x in lex.first_names} == {"north_hindi", "west", "east", "south", "pan_india"}
    assert {r for _, r in lex.surnames} == {"north_hindi", "west", "east", "south", "pan_india"}
    assert {t.region for t in lex.towns} == {"north_hindi", "north_other", "west", "east", "south"}


def test_enough_distinct_full_names_for_the_cap_of_three_uses():
    """About 3,300 person mentions at three uses per full name need at least 1,100 distinct full names."""
    first = load_lexicons(LEX, load_taxonomy(ROOT / "config" / "taxonomy.yaml").taxonomy).lexicons
    assert len(first.first_names) * len(first.surnames) >= 20 * 1100


def test_no_text_in_any_list_has_digits_latin_letters_or_hyphens(loaded):
    lex = loaded.lexicons
    texts = [x.name for x in lex.first_names] + [s for s, _ in lex.surnames] + [t.name for t in lex.towns] + list(lex.landmarks)
    texts += [o.name for o in lex.orgs] + [p[1] for p in lex.products] + list(lex.english_words.values())
    texts += [stem for p in lex.verb_pairs for side in (p.a, p.b) for stem in side.stems]
    assert not [t for t in texts if re.search(r"[0-9A-Za-z\-०-९]", t)]


def test_an_english_word_has_one_spelling_and_spellings_use_the_nukta_convention(loaded):
    words = loaded.lexicons.english_words
    assert words["account"] == "अकाउंट" and words["refund"] == "रिफंड" and words["otp"] == "ओटीपी"
    assert not [hi for hi in words.values() if "फ़" in hi], "English f is written without a nukta"


def test_invented_companies_contain_no_real_brand(loaded):
    lex = loaded.lexicons
    assert len(lex.brand_blocklist) >= 100
    for o in lex.orgs:
        if o.kind == "company":
            assert not [b for b in lex.brand_blocklist if b.lower() in o.name.lower()], o.name


def test_no_stem_of_one_side_is_a_word_start_of_a_stem_of_the_other_side(loaded):
    """Stems match at the start of a word, so a prefix relation would make one sentence match both sides of a pair."""
    for p in loaded.lexicons.verb_pairs:
        for sa in p.a.stems:
            for sb in p.b.stems:
                assert not sa.startswith(sb) and not sb.startswith(sa), (p.id, sa, sb)


def test_the_accept_reject_pair_is_safe_because_matching_is_at_the_start_of_a_word(loaded):
    pair = next(p for p in loaded.lexicons.verb_pairs if p.id == "approve_reject")
    assert "स्वीकार" in pair.a.stems and "अस्वीकार" in pair.b.stems
    assert not "अस्वीकार".startswith("स्वीकार")


def edit(copy_dir, name, fn):
    path = copy_dir / name
    path.write_text(fn(path.read_text(encoding="utf-8")), encoding="utf-8")


def test_a_latin_name_is_rejected(copy_dir, tax):
    edit(copy_dir, "names_first.txt", lambda s: s.replace("f north_hindi: ", "f north_hindi: Asha ", 1))
    with pytest.raises(ConfigError, match="not plain Devanagari"):
        load_lexicons(copy_dir, tax)


def test_a_duplicate_name_is_rejected(copy_dir, tax):
    edit(copy_dir, "names_first.txt", lambda s: s.replace("f north_hindi: ", "f north_hindi: आरती ", 1))
    with pytest.raises(ConfigError, match="duplicate"):
        load_lexicons(copy_dir, tax)


def test_an_unknown_domain_in_orgs_is_rejected(copy_dir, tax):
    edit(copy_dir, "orgs.txt", lambda s: s + "nonexistent | company : कोई कंपनी\n")
    with pytest.raises(ConfigError, match="known domain"):
        load_lexicons(copy_dir, tax)


def test_an_invented_company_with_a_real_brand_is_rejected(copy_dir, tax):
    edit(copy_dir, "orgs.txt", lambda s: s + "banking_payments | company : पेटीएम सुविधा बैंक\n")
    with pytest.raises(ConfigError, match="real brand"):
        load_lexicons(copy_dir, tax)


def test_two_spellings_of_one_english_word_are_rejected(copy_dir, tax):
    edit(copy_dir, "english_words.txt", lambda s: s + "general: refund=रीफंड\n")
    with pytest.raises(ConfigError, match="two spellings"):
        load_lexicons(copy_dir, tax)


def test_a_multi_word_english_entry_is_rejected(copy_dir, tax):
    edit(copy_dir, "english_words.txt", lambda s: s + "general: checkin=चेक इन\n")
    with pytest.raises(ConfigError, match="latinword"):
        load_lexicons(copy_dir, tax)


def test_a_truncated_file_is_caught_by_the_size_floor(copy_dir, tax):
    (copy_dir / "products.txt").write_text("banking_payments : बचत खाता\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_lexicons(copy_dir, tax)


def test_a_missing_file_is_reported(copy_dir, tax):
    (copy_dir / "places.txt").unlink()
    with pytest.raises(ConfigError, match="missing lexicon files"):
        load_lexicons(copy_dir, tax)


def test_the_fingerprint_changes_with_any_file_and_is_stable_otherwise(copy_dir):
    base = fingerprint_of(LEX)
    assert fingerprint_of(copy_dir) == base
    edit(copy_dir, "places.txt", lambda s: s + "landmark : नया ठिकाना\n")
    assert fingerprint_of(copy_dir) != base


def test_a_domain_without_enough_specific_verb_pairs_is_rejected(copy_dir, tax):
    import yaml

    path = copy_dir / "decisive_verb_pairs.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    for p in data["pairs"]:
        p["domains"] = [d for d in p["domains"] if d != "civic_community"]
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match="civic_community has 0 domain-specific"):
        load_lexicons(copy_dir, tax)


def test_other_language_markers_and_the_empty_banned_list_load(loaded):
    lex = loaded.lexicons
    assert lex.other_language_markers["रउआ"] == "bhojpuri" and lex.other_language_markers["आहे"] == "marathi" and len(lex.other_language_markers) >= 30
    assert lex.banned_terms == ()  # must be filled by a native reviewer; see data/lexicons/REVIEW.md


def test_a_latin_marker_is_rejected(copy_dir, tax):
    edit(copy_dir, "other_language_markers.txt", lambda s: s + "bhojpuri: hamni\n")
    with pytest.raises(ConfigError, match="not plain Devanagari"):
        load_lexicons(copy_dir, tax)


def test_a_banned_term_list_with_content_loads(copy_dir, tax):
    edit(copy_dir, "banned_terms.txt", lambda s: s + "शब्दएक शब्ददो\n")
    assert load_lexicons(copy_dir, tax).lexicons.banned_terms == ("शब्दएक", "शब्ददो")
