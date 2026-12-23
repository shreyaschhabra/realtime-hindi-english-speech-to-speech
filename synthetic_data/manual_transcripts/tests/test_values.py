import math
import re
from collections import Counter
from pathlib import Path

import pytest

from recpipe.config import load_config
from recpipe.lexicon import load_lexicons
from recpipe.spelling import DigitStyle, verhoeff_valid
from recpipe.taxonomy import load_taxonomy
from recpipe.values import FIRST_NAME_USE_MAX, HELPLINES, SUBFORMS, ValueDrawError, ValueFactory, _patterned

ROOT = Path(__file__).resolve().parents[1]
DEVANAGARI = re.compile(r"^[ऀ-ॿ ]+$")


@pytest.fixture(scope="module")
def world():
    cfg = load_config(ROOT / "tests" / "fixtures" / "pipeline_5clip.yaml").pipeline
    tax = load_taxonomy(ROOT / "config" / "taxonomy.yaml").taxonomy
    lex = load_lexicons(ROOT / "data" / "lexicons", tax).lexicons
    return cfg, tax, lex


@pytest.fixture
def factory(world):
    return ValueFactory(*world)


def test_every_class_and_subform_draws_plain_devanagari_without_digits(world):
    for cls, subforms in SUBFORMS.items():
        for sub in subforms:
            factory = ValueFactory(*world)  # a fresh ledger, so the OTP and PIN share cap does not apply to this test
            for i in range(25):
                v = factory.draw(cls, sub, key=f"{cls}{sub}{i}", domain="banking_payments", gender="female", kind=None) if cls != "date" or sub == "absolute" else factory.draw(cls, sub, key=f"{cls}{sub}{i}")
                assert DEVANAGARI.match(v.surface), (cls, sub, v.surface)
                assert not re.search(r"[0-9०-९]", v.surface)
                assert (v.cls, v.subform) == (cls, sub) and v.canonical


def test_draws_are_deterministic_and_depend_on_the_key_and_seed(world):
    a = ValueFactory(*world).draw("phone", "mobile_10_digit", key="k1")
    b = ValueFactory(*world).draw("phone", "mobile_10_digit", key="k1")
    c = ValueFactory(*world).draw("phone", "mobile_10_digit", key="k2")
    d = ValueFactory(*world, seed="another").draw("phone", "mobile_10_digit", key="k1")
    assert a == b and a.canonical != c.canonical and a.canonical != d.canonical


def test_unknown_class_or_subform_is_refused(factory):
    with pytest.raises(ValueDrawError):
        factory.draw("colour", "red", key="x")
    with pytest.raises(ValueDrawError):
        factory.draw("phone", "landline", key="x")


# ---------------------------------------------------------------- phone and ids
def test_phones_are_ten_digits_start_6_to_9_and_look_unpatterned(factory):
    for i in range(500):
        v = factory.draw("phone", "mobile_10_digit", key=f"p{i}")
        assert len(v.canonical) == 10 and v.canonical[0] in "6789" and not _patterned(v.canonical) and v.canonical not in HELPLINES


def test_no_digit_or_id_string_is_ever_issued_twice(factory):
    seen = set()
    for i in range(1500):
        for cls, sub in (("phone", "mobile_10_digit"), ("account_id", "bank_account"), ("account_id", "reference"), ("account_id", "ticket"), ("account_id", "vehicle")):
            v = factory.draw(cls, sub, key=f"{sub}{i}")
            assert v.canonical not in seen
            seen.add(v.canonical)


def test_the_ledger_refuses_a_repeated_digit_string(world):
    f = ValueFactory(*world)
    v = f.draw("phone", "mobile_10_digit", key="a")
    assert not f.ledger.allows(v)


def test_aadhaar_like_numbers_fail_the_verhoeff_check_and_never_start_with_0_or_1(factory):
    for i in range(300):
        v = factory.draw("account_id", "aadhaar_like", key=f"a{i}")
        assert len(v.canonical) == 12 and v.canonical[0] in "23456789" and not verhoeff_valid(v.canonical)


@pytest.mark.parametrize("sub,pattern", [("vehicle", r"^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$"), ("pan_like", r"^[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]$"),
                                          ("ifsc_like", r"^[A-Z]{4}0\d{6}$"), ("order", r"^[A-Z]{2}\d{8}$"), ("policy", r"^[A-Z]{2}\d{8}$"),
                                          ("pnr", r"^[1-8]\d{9}$"), ("ticket", r"^\d{8}$")])
def test_id_formats(factory, sub, pattern):
    for i in range(100):
        assert re.match(pattern, factory.draw("account_id", sub, key=f"{sub}{i}").canonical)


def test_ifsc_like_codes_never_use_a_real_bank_prefix(factory):
    from recpipe.values import REAL_IFSC_PREFIXES

    assert all(factory.draw("account_id", "ifsc_like", key=f"i{i}").canonical[:4] not in REAL_IFSC_PREFIXES for i in range(200))


def test_otp_and_pin_codes_avoid_helplines_years_and_patterns(factory):
    for i in range(300):
        for sub in ("otp", "pin"):
            for _ in range(40):  # other entities keep the OTP and PIN share under its cap
                factory.draw("amount", "rupees", key=f"x{sub}{i}{_}")
            v = factory.draw("account_id", sub, key=f"{sub}{i}")
            assert v.canonical not in HELPLINES and not _patterned(v.canonical) and len(v.canonical) in (4, 6)
            if len(v.canonical) == 4:
                assert not 1900 <= int(v.canonical) <= 2099


def test_digit_strings_respect_the_reader_limit_and_each_digit_style(factory, world):
    cfg, _, _ = world
    for style in DigitStyle:
        v = factory.draw("account_id", "bank_account", key=f"s-{style.value}", digit_style=style.value)
        assert int(v.attrs["digits"]) <= cfg.reader_text.max_digit_string_length and DEVANAGARI.match(v.surface)
    hindi = factory.draw("phone", "mobile_10_digit", key="h", digit_style="hindi_names")
    english = factory.draw("phone", "mobile_10_digit", key="e", digit_style="english_names")
    assert len(hindi.surface.split()) == 10 and len(english.surface.split()) == 10 and hindi.surface != english.surface


def test_letters_in_ids_are_read_as_english_letter_names(factory):
    v = factory.draw("account_id", "vehicle", key="veh")
    assert len(v.surface.split()) >= 6 and v.surface.split()[0] in "ए बी सी डी ई एफ जी एच आई जे के एल एम एन ओ पी क्यू आर एस टी यू वी डब्ल्यू एक्स वाई ज़ेड".split()


# ---------------------------------------------------------------- amounts and numbers
def test_amount_magnitudes_follow_their_weights_and_always_carry_a_unit(world):
    f = ValueFactory(*world)
    mags = Counter()
    for i in range(3000):
        v = f.draw("amount", "rupees", key=f"m{i}")
        mags[v.attrs["magnitude"]] += 1
        assert v.surface.endswith("रुपये") or v.surface.endswith("रुपया")
    for k, w in {"small": 0.20, "medium": 0.55, "large": 0.22, "huge": 0.03}.items():
        assert abs(mags[k] / 3000 - w) < 0.04, (k, mags)


def test_forced_amount_magnitudes_stay_in_range(factory):
    for kind, low, high in (("small", 5, 999), ("medium", 1000, 99_999), ("large", 100_000, 2_599_999), ("huge", 10_000_000, 199_999_999)):
        for i in range(60):
            n = int(factory.draw("amount", "rupees", key=f"{kind}{i}", kind=kind).canonical)
            assert low <= n <= high, (kind, n)


def test_amounts_use_colloquial_and_hundreds_based_forms_sometimes(world):
    f = ValueFactory(*world)
    styles = Counter(f.draw("amount", "rupees", key=f"s{i}").attrs["style"] for i in range(1500))
    assert styles["standard"] > 500 and styles["colloquial"] > 50 and styles["sau_based"] > 8  # hundreds-based needs 1,100 to 9,999


def test_numbers_counts_quantities_percentages_and_ordinals(factory):
    for i in range(80):
        count = factory.draw("number", "count", key=f"c{i}")
        assert 1 <= int(count.canonical) <= 30
        assert (count.surface.startswith("एक ")) == (count.canonical == "1")
        q = factory.draw("number", "quantity_unit", key=f"q{i}")
        assert q.attrs["unit"] in q.surface
        p = factory.draw("number", "percentage", key=f"p{i}")
        assert p.surface.endswith("प्रतिशत")
        assert factory.draw("number", "ordinal", key=f"o{i}").surface in ("पहली बार", "दूसरी बार", "तीसरी बार", "चौथी बार", "पहली किस्त", "दूसरी किस्त", "तीसरी किस्त", "छठी तारीख", "पाँचवीं तारीख", "दसवीं तारीख")


def test_quarter_percentages_use_the_hindi_forms(factory):
    seen = {factory.draw("number", "percentage", key=f"pp{i}").surface for i in range(400)}
    assert "साढ़े सात प्रतिशत" in seen and "ढाई प्रतिशत" in seen and "आधा प्रतिशत" in seen and "डेढ़ प्रतिशत" in seen


# ---------------------------------------------------------------- dates and times
def test_date_kinds_all_appear_and_absolute_dates_are_valid(world):
    f = ValueFactory(*world)
    kinds = Counter()
    for i in range(800):
        v = f.draw("date", "relative", key=f"d{i}")
        assert v.subform == "relative"
        kinds[v.attrs["kind"]] += 1
    assert set(kinds) == {"relative_day", "relative_weekday", "weekday_of_week", "day_of_month"}
    for i in range(300):
        v = f.draw("date", "absolute", key=f"a{i}")
        month, day = (int(x) for x in v.canonical.split("-"))
        assert 1 <= day <= (28 if month == 2 else 30 if month in (4, 6, 9, 11) else 31)


def test_time_forms(factory):
    for sub in ("clock", "relative", "duration", "deadline"):
        for i in range(60):
            v = factory.draw("time", sub, key=f"{sub}{i}")
            assert DEVANAGARI.match(v.surface)
            if sub == "deadline":
                assert v.surface.endswith("बजे तक") or v.surface.endswith("मिनट तक")
            if sub == "relative":
                assert v.surface.split()[-1] in ("बाद", "पहले", "आसपास") or v.surface.endswith(("के बाद", "से पहले", "के आसपास"))


# ---------------------------------------------------------------- names, places, organisations, products
def test_person_names_follow_the_requested_gender_and_pair_a_first_name_with_a_surname(factory, world):
    _, _, lex = world
    firsts = {(f.name, f.gender) for f in lex.first_names}
    surnames = {s for s, _ in lex.surnames}
    for i in range(300):
        g = "female" if i % 2 else "male"
        v = factory.draw("person", "full", key=f"n{i}", gender="f" if g == "female" else "m")
        first, last = v.canonical.split(" ")
        assert (first, v.attrs["gender"]) in firsts and last in surnames and v.attrs["gender"] == ("f" if g == "female" else "m")


def test_a_full_name_is_used_at_most_three_times_and_a_first_name_at_most_twelve(world):
    f = ValueFactory(*world)
    for i in range(6000):
        f.draw("person", "full", key=f"pp{i}")
    assert max(f.ledger.full_names.values()) <= world[0].overlap.name_use_max
    assert max(f.ledger.first_names.values()) <= FIRST_NAME_USE_MAX


def test_the_name_lexicon_is_big_enough_for_the_planned_mentions(world):
    """About 3,300 person mentions are planned; the caps must leave room (a full name at most 3 times, a first name at most 12)."""
    _, _, lex = world
    assert len(lex.first_names) * FIRST_NAME_USE_MAX >= 3300 * 1.5


def test_places_stay_near_the_hindi_belt_unless_allowed(factory):
    near = {factory.draw("place", "town", key=f"t{i}").attrs["region"] for i in range(400)}
    assert near <= {"north_hindi", "north_other"}
    far = {factory.draw("place", "town", key=f"f{i}", allow_non_hindi_region=True).attrs["region"] for i in range(800)}
    assert {"west", "east", "south"} <= far
    assert {factory.draw("place", "town", key=f"s{i}", region="south").attrs["region"] for i in range(40)} == {"south"}
    assert factory.draw("place", "landmark", key="lm").surface


def test_orgs_and_products_follow_the_domain_and_kind(factory, world):
    _, _, lex = world
    pub = {o.name for o in lex.orgs if o.domain == "telecom_broadband" and o.kind == "public"}
    comp = {o.name for o in lex.orgs if o.domain == "telecom_broadband" and o.kind == "company"}
    assert all(factory.draw("org", "public", key=f"p{i}", domain="telecom_broadband").surface in pub for i in range(30))
    assert all(factory.draw("org", "company", key=f"c{i}", domain="telecom_broadband").surface in comp for i in range(30))
    prod = {p for d, p in lex.products if d == "healthcare_appointments"}
    assert all(factory.draw("product", "generic", key=f"r{i}", domain="healthcare_appointments").surface in prod for i in range(30))


def test_the_otp_and_pin_share_stays_under_the_cap_once_totals_are_known(world):
    f = ValueFactory(*world)
    f.expect({"org": 0, "place": 0}, total_entities=3000)
    refused = 0
    for i in range(1500):
        f.draw("amount", "rupees", key=f"a{i}")
        try:
            f.draw("account_id", "otp" if i % 2 else "pin", key=f"c{i}")
        except ValueDrawError:
            refused += 1
    assert f.ledger.otp_pin == math.floor(world[0].coverage.otp_pin_entity_share_max * 3000) == 90 and refused == 1500 - 90


def test_one_organisation_or_place_stays_under_its_class_share_once_totals_are_known(world):
    f = ValueFactory(*world)
    f.expect({"org": 400, "place": 400}, total_entities=3000)
    limit = math.floor(world[0].overlap.org_or_place_class_share_max * 400)
    names = Counter()
    refused = 0
    for i in range(60):
        try:
            names[f.draw("org", "public", key=f"org{i}", domain="banking_payments").surface] += 1
        except ValueDrawError:
            refused += 1
    assert max(names.values()) <= limit and refused > 0 and sum(names.values()) <= limit * 3 + 1


def test_person_gender_accepts_the_slot_wording_and_the_lexicon_wording(world):
    f = ValueFactory(*world)
    assert f.draw("person", "full", key="a", gender="female").attrs["gender"] == "f"
    assert f.draw("person", "full", key="b", gender="male").attrs["gender"] == "m"
    assert f.draw("person", "full", key="c", gender="f").attrs["gender"] == "f"
    assert f.draw("person", "full", key="d", gender="m").attrs["gender"] == "m"
    with pytest.raises(ValueDrawError):
        f.draw("person", "full", key="e", gender="x")
