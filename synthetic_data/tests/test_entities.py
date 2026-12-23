"""EntityCatalog: hand-checked Hindi examples plus property tests with independent reverse parsers.

The parsers below (surface -> number / digits / time / date) are written separately from the
production formatters, so a formatting bug cannot hide behind an identical parsing bug.
Only the 0-99 word table is shared with production; it is covered by hand-checked anchors.
"""

import re
import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from sdg.entities import (
    DigitReader, EntityCatalog, EntityRequestError, EntityResources, HindiNumerals, ResourceError,
    UnsupportedEntityFormat,
)
from sdg.models import BriefEntity, CanonicalValue, DigitStyle, EntityContext, Gender, SlotType

RESOURCES = Path(__file__).resolve().parents[1] / "data" / "resources"
ENG, HIN = DigitStyle.ENGLISH_NAMES, DigitStyle.HINDI_NAMES
GRP = DigitStyle.GROUPED


@pytest.fixture(scope="module")
def catalog() -> EntityCatalog:
    return EntityCatalog.from_directory(RESOURCES)


# --------------------------------------------------------------------------- #
# Independent reverse parsers
# --------------------------------------------------------------------------- #

REV = {w: i for i, w in enumerate(HindiNumerals.ONES_TO_99)}
SCALE = {"सौ": 100, "हज़ार": 1000, "लाख": 10**5, "करोड़": 10**7}
ENG_DIGITS = {"ज़ीरो": "0", "वन": "1", "टू": "2", "थ्री": "3", "फोर": "4", "फाइव": "5", "सिक्स": "6", "सेवन": "7", "एट": "8", "नाइन": "9"}
EN_TEENS = {"टेन": 10, "इलेवन": 11, "ट्वेल्व": 12, "थर्टीन": 13, "फोर्टीन": 14, "फिफ्टीन": 15,
            "सिक्सटीन": 16, "सेवेन्टीन": 17, "एटीन": 18, "नाइन्टीन": 19}
EN_TENS = {"ट्वेंटी": 20, "थर्टी": 30, "फोर्टी": 40, "फिफ्टी": 50, "सिक्सटी": 60, "सेवेंटी": 70, "एटी": 80, "नाइंटी": 90}
HIN_DIGITS = {"शून्य": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पाँच": "5", "छह": "6", "सात": "7", "आठ": "8", "नौ": "9"}
LETTERS = {"ए": "A", "बी": "B", "सी": "C", "डी": "D", "ई": "E", "एफ": "F", "जी": "G", "एच": "H", "आई": "I", "जे": "J", "के": "K",
           "एल": "L", "एम": "M", "एन": "N", "ओ": "O", "पी": "P", "क्यू": "Q", "आर": "R", "एस": "S", "टी": "T", "यू": "U",
           "वी": "V", "डब्ल्यू": "W", "एक्स": "X", "वाई": "Y", "ज़ेड": "Z"}


def parse_words(text: str) -> int:
    total = cur = 0
    for tok in text.split():
        if tok in REV:
            cur += REV[tok]
        elif tok == "सौ":
            cur *= 100
        else:
            total += cur * SCALE[tok]
            cur = 0
    return total + cur


def parse_prefix(tokens: list[str]) -> tuple[Decimal, int]:
    """Colloquial multiplier at the start of tokens -> (value, tokens consumed)."""
    fixed = {"डेढ़": "1.5", "ढाई": "2.5", "आधा": "0.5", "पाव": "0.25", "पौन": "0.75"}
    if tokens[0] in fixed:
        return Decimal(fixed[tokens[0]]), 1
    if tokens[0] == "सवा":
        return (Decimal("1.25"), 1) if len(tokens) == 1 or tokens[1] not in REV else (Decimal(REV[tokens[1]]) + Decimal("0.25"), 2)
    if tokens[0] == "साढ़े":
        return Decimal(REV[tokens[1]]) + Decimal("0.5"), 2
    if tokens[0] == "पौने":
        return Decimal(REV[tokens[1]]) - Decimal("0.25"), 2
    raise ValueError(tokens)


def parse_colloquial_amount(text: str) -> int:
    tokens = text.split()
    mult, used = parse_prefix(tokens)
    assert used == len(tokens) - 1 and tokens[-1] in SCALE, text
    return int(mult * SCALE[tokens[-1]])


def parse_digits(surface: str) -> str:
    out, toks, i = [], surface.split(), 0
    while i < len(toks):
        t = toks[i]
        if toks[i:i + 3] == ["एट", "द", "रेट"]:
            out.append("@")
            i += 3
        elif t == "डबल":
            out.append(ENG_DIGITS[toks[i + 1]] * 2)
            i += 2
        elif t in ENG_DIGITS and (t != "ज़ीरो" or True):
            if t == "ज़ीरो" and i + 1 < len(toks) and toks[i + 1] in HIN_DIGITS and toks[i + 1] != "शून्य" and GROUPED_ZERO_PAIR(toks, i):
                out.append("0" + HIN_DIGITS[toks[i + 1]])
                i += 2
            else:
                out.append(ENG_DIGITS[t])
                i += 1
        elif t in HIN_DIGITS and not (t in REV and REV[t] > 9):
            out.append(HIN_DIGITS[t])
            i += 1
        elif t in LETTERS:
            out.append(LETTERS[t])
            i += 1
        elif t in EN_TEENS:
            out.append(f"{EN_TEENS[t]:02d}")
            i += 1
        elif t in EN_TENS:
            n = EN_TENS[t]
            if i + 1 < len(toks) and toks[i + 1] in ENG_DIGITS and toks[i + 1] != "ज़ीरो":
                n += int(ENG_DIGITS[toks[i + 1]])
                i += 2
            else:
                i += 1
            out.append(f"{n:02d}")
        else:
            out.append(f"{REV[t]:02d}")
            i += 1
    return "".join(out)


def GROUPED_ZERO_PAIR(toks: list[str], i: int) -> bool:
    """'ज़ीरो पाँच' (Hindi digit after ज़ीरो) only occurs in grouped style."""
    return toks[i + 1] in HIN_DIGITS


def parse_time(surface: str) -> str:
    for suffix in (" के बाद", " से पहले", " के आसपास"):  # a relation said after the clock time
        surface = surface.removesuffix(suffix)
    period, rest = surface.split(" ", 1)
    if period in ("शाम", "रात"):
        rest = rest.removeprefix("को ")
        period = {"शाम": "शाम", "रात": "रात"}[period]
    toks = rest.split()
    assert toks[-1] == "बजे" or toks[-1] == "मिनट"
    minute = 0
    if toks[-1] == "मिनट":
        h12, minute = REV[toks[0]], parse_words(" ".join(toks[2:-1]))
    elif toks[0] == "सवा":
        h12, minute = REV[toks[1]], 15
    elif toks[0] == "डेढ़":
        h12, minute = 1, 30
    elif toks[0] == "ढाई":
        h12, minute = 2, 30
    elif toks[0] == "साढ़े":
        h12, minute = REV[toks[1]], 30
    elif toks[0] == "पौने":
        h12, minute = (REV[toks[1]] - 1) or 12, 45
    else:
        h12 = REV[toks[0]]
    if period == "सुबह":
        hour = h12
    elif period == "दोपहर":
        hour = 12 if h12 == 12 else h12 + 12
    elif period == "शाम":
        hour = h12 + 12
    else:  # रात को: 8-11 pm or 12-3 am
        hour = 0 if h12 == 12 else (h12 + 12 if h12 >= 8 else h12)
    return f"{hour:02d}:{minute:02d}"


MONTHS = ["जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"]


def parse_date(surface: str, kind: str) -> str:
    toks = surface.split()
    if kind == "dom":
        return "1" if toks[0] == "पहली" else str(REV[toks[0]])
    if kind == "day_month":
        return f"--{MONTHS.index(toks[1]) + 1:02d}-{REV[toks[0]]:02d}"
    if kind == "dom_month":
        when = {"अगले": "next", "इस": "this", "पिछले": "last"}[toks[0]]
        return f"{when}:{1 if toks[3] == 'पहली' else REV[toks[3]]}"
    year = parse_words(" ".join(toks[2:]))
    return f"{year}-{MONTHS.index(toks[1]) + 1:02d}-{REV[toks[0]]:02d}"


# --------------------------------------------------------------------------- #
# Numerals (hand-checked)
# --------------------------------------------------------------------------- #

ANCHORS = {
    0: "शून्य", 1: "एक", 6: "छह", 14: "चौदह", 19: "उन्नीस", 25: "पच्चीस", 29: "उनतीस", 35: "पैंतीस", 39: "उनतालीस",
    45: "पैंतालीस", 49: "उनचास", 55: "पचपन", 59: "उनसठ", 65: "पैंसठ", 69: "उनहत्तर", 75: "पचहत्तर", 79: "उन्यासी",
    85: "पचासी", 89: "नवासी", 94: "चौरानवे", 95: "पचानवे", 99: "निन्यानवे", 100: "एक सौ", 101: "एक सौ एक",
    1100: "एक हज़ार एक सौ", 15800: "पंद्रह हज़ार आठ सौ", 18500: "अठारह हज़ार पाँच सौ", 100000: "एक लाख",
    150000: "एक लाख पचास हज़ार", 1000000: "दस लाख", 10000000: "एक करोड़",
    123456789: "बारह करोड़ चौंतीस लाख छप्पन हज़ार सात सौ नवासी",
}


@pytest.mark.parametrize("n,expected", ANCHORS.items())
def test_words_hand_checked(n, expected):
    assert HindiNumerals.words(n) == expected


def test_word_table_integrity():
    table = HindiNumerals.ONES_TO_99
    assert len(table) == 100 and len(set(table)) == 100
    assert all(re.fullmatch(r"[ऀ-ॿ]+", w) for w in table)
    assert table[94] == "चौरानवे"  # the corrected form from the architecture notes


def test_words_roundtrip_property():
    import random
    rng = random.Random(7)
    for _ in range(2000):
        n = rng.choice([rng.randint(0, 99), rng.randint(100, 9999), rng.randint(10**4, 10**7), rng.randint(10**7, 10**9)])
        assert parse_words(HindiNumerals.words(n)) == n


def test_words_rejects_bad_input():
    for bad in (-1, 10**11, 1.5, "7", True):
        with pytest.raises(EntityRequestError):
            HindiNumerals.words(bad)


@pytest.mark.parametrize("n,expected", [
    (250000, "ढाई लाख"), (150000, "डेढ़ लाख"), (125000, "सवा लाख"), (175000, "पौने दो लाख"), (350000, "साढ़े तीन लाख"),
    (3500, "साढ़े तीन हज़ार"), (1500, "डेढ़ हज़ार"), (2500, "ढाई हज़ार"), (150, "डेढ़ सौ"), (250, "ढाई सौ"),
    (125, "सवा सौ"), (175, "पौने दो सौ"), (1250000, "साढ़े बारह लाख"), (1250, "सवा हज़ार"), (225000, "सवा दो लाख"),
])
def test_colloquial_amounts_hand_checked(n, expected):
    assert HindiNumerals.colloquial_amount(n) == expected
    assert parse_colloquial_amount(expected) == n


@pytest.mark.parametrize("n", [100000, 300000, 212500, 2000, 99, 100, 7])
def test_colloquial_not_available(n):
    assert HindiNumerals.colloquial_amount(n) is None


def test_colloquial_roundtrip_property():
    for unit in (100, 1000, 10**5, 10**7):
        for k in range(5, 400):  # m = k/4 from 1.25
            m = Decimal(k) / 4
            if m % 1 == 0 or m >= 100:
                continue
            n = int(m * unit)
            text = HindiNumerals.colloquial_amount(n)
            if text is not None:  # a larger unit may take precedence, but must denote the same number
                assert parse_colloquial_amount(text) == n


@pytest.mark.parametrize("m,expected", [
    ("0.5", "आधा"), ("0.25", "पाव"), ("0.75", "पौन"), ("1.5", "डेढ़"), ("2.5", "ढाई"), ("4.5", "साढ़े चार"),
    ("1.25", "सवा"), ("3.25", "सवा तीन"), ("1.75", "पौने दो"), ("5.75", "पौने छह"),
])
def test_quarter_prefix_hand_checked(m, expected):
    assert HindiNumerals.quarter_prefix(Decimal(m)) == expected


@pytest.mark.parametrize("m", ["2", "1.3", "0", "-1.5", "120.5"])
def test_quarter_prefix_rejects_non_quarters(m):
    assert HindiNumerals.quarter_prefix(Decimal(m)) is None


def test_sau_based_forms():
    assert HindiNumerals.sau_based(1100) == "ग्यारह सौ"
    assert HindiNumerals.sau_based(2550) == "पच्चीस सौ पचास"
    for n in (1000, 999, 2000, 10000):
        assert HindiNumerals.sau_based(n) is None
    for n in range(1100, 10000, 7):
        text = HindiNumerals.sau_based(n)
        if text:
            assert parse_words(text) == n


# --------------------------------------------------------------------------- #
# Digit reading
# --------------------------------------------------------------------------- #

def test_digit_reading_hand_checked():
    assert DigitReader.read("9876501234", ENG) == "नाइन एट सेवन सिक्स फाइव ज़ीरो वन टू थ्री फोर"
    assert DigitReader.read("9876501234", HIN) == "नौ आठ सात छह पाँच शून्य एक दो तीन चार"
    assert DigitReader.read("9876551234", GRP) == "अट्ठानवे छिहत्तर डबल फाइव बारह चौंतीस"
    assert DigitReader.read("0042", ENG) == "ज़ीरो ज़ीरो फोर टू"
    assert DigitReader.read("0042", GRP) == "डबल ज़ीरो बयालीस"
    assert DigitReader.read("0507", GRP) == "ज़ीरो पाँच ज़ीरो सात"
    assert DigitReader.read("12345", GRP) == "बारह चौंतीस पाँच"
    assert DigitReader.read("372948", DigitStyle.ENGLISH_GROUPED) == "थर्टी सेवन ट्वेंटी नाइन फोर्टी एट"
    assert DigitReader.read("MH12AB0042", ENG) == "एम एच वन टू ए बी ज़ीरो ज़ीरो फोर टू"


def test_digit_reading_roundtrip_preserves_order_and_zeros():
    import random
    rng = random.Random(3)
    for _ in range(500):
        digits = "".join(rng.choice("0123456789") for _ in range(rng.choice([4, 6, 10, 12])))
        for style in (ENG, HIN):
            assert parse_digits(DigitReader.read(digits, style)) == digits
        grouped = DigitReader.read(digits, GRP)
        assert parse_digits(grouped) == digits, (digits, grouped)


def test_digit_reader_rejects_non_alphanumeric():
    for bad in ("12-34", "ab12", "", "१२३"):
        with pytest.raises(EntityRequestError):
            DigitReader.read(bad, ENG)


# --------------------------------------------------------------------------- #
# Catalog: general properties
# --------------------------------------------------------------------------- #

HINTS = {
    SlotType.AMOUNT_INR: "the bill", SlotType.QUANTITY_UNIT: "the weights on each scale", SlotType.PERCENTAGE: "the interest rate",
    SlotType.COUNT_OR_ORDINAL: "the passengers", SlotType.PHONE_NUMBER: "the driver's number", SlotType.REFERENCE_ID: "the complaint number",
    SlotType.OTP_CODE: "the pickup OTP", SlotType.PIN_CODE: "the village PIN code", SlotType.PERSON_NAME: "the caller",
    SlotType.RELATION: "the relation", SlotType.ORGANIZATION: "the company", SlotType.PLACE: "the destination city",
    SlotType.EVENT: "the occasion", SlotType.ITEM_PRODUCT: "the item", SlotType.DOCUMENT_OR_SCHEME: "the document",
    SlotType.MEDIA_ENTITY: "the item shown", SlotType.DATE: "the due date", SlotType.TIME: "the visit time",
}


CONTEXT = {t: EntityContext(domain="telecom") for t in (SlotType.AMOUNT_INR, SlotType.QUANTITY_UNIT, SlotType.PIN_CODE)}


def test_every_slot_type_is_supported():
    assert set(HINTS) == set(SlotType) and len(SlotType) == 18


@pytest.mark.parametrize("slot_type", list(SlotType))
def test_level1_surface_deterministic_and_varied(catalog, slot_type):
    seen = set()
    for i in range(40):
        a = catalog.sample(slot_type, HINTS[slot_type], GRP, f"seed-{i}", CONTEXT.get(slot_type))
        b = catalog.sample(slot_type, HINTS[slot_type], GRP, f"seed-{i}", CONTEXT.get(slot_type))
        assert a == b and a.model_dump_json() == b.model_dump_json()  # deterministic replay
        assert a.type is slot_type and not re.search(r"[A-Za-z0-9]", a.surface)
        assert re.fullmatch(r"[ऀ-ॿ][ऀ-ॿ \-]*", a.surface), a.surface
        seen.add(a.value)
    assert len(seen) >= (4 if slot_type in (SlotType.RELATION, SlotType.MEDIA_ENTITY, SlotType.COUNT_OR_ORDINAL) else 8)


def test_different_seeds_change_values_and_same_seed_does_not(catalog):
    def v(s):
        return catalog.sample(SlotType.PHONE_NUMBER, "number", ENG, s).value

    assert v("a") == v("a") and v("a") != v("b")


def test_catalog_fingerprint_changes_with_resources(catalog, tmp_path):
    assert len(catalog.fingerprint) == 64
    copy = tmp_path / "res"
    shutil.copytree(RESOURCES, copy)
    assert EntityCatalog.from_directory(copy).fingerprint == catalog.fingerprint
    (copy / "numerics.yaml").write_text((copy / "numerics.yaml").read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    assert EntityCatalog.from_directory(copy).fingerprint != catalog.fingerprint


# --------------------------------------------------------------------------- #
# Money, quantity, percentage, count
# --------------------------------------------------------------------------- #

def parse_amount(cv: CanonicalValue) -> Decimal:
    style = cv.attributes["style"]
    assert cv.surface.endswith((" रुपये", " पैसे"))  # the unit is always part of the surface
    if " रुपये " in cv.surface or cv.surface.endswith("पैसे"):
        rupees, _, paise = cv.surface.partition(" रुपये ") if " रुपये " in cv.surface else ("", "", cv.surface)
        return Decimal(parse_words(rupees) if rupees else 0) + Decimal(parse_words(paise.removesuffix(" पैसे"))) / 100
    words = cv.surface.removesuffix(" रुपये")
    if cv.attributes.get("approx"):
        words = words.removeprefix(cv.attributes["approx"] + " ")  # "करीब पाँच सौ": the number is what follows the prefix
    if style == "colloquial":
        return Decimal(parse_colloquial_amount(words))
    return Decimal(parse_words(words))


@pytest.mark.parametrize("hint,domain,has_sau", [("the bill", "telecom", True), ("the amount", "insurance_claims", False),
                                                 ("the property sale deed", None, False), ("the recharge", "telecom", False)])
def test_amount_value_matches_surface(catalog, hint, domain, has_sau):
    styles = set()
    for i in range(150):
        cv = catalog.sample(SlotType.AMOUNT_INR, hint, ENG, f"amt-{i}", EntityContext(domain=domain))
        assert parse_amount(cv) == Decimal(cv.value), (cv.value, cv.surface, cv.attributes)
        assert not any(c in cv.value for c in "eE")  # plain decimal text
        styles.add(cv.attributes["style"])
    # sau_based needs a profile that reaches 1100-9999; elsewhere it falls back (recorded as style_requested)
    assert {"standard", "colloquial"} | ({"sau_based"} if has_sau else set()) <= styles
    assert has_sau or "sau_based" not in styles


def test_amount_decimal_exactness_and_paise(catalog):
    base = catalog.sample(SlotType.AMOUNT_INR, "the bill", ENG, "x")
    std = base.model_copy(update={"attributes": {**base.attributes, "style": "standard"}})
    for value, surface in [("1250.50", "एक हज़ार दो सौ पचास रुपये पचास पैसे"), ("0.30", "तीस पैसे"),
                           ("100.10", "सौ रुपये दस पैसे".replace("सौ", "एक सौ")), ("18500", "अठारह हज़ार पाँच सौ रुपये")]:
        out = catalog.rerender(std, value)
        assert (out.value, out.surface) == (value, surface)
    for bad in ("0", "-5", "12.345", "1e3", "abc", "1000000000", ""):
        with pytest.raises(EntityRequestError):
            catalog.rerender(std, bad)


def test_amount_styles_hand_checked(catalog):
    base = catalog.sample(SlotType.AMOUNT_INR, "the bill", ENG, "x")

    def render(value, style):
        return catalog.rerender(base.model_copy(update={"attributes": {"style": style}}), value)

    assert render("250000", "colloquial").surface == "ढाई लाख रुपये"
    assert render("175000", "colloquial").surface == "पौने दो लाख रुपये"
    assert render("1100", "sau_based").surface == "ग्यारह सौ रुपये"
    assert render("1100", "standard").surface == "एक हज़ार एक सौ रुपये"
    fallback = render("300000", "colloquial")  # no colloquial form: recorded, never silent
    assert fallback.surface == "तीन लाख रुपये" and fallback.attributes["style"] == "standard"
    assert fallback.attributes["style_requested"] == "colloquial"


@pytest.mark.parametrize("hint,domain,low,high", [
    ("the recharge", "telecom", 10, 999), ("the monthly bill", "telecom", 100, 9999),
    ("the property sale deed value", "legal_documents", 100000, 50000000),
    ("the sum assured", "insurance_claims", 10000, 999999), ("the amount", "telecom", 10, 999),
    ("the amount", "insurance_claims", 10000, 999999),
])
def test_amount_ranges_follow_context(catalog, hint, domain, low, high):
    values = [Decimal(catalog.sample(SlotType.AMOUNT_INR, hint, ENG, f"r-{i}", EntityContext(domain=domain)).value) for i in range(120)]
    assert all(low <= int(v) <= high for v in values), (min(values), max(values))
    assert len({int(v) for v in values}) > 20


def test_telecom_bill_differs_from_property_transaction(catalog):
    bill = [Decimal(catalog.sample(SlotType.AMOUNT_INR, "the bill", ENG, f"b{i}", EntityContext(domain="telecom")).value) for i in range(60)]
    deal = [Decimal(catalog.sample(SlotType.AMOUNT_INR, "the property registry value", ENG, f"b{i}", EntityContext(domain="legal_documents")).value) for i in range(60)]
    assert max(bill) < 10000 <= min(deal)


def test_amount_profile_provenance_recorded(catalog):
    cv = catalog.sample(SlotType.AMOUNT_INR, "the bill", ENG, "s", EntityContext(domain="telecom"))
    assert cv.attributes["profile"] == "small" and cv.attributes["profile_source"] == "hint"
    cv = catalog.sample(SlotType.AMOUNT_INR, "the figure", ENG, "s", EntityContext(domain="telecom"))
    assert cv.attributes["profile"] == "micro" and cv.attributes["profile_source"] == "domain"
    cv = catalog.sample(SlotType.AMOUNT_INR, "the figure", ENG, "s")
    assert cv.attributes["profile_source"] == "default"


def test_quantity_hand_checked(catalog):
    base = catalog.sample(SlotType.QUANTITY_UNIT, "weight", ENG, "q")

    def render(value, style="standard"):
        return catalog.rerender(base.model_copy(update={"attributes": {"style": style}}), value)

    assert render("1.5 kg").surface == "डेढ़ किलो"
    assert render("0.5 litre").surface == "आधा लीटर"
    assert render("0.25 kg").surface == "पाव किलो"
    assert render("0.75 kg").surface == "पौन किलो"
    assert render("2.5 acre").surface == "ढाई एकड़"
    assert render("250 gram", "colloquial").surface == "ढाई सौ ग्राम"
    assert render("250 gram", "standard").surface == "दो सौ पचास ग्राम"
    assert render("2 gb").surface == "दो जीबी"
    assert render("12 hour").surface == "बारह घंटे"
    assert render("1.5 hour").surface == "डेढ़ घंटे"
    for bad in ("1.5 km", "3 parsec", "kg", "1,5 kg", "0 kg", "-1 kg"):
        with pytest.raises(EntityRequestError):
            render(bad)


@pytest.mark.parametrize("hint,domain,units", [
    ("the weights on each scale", None, {"kg"}), ("the area sown", None, {"acre"}), ("plan speeds and data limits", None, {"gb", "mbps"}),
    ("the loudspeaker limit", None, {"decibel"}), ("the module duration", None, {"hour"}),
    ("the quantity", "agriculture_livestock", {"kg", "quintal", "acre", "bigha", "litre"}),
])
def test_quantity_units_follow_hint_and_domain(catalog, hint, domain, units):
    got = {catalog.sample(SlotType.QUANTITY_UNIT, hint, ENG, f"u{i}", EntityContext(domain=domain)).attributes["unit"] for i in range(60)}
    assert got <= units and got


def test_quantity_value_surface_consistency(catalog):
    prefix_units = {u.key: u.dev for u in catalog.resources.numerics.quantity_units}
    for i in range(300):
        cv = catalog.sample(SlotType.QUANTITY_UNIT, "weight of grain", ENG, f"q{i}")
        number, key = cv.value.split(" ")
        text = cv.surface.removesuffix(" " + prefix_units[key])
        if cv.attributes["style"] == "colloquial" or Decimal(number) % 1:
            mult, used = parse_prefix(text.split()) if text.split()[0] in ("डेढ़", "ढाई", "आधा", "पाव", "पौन", "सवा", "साढ़े", "पौने") else (None, 0)
            if mult is not None and used == len(text.split()):
                assert mult == Decimal(number)
                continue
            if mult is not None:  # a colloquial amount such as "ढाई सौ"
                assert parse_colloquial_amount(text) == Decimal(number)
                continue
        assert Decimal(parse_words(text)) == Decimal(number)


def test_percentage_hand_checked(catalog):
    base = catalog.sample(SlotType.PERCENTAGE, "interest", ENG, "p")

    def render(value, style="decimal"):
        return catalog.rerender(base.model_copy(update={"attributes": {"style": style}}), value)

    assert render("12").surface == "बारह प्रतिशत"
    assert render("7.5", "colloquial").surface == "साढ़े सात प्रतिशत"
    assert render("7.5", "decimal").surface == "सात दशमलव पाँच प्रतिशत"
    assert render("2.5", "colloquial").surface == "ढाई प्रतिशत"
    assert render("0.5", "colloquial").surface == "आधा प्रतिशत"
    assert render("0.25", "colloquial").surface == "शून्य दशमलव दो पाँच प्रतिशत"
    for bad in ("0", "100.5", "-3", "7.555", "x"):
        with pytest.raises(EntityRequestError):
            render(bad)


@pytest.mark.parametrize("hint,low,high", [("the discount", 5, 70), ("the interest rate", 1, 24), ("the tax slab", 5, 30)])
def test_percentage_ranges(catalog, hint, low, high):
    for i in range(80):
        cv = catalog.sample(SlotType.PERCENTAGE, hint, ENG, f"p{i}")
        assert low <= Decimal(cv.value) <= high and cv.surface.endswith("प्रतिशत")


def test_count_and_ordinal_forms(catalog):
    base = catalog.sample(SlotType.COUNT_OR_ORDINAL, "bags", ENG, "c")
    def r(v, **a):
        return catalog.rerender(base.model_copy(update={"attributes": a}), v)

    assert r("3", form="ordinal", agreement="masculine").surface == "तीसरा"
    assert r("3", form="ordinal", agreement="feminine").surface == "तीसरी"
    assert r("5", form="ordinal", agreement="feminine").surface == "पाँचवीं"
    assert r("2020", form="year").surface == "दो हज़ार बीस"
    assert r("12", form="cardinal").surface == "बारह"
    for bad, attrs in [("11", dict(form="ordinal")), ("1999", dict(form="year"))]:
        with pytest.raises(UnsupportedEntityFormat):
            r(bad, **attrs)
    for bad in ("0", "007", "-1", "1.5", ""):
        with pytest.raises(EntityRequestError):
            r(bad, form="cardinal")


def test_count_profiles_and_ordinal_agreement_recorded(catalog):
    days = [int(catalog.sample(SlotType.COUNT_OR_ORDINAL, "the days of work", ENG, f"d{i}").value) for i in range(80)]
    years = [int(catalog.sample(SlotType.COUNT_OR_ORDINAL, "the passing year", ENG, f"y{i}").value) for i in range(80)]
    assert 1 <= min(days) and max(days) <= 30 and 2015 <= min(years) and max(years) <= 2026
    ords = [catalog.sample(SlotType.COUNT_OR_ORDINAL, "the instalment number", ENG, f"o{i}") for i in range(40)]
    assert all(o.attributes["form"] == "ordinal" and o.attributes["agreement"] in ("masculine", "feminine") for o in ords)


# --------------------------------------------------------------------------- #
# Digit strings and identifiers
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("style", list(DigitStyle))
def test_phone_numbers(catalog, style):
    for i in range(80):
        cv = catalog.sample(SlotType.PHONE_NUMBER, "number", style, f"ph{i}")
        assert re.fullmatch(r"[6-9]\d{9}", cv.value) and cv.attributes["synthetic"] == "true"
        assert parse_digits(cv.surface) == cv.value
        assert len(set(cv.value)) > 3


@pytest.mark.parametrize("style", list(DigitStyle))
def test_otp_pin_preserve_leading_zeros(catalog, style):
    zero_started = 0
    for i in range(200):
        for t, hint in ((SlotType.OTP_CODE, "otp"), (SlotType.PIN_CODE, "the ATM pin")):
            cv = catalog.sample(t, hint, style, f"z{i}")
            assert parse_digits(cv.surface) == cv.value and len(cv.value) == (6 if t is SlotType.OTP_CODE else 4)
            zero_started += cv.value.startswith("0")
    assert zero_started > 5  # leading zeros occur and are never dropped


def test_leading_zero_hand_checked(catalog):
    base = catalog.sample(SlotType.OTP_CODE, "otp", ENG, "o")
    out = catalog.rerender(base, "004217")
    assert out.value == "004217" and out.surface == "ज़ीरो ज़ीरो फोर टू वन सेवन"
    grouped = catalog.rerender(base.model_copy(update={"attributes": {**base.attributes, "digit_style": "grouped"}}), "004217")
    assert grouped.surface == "डबल ज़ीरो बयालीस सत्रह"
    with pytest.raises(EntityRequestError):
        catalog.rerender(base, "42")  # wrong length


def test_otp_length_follows_hint(catalog):
    assert len(catalog.sample(SlotType.OTP_CODE, "the four-digit OTP", ENG, "a").value) == 4
    assert len(catalog.sample(SlotType.OTP_CODE, "the 4 digit code OTP", ENG, "a").value) == 4
    assert len(catalog.sample(SlotType.OTP_CODE, "the one-time code", ENG, "a").value) == 6


def test_pin_kind_from_hint_and_domain(catalog):
    postal = catalog.sample(SlotType.PIN_CODE, "the village PIN code", ENG, "a")
    assert postal.attributes["pin_kind"] == "postal" and re.fullmatch(r"[1-8]\d{5}", postal.value)
    secret = catalog.sample(SlotType.PIN_CODE, "the PIN she entered once", ENG, "a", EntityContext(domain="financial_services"))
    assert secret.attributes["pin_kind"] == "secret" and len(secret.value) == 4
    assert secret.attributes["pin_kind_source"] == "domain_default"
    by_domain = catalog.sample(SlotType.PIN_CODE, "the PIN on the slip", ENG, "a", EntityContext(domain="logistics_courier"))
    assert by_domain.attributes["pin_kind"] == "postal"


@pytest.mark.parametrize("hint,domain,fmt,pattern", [
    ("the e-rickshaw's registration number", None, "vehicle", r"[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}"),
    ("registration number", "automotive", "vehicle", r"[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}"),
    ("the PNR on the train ticket", None, "pnr10", r"\d{10}"),
    ("the airway bill", None, "tracking12", r"\d{12}"),
    ("the complaint number", None, "ticket8", r"\d{8}"),
    ("the UPI reference for the advance", None, "txn12", r"\d{12}"),
    ("the cheque number named in the notice", None, "cheque6", r"\d{6}"),
    ("the flat number", None, "unit_no", r"[A-F]\d{3}"),
    ("the policy number", None, "policy", r"[A-Z]{2}\d{8}"),
    ("the folio number", None, "id10", r"\d{10}"),
    ("the loan account number", None, "account12", r"\d{12}"),
    ("the khasra numbers of the plots", "agriculture_livestock", "land", r"[1-9]\d{1,3}"),
    ("the ear tag number", None, "tag12", r"\d{12}"),
    ("the invoice number", None, "slip6", r"[1-9]\d{5}"),
    ("the FIR number", None, "slip6", r"[1-9]\d{5}"),
    ("the lot number on the bags", None, "slip6", r"[1-9]\d{5}"),
    ("his token number", None, "token3", r"[1-9]\d{1,2}"),
    ("the FASTag id on the tag", None, "id10", r"\d{10}"),
    ("the pashu aadhaar on the calf", None, "tag12", r"\d{12}"),
    ("the Aadhaar number", None, "aadhaar12", r"[2-9]\d{11}"),
    ("the APAAR number on the college form", "education", "apaar12", r"[2-9]\d{11}"),
    ("the passport numbers and the tracking number", None, "passport", r"[A-HJ-NP-Z]\d{7}"),
    ("the passport file number", None, "ticket8", r"\d{8}"),
    ("the correct UPI ID", None, "upi", r"[6-9]\d{9}@(?:SAMP|DEMO|MOCK|FICT)"),
    ("the boutique owner's UPI number", "local_commerce_trade", "upi", r"[6-9]\d{9}@(?:SAMP|DEMO|MOCK|FICT)"),
    ("the UPI transaction id", None, "txn12", r"\d{12}"),
    ("her PAN and the wrong PAN used", None, "pan", r"[A-HJ-NP-Z]{3}X[A-HJ-NP-Z]\d{4}[A-HJ-NP-Z]"),
    ("the firm's GSTIN", None, "gstin", r"\d{2}[A-HJ-NP-Z]{3}X[A-HJ-NP-Z]\d{4}[A-HJ-NP-Z][A-HJ-NP-Z1-9]Z[A-HJ-NP-Z]"),
    ("the IFSC of the branch", None, "ifsc", r"FCTB0\d{6}"),
    ("the IMEI on the box", None, "imei15", r"\d{15}"),
    ("the learner's licence number", None, "dl", r"[A-Z]{2}\d{2}209\d\d{7}"),
    ("the FSSAI licence number", None, "fssai14", r"[1-9]\d{13}"),
    ("the licence keys", None, "ticket8", r"\d{8}"),
    ("the pickup's registration number", "agriculture_livestock", "vehicle", r"[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}"),
    ("the truck booking number", None, "ticket8", r"\d{8}"),
    ("the van's registration and permit numbers", None, "vehicle", r"[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}"),
    ("the registration number on the admit card", "education", "ticket8", r"\d{8}"),
    ("the gate pass number, still unsigned", None, "slip6", r"[1-9]\d{5}"),
    ("some reference nobody named", None, "ticket8", r"\d{8}"),  # default
])
def test_reference_formats(catalog, hint, domain, fmt, pattern):
    for i in range(40):
        cv = catalog.sample(SlotType.REFERENCE_ID, hint, ENG, f"ref{i}", EntityContext(domain=domain))
        assert cv.attributes["format"] == fmt and re.fullmatch(pattern, cv.value)
        assert parse_digits(cv.surface) == cv.value


def test_identity_serials_are_fictional(catalog):
    from sdg.entities import _luhn_valid, _verhoeff_check_digit, _verhoeff_valid

    for i in range(30):
        aadhaar = catalog.sample(SlotType.REFERENCE_ID, "the Aadhaar number", ENG, f"aa{i}")
        apaar = catalog.sample(SlotType.REFERENCE_ID, "the APAAR id", ENG, f"ap{i}")
        imei = catalog.sample(SlotType.REFERENCE_ID, "the IMEI number", ENG, f"im{i}")
        assert not _verhoeff_valid(aadhaar.value) and not _verhoeff_valid(apaar.value)
        assert not _luhn_valid(imei.value)
        assert aadhaar.value[0] in "23456789" and len(aadhaar.value) == 12
        pan = catalog.sample(SlotType.REFERENCE_ID, "the PAN number", ENG, f"pn{i}")
        assert pan.value[3] == "X"
        ifsc = catalog.sample(SlotType.REFERENCE_ID, "the IFSC", ENG, f"if{i}")
        assert ifsc.value.startswith("FCTB0")
        upi = catalog.sample(SlotType.REFERENCE_ID, "the UPI ID", GRP, f"up{i}")
        assert upi.value.split("@")[1] in {"SAMP", "DEMO", "MOCK", "FICT"}
        assert parse_digits(upi.surface) == upi.value
        dl = catalog.sample(SlotType.REFERENCE_ID, "the driving licence number", ENG, f"dl{i}")
        assert dl.value[4:7] == "209"
    base = catalog.sample(SlotType.REFERENCE_ID, "the Aadhaar number", ENG, "aa")
    valid = "23456789012" + _verhoeff_check_digit("23456789012")
    assert _verhoeff_valid(valid)
    with pytest.raises(EntityRequestError):
        catalog.rerender(base, valid)


def test_checksum_helpers_match_published_vectors():
    from sdg.entities import _luhn_check_digit, _luhn_valid, _verhoeff_check_digit, _verhoeff_valid

    assert _verhoeff_check_digit("236") == "3" and _verhoeff_valid("2363")
    assert not _verhoeff_valid("2364")
    assert _luhn_valid("79927398713") and _luhn_check_digit("7992739871") == "3"
    assert not _luhn_valid("79927398714")


def test_vehicle_numbers_keep_leading_zeros_in_serial(catalog):
    values = [catalog.sample(SlotType.REFERENCE_ID, "the vehicle number", GRP, f"v{i}").value for i in range(300)]
    assert any(v[-4] == "0" for v in values)
    cv = catalog.sample(SlotType.REFERENCE_ID, "the vehicle number", ENG, "v")
    assert catalog.rerender(cv, "MH12AB0042").surface == "एम एच वन टू ए बी ज़ीरो ज़ीरो फोर टू"
    with pytest.raises(EntityRequestError):
        catalog.rerender(cv, "MH12AB42")


@pytest.mark.parametrize("hint", ["the email used", "the IP address on the slip"])
def test_unsupported_reference_formats_fail_loudly(catalog, hint):
    with pytest.raises(UnsupportedEntityFormat):
        catalog.sample(SlotType.REFERENCE_ID, hint, ENG, "s")
    result = catalog.supports(SlotType.REFERENCE_ID, hint)
    assert not result.supported and "not supported" in result.reason
    assert catalog.supports(SlotType.REFERENCE_ID, "the UPI reference").supported
    assert catalog.supports(SlotType.REFERENCE_ID, "the correct UPI ID").supported
    assert catalog.supports(SlotType.REFERENCE_ID, "the Aadhaar number").supported
    assert catalog.supports(SlotType.REFERENCE_ID, "the APAAR number").supported
    assert catalog.supports(SlotType.REFERENCE_ID, "the passport number").supported


# --------------------------------------------------------------------------- #
# Names, places, lexicon
# --------------------------------------------------------------------------- #

def test_person_name_gender_and_region_metadata(catalog):
    for i in range(40):
        cv = catalog.sample(SlotType.PERSON_NAME, "the caller", ENG, f"n{i}", EntityContext(person_gender=Gender.FEMALE, region="south"))
        assert cv.attributes["gender"] == "female" and cv.attributes["region"] == "south" and cv.attributes["gender_source"] == "context"
    father = catalog.sample(SlotType.PERSON_NAME, "the father who signed", ENG, "a")
    assert father.attributes["gender"] == "male" and father.attributes["gender_source"] == "hint"
    mixed = catalog.sample(SlotType.PERSON_NAME, "the father and the mother", ENG, "a")
    assert mixed.attributes["gender_source"] == "random"
    explicit = catalog.sample(SlotType.PERSON_NAME, "the father", ENG, "a", EntityContext(person_gender=Gender.FEMALE))
    assert explicit.attributes["gender"] == "female"  # explicit context wins over hint cues
    with pytest.raises(EntityRequestError, match="unknown region"):
        catalog.sample(SlotType.PERSON_NAME, "the caller", ENG, "a", EntityContext(region="atlantis"))


def test_name_resources_are_balanced(catalog):
    entries = catalog.resources.names.entries
    for region in ("north", "south", "east", "west"):
        for gender in (Gender.MALE, Gender.FEMALE):
            assert sum(e.region == region and e.gender == gender for e in entries) >= 8


def test_relation_and_lexicon_follow_hints(catalog):
    assert catalog.sample(SlotType.RELATION, "the nephew left in charge", ENG, "r").value == "nephew"
    rel = catalog.sample(SlotType.RELATION, "his mother-in-law", ENG, "r")
    assert rel.value == "mother-in-law" and rel.attributes["gender"] == "female"
    assert catalog.sample(SlotType.ORGANIZATION, "the bank", ENG, "r").surface.endswith("बैंक")
    assert catalog.sample(SlotType.EVENT, "the wedding", ENG, "r").surface == "शादी"
    bank = catalog.sample(SlotType.ORGANIZATION, "the lender", ENG, "r", EntityContext(domain="financial_services"))
    assert bank.attributes["match_source"] == "domain"
    generic = catalog.sample(SlotType.ORGANIZATION, "the lender", ENG, "r")
    assert generic.attributes["match_source"] == "generic"


def test_place_kinds_and_regions(catalog):
    assert catalog.sample(SlotType.PLACE, "the ATM beside the branch", ENG, "p").attributes["place_kind"] == "generic"
    assert catalog.sample(SlotType.PLACE, "the railway station", ENG, "p").surface == "रेलवे स्टेशन"
    assert catalog.sample(SlotType.PLACE, "the village", ENG, "p").attributes["place_kind"] == "village"
    assert catalog.sample(SlotType.PLACE, "the previous state", ENG, "p").attributes["place_kind"] == "state"
    for i in range(40):
        cv = catalog.sample(SlotType.PLACE, "the destination city", ENG, f"p{i}", EntityContext(region="south"))
        assert cv.attributes["region"] in ("south", "")


def test_curated_resources_are_clean(catalog):
    res = catalog.resources
    for entries in (res.names.entries, res.places.entries, res.lexicon.organization, res.lexicon.item_product, res.lexicon.event,
                    res.lexicon.document_or_scheme, res.lexicon.media_entity, res.lexicon.relation):
        assert len({e.dev for e in entries}) == len(entries)
        assert all(not re.search(r"[A-Za-z0-9]", e.dev) for e in entries)


# --------------------------------------------------------------------------- #
# Dates and times
# --------------------------------------------------------------------------- #

def test_date_hand_checked(catalog):
    def r(v, kind):
        return catalog._render(SlotType.DATE, v, {"kind": kind}).surface

    assert r("15", "dom") == "पंद्रह तारीख" and r("1", "dom") == "पहली तारीख"
    assert r("--08-15", "day_month") == "पंद्रह अगस्त" and r("--02-29", "day_month") == "उनतीस फ़रवरी"
    assert r("2026-08-15", "full_date") == "पंद्रह अगस्त दो हज़ार छब्बीस"
    assert r("+1d", "relative") == "कल" and r("+2d", "relative") == "परसों" and r("0d", "relative") == "आज"
    assert r("-1d", "relative") == "कल" and r("-2d", "relative") == "परसों"
    assert r("on:mon", "weekday") == "सोमवार" and r("next:sun", "weekday") == "अगले रविवार"
    for value, kind in [("--02-30", "day_month"), ("--04-31", "day_month"), ("2026-02-29", "full_date"), ("32", "dom"), ("0", "dom"),
                        ("07", "dom"), ("2026-13-01", "full_date"), ("1999-01-01", "full_date"), ("on:funday", "weekday"), ("+9d", "relative")]:
        with pytest.raises((EntityRequestError, UnsupportedEntityFormat)):
            catalog._render(SlotType.DATE, value, {"kind": kind})
    with pytest.raises(EntityRequestError):
        catalog._render(SlotType.DATE, "15", {"kind": "lunar"})


def test_sampled_dates_are_valid_and_roundtrip(catalog):
    kinds = set()
    for i in range(300):
        cv = catalog.sample(SlotType.DATE, "the due date", ENG, f"d{i}")
        kind = cv.attributes["kind"]
        kinds.add(kind)
        if kind == "dom":
            assert 1 <= int(cv.value) <= 31
        elif kind == "day_month":
            date(2024, int(cv.value[2:4]), int(cv.value[5:7]))
        elif kind == "full_date":
            date.fromisoformat(cv.value)
        if kind in ("dom", "dom_month", "day_month", "full_date"):
            assert parse_date(cv.surface, kind) == cv.value
    assert kinds == {"dom", "dom_month", "day_month", "full_date", "relative", "weekday"}


def test_weekday_in_hint_selects_that_weekday(catalog):
    for i in range(20):
        cv = catalog.sample(SlotType.DATE, "Sunday, the day of the wedding", ENG, f"w{i}")
        assert cv.attributes["kind"] == "weekday" and cv.value.endswith(":sun") and "रविवार" in cv.surface


@pytest.mark.parametrize("value,expected", [
    ("15:30", "दोपहर साढ़े तीन बजे"), ("09:45", "सुबह पौने दस बजे"), ("09:15", "सुबह सवा नौ बजे"), ("13:30", "दोपहर डेढ़ बजे"),
    ("14:30", "दोपहर ढाई बजे"), ("00:30", "रात को साढ़े बारह बजे"), ("12:00", "दोपहर बारह बजे"), ("11:45", "सुबह पौने बारह बजे"),
    ("12:45", "दोपहर पौने एक बजे"), ("23:45", "रात को पौने बारह बजे"), ("17:30", "शाम को साढ़े पाँच बजे"), ("08:00", "सुबह आठ बजे"),
    ("20:00", "रात को आठ बजे"), ("03:15", "रात को सवा तीन बजे"), ("00:45", "रात को पौने एक बजे"),
])
def test_clock_hand_checked(catalog, value, expected):
    cv = catalog._render(SlotType.TIME, value, {"style": "clock"})
    assert cv.surface == expected and cv.attributes["style"] == "clock"
    assert parse_time(cv.surface) == value


def test_time_minute_style_and_fallback(catalog):
    cv = catalog._render(SlotType.TIME, "19:07", {"style": "clock"})
    assert cv.surface == "शाम को सात बजकर सात मिनट" and cv.attributes["style"] == "baje_minute"
    assert cv.attributes["style_requested"] == "clock"
    assert catalog._render(SlotType.TIME, "09:30", {"style": "baje_minute"}).surface == "सुबह नौ बजकर तीस मिनट"
    for bad in ("24:00", "9:30", "12:60", "noon", "", "12:5"):
        with pytest.raises(EntityRequestError):
            catalog._render(SlotType.TIME, bad, {"style": "clock"})


def test_sampled_times_valid_roundtrip_and_follow_hint_window(catalog):
    for i in range(300):
        cv = catalog.sample(SlotType.TIME, "the visit time", ENG, f"t{i}")
        h, m = int(cv.value[:2]), int(cv.value[3:])
        assert 0 <= h <= 23 and 0 <= m <= 59 and parse_time(cv.surface) == cv.value
    for word, (lo, hi) in {"morning": (6, 11), "afternoon": (12, 15), "evening": (16, 19), "night": (20, 23)}.items():
        for i in range(30):
            cv = catalog.sample(SlotType.TIME, f"Saturday {word}", ENG, f"t{i}")
            assert lo <= int(cv.value[:2]) <= hi


# --------------------------------------------------------------------------- #
# Slots from a brief
# --------------------------------------------------------------------------- #

def test_build_slots_unique_ids_and_shared_entities(catalog):
    entities = [
        BriefEntity(type=SlotType.REFERENCE_ID, source="the correct transaction reference"),
        BriefEntity(type=SlotType.REFERENCE_ID, source="the complaint number"),
        BriefEntity(type=SlotType.REFERENCE_ID, source="The  correct transaction REFERENCE"),  # same entity mentioned again
        BriefEntity(type=SlotType.AMOUNT_INR, source="the amount sent"),
        BriefEntity(type=SlotType.PHONE_NUMBER, source="the shop's number"),
        BriefEntity(type=SlotType.AMOUNT_INR, source="the refund amount"),
    ]
    slots = catalog.build_slots(entities, ENG, "brief-1", EntityContext(domain="financial_services"))
    ids = [s.slot_id for s in slots]
    assert ids == ["reference_id_1", "reference_id_2", "amount_inr_1", "phone_number_1", "amount_inr_2"]
    assert len(set(ids)) == len(ids)
    assert slots[0].value.value != slots[1].value.value and slots[2].value.value != slots[4].value.value
    assert slots[0].source_description == "the correct transaction reference"
    assert catalog.build_slots(entities, ENG, "brief-1", EntityContext(domain="financial_services")) == slots  # replay
    other = catalog.build_slots(entities, ENG, "brief-2", EntityContext(domain="financial_services"))
    assert [s.value.value for s in other] != [s.value.value for s in slots]


def test_a_brief_choice_is_spoken_and_a_miss_is_not_guessed(catalog):
    pack = "the data pack that was applied"
    (picked,) = catalog.build_slots(
        [BriefEntity(type=SlotType.ITEM_PRODUCT, source=pack, catalog_id="mobile phone")],
        ENG, "s", EntityContext(domain="telecom"))
    assert picked.value.surface == "मोबाइल फ़ोन"
    assert picked.value.attributes["match_source"] == "selected"
    (made,) = catalog.build_slots(
        [BriefEntity(type=SlotType.ITEM_PRODUCT, source=pack, created_surface="डाटा पैक", created_value="data pack")],
        ENG, "s", EntityContext(domain="telecom"))
    assert made.value.surface == "डाटा पैक" and made.value.value == "data pack"
    assert made.value.attributes["match_source"] == "created"
    assert catalog.build_slots(
        [BriefEntity(type=SlotType.ITEM_PRODUCT, source=pack, created_surface="डाटा पैक", created_value="data pack")],
        ENG, "other-seed") == (made,)
    both = [
        BriefEntity(type=SlotType.ITEM_PRODUCT, source=pack, catalog_id="mobile phone"),
        BriefEntity(type=SlotType.ITEM_PRODUCT, source=pack, created_surface="डाटा पैक", created_value="data pack"),
    ]
    assert [slot.value.surface for slot in catalog.build_slots(both, ENG, "s")] == ["मोबाइल फ़ोन", "डाटा पैक"]
    with pytest.raises(EntityRequestError, match="catalog_id"):
        catalog.build_slots([BriefEntity(type=SlotType.ITEM_PRODUCT, source=pack)], ENG, "s", EntityContext(domain="telecom"))
    with pytest.raises(EntityRequestError, match="not in the item_product"):
        catalog.build_slots(
            [BriefEntity(type=SlotType.ITEM_PRODUCT, source=pack, catalog_id="data pack")], ENG, "s")
    with pytest.raises(EntityRequestError, match="Devanagari"):
        catalog.build_slots(
            [BriefEntity(type=SlotType.ITEM_PRODUCT, source=pack, created_surface="डेटा १०", created_value="data pack")],
            ENG, "s")


def test_a_created_number_must_be_the_spoken_value(catalog):
    def made(slot_type, surface, gloss):
        return BriefEntity(type=slot_type, source="the value", created_surface=surface, created_value=gloss)

    (amount,) = catalog.build_slots(
        [made(SlotType.AMOUNT_INR, "दो सौ बीस रुपये", "two hundred twenty rupees")], ENG, "s")
    assert amount.value.surface == "दो सौ बीस रुपये" and amount.value.value == "220"
    (day,) = catalog.build_slots([made(SlotType.DATE, "पंद्रह अगस्त", "fifteenth of august")], ENG, "s")
    assert day.value.surface == "पंद्रह अगस्त"
    (when,) = catalog.build_slots([made(SlotType.TIME, "शाम छह बजे", "six in the evening")], ENG, "s")
    assert when.value.surface == "शाम छह बजे"
    (qty,) = catalog.build_slots([made(SlotType.QUANTITY_UNIT, "साढ़े तीन लीटर", "three and a half litres")], ENG, "s")
    assert qty.value.surface == "साढ़े तीन लीटर"
    (token,) = catalog.build_slots([made(SlotType.REFERENCE_ID, "टोकन नंबर फोर सेवन", "token forty seven")], ENG, "s")
    assert token.value.surface == "टोकन नंबर फोर सेवन" and token.value.value == "47"
    (grouped,) = catalog.build_slots(
        [made(SlotType.REFERENCE_ID, "टोकन नंबर सैंतालीस", "token forty seven")], GRP, "s")
    assert grouped.value.value == "47"
    rejected = [
        (SlotType.AMOUNT_INR, "रखरखाव बिल में जुडा वाइफाई शुल्क", "wifi charge"),
        (SlotType.AMOUNT_INR, "नौ सौ पचास रुपये", "nine fifty rupees"),
        (SlotType.DATE, "अगले महीने के बाद आने वाली बैठक की तारीख", "the next meeting date"),
        (SlotType.QUANTITY_UNIT, "बारह प्रतिशत से ऊपर नमी", "moisture above twelve percent"),
        (SlotType.REFERENCE_ID, "डायरी संख्या चार सौ पंद्रह", "diary number four hundred fifteen"),
    ]
    for slot_type, surface, gloss in rejected:
        with pytest.raises(EntityRequestError, match="spoken value"):
            catalog.build_slots([made(slot_type, surface, gloss)], ENG, "s")


def test_grouped_hindi_zero_and_aktubar_pass_and_a_short_code_says_its_length(catalog):
    def made(slot_type, surface, gloss):
        return BriefEntity(type=slot_type, source="the value", created_surface=surface, created_value=gloss)

    (qty,) = catalog.build_slots([made(SlotType.QUANTITY_UNIT, "पैंतीस क्विंटल", "thirty five quintal")], GRP, "s")
    assert qty.value.surface == "पैंतीस क्विंटल" and qty.value.value == "35 quintal"
    (token,) = catalog.build_slots(
        [made(SlotType.REFERENCE_ID, "टोकन नंबर सैंतीस", "token thirty seven")], GRP, "s")
    assert token.value.value == "37"
    (km,) = catalog.build_slots([made(SlotType.QUANTITY_UNIT, "बारह किलोमीटर", "twelve kilometres")], GRP, "s")
    assert km.value.value == "12 km"
    (gb,) = catalog.build_slots([made(SlotType.QUANTITY_UNIT, "दो जीबी", "two gb")], GRP, "s")
    assert gb.value.value == "2 gb"
    (day,) = catalog.build_slots([made(SlotType.DATE, "पंद्रह अक्तूबर", "fifteenth of october")], ENG, "s")
    assert day.value.value == "--10-15"
    phone = "नाइन एट वन एट जीरो सिक्स सेवन एट सिक्स टू"
    (number,) = catalog.build_slots([made(SlotType.PHONE_NUMBER, phone, "nine eight one eight zero six seven eight six two")], ENG, "s")
    assert number.value.value == "9818067862"
    with pytest.raises(EntityRequestError, match="length 5") as caught:
        catalog.build_slots([made(SlotType.REFERENCE_ID, "वन टू थ्री फोर फाइव", "one two three four five")], ENG, "s")
    assert "english_names" not in str(caught.value)
    with pytest.raises(EntityRequestError, match="not in the relation"):
        catalog.value_from_brief(BriefEntity(
            type=SlotType.RELATION, source="the brother", catalog_id="elder brother | बड़े भैया"))


def test_value_labels_split_a_compound_description(catalog):
    fees = "last night's rate, today's offer, and the fresh market fee"
    entities = [
        BriefEntity(type=SlotType.AMOUNT_INR, source=fees, value_label="last night's rate"),
        BriefEntity(type=SlotType.AMOUNT_INR, source=fees, value_label="today's offer"),
        BriefEntity(type=SlotType.AMOUNT_INR, source=fees, value_label="Today's  OFFER"),  # same value again
    ]
    slots = catalog.build_slots(entities, ENG, "b", EntityContext(domain="agriculture_livestock"))
    assert [s.slot_id for s in slots] == ["amount_inr_1", "amount_inr_2"]
    assert [s.value_label for s in slots] == ["last night's rate", "today's offer"]
    assert all(s.source_description == fees for s in slots)
    # without labels, one description is one value
    unlabelled = [BriefEntity(type=SlotType.AMOUNT_INR, source=fees)] * 2
    assert len(catalog.build_slots(unlabelled, ENG, "b")) == 1


def test_value_label_picks_one_serial_out_of_a_compound(catalog):
    both = "the application number and the learner's licence number"
    (whole,) = catalog.build_slots([BriefEntity(type=SlotType.REFERENCE_ID, source=both)], ENG, "s")
    assert whole.value.attributes["format"] == "dl"  # "licence number" is the more specific hit
    (application,) = catalog.build_slots(
        [BriefEntity(type=SlotType.REFERENCE_ID, source=both, value_label="the application number")], ENG, "s")
    assert application.value.attributes["format"] == "ticket8"
    (licence,) = catalog.build_slots(
        [BriefEntity(type=SlotType.REFERENCE_ID, source=both, value_label="the learner's licence number")], ENG, "s")
    assert licence.value.attributes["format"] == "dl"
    mixed = "the application number and the email used"
    with pytest.raises(UnsupportedEntityFormat):
        catalog.build_slots([BriefEntity(type=SlotType.REFERENCE_ID, source=mixed)], ENG, "s")
    with pytest.raises(UnsupportedEntityFormat):
        catalog.build_slots(
            [BriefEntity(type=SlotType.REFERENCE_ID, source=mixed, value_label="the email used")], ENG, "s")


def test_build_slots_propagates_unsupported_formats(catalog):
    with pytest.raises(UnsupportedEntityFormat):
        catalog.build_slots([BriefEntity(type=SlotType.REFERENCE_ID, source="the email used")], ENG, "s")
    (upi,) = catalog.build_slots(
        [BriefEntity(type=SlotType.REFERENCE_ID, source="the correct UPI ID")], ENG, "s")
    assert upi.value.attributes["format"] == "upi" and "@" in upi.value.value
    assert "एट द रेट" in upi.value.surface and upi.value.attributes["synthetic"] == "true"


# --------------------------------------------------------------------------- #
# Malformed requests and resources
# --------------------------------------------------------------------------- #

def test_malformed_requests(catalog):
    for seed in ("", "   ", None, 5):
        with pytest.raises(EntityRequestError):
            catalog.sample(SlotType.DATE, "the date", ENG, seed)  # type: ignore[arg-type]
    for hint in ("", "  ", None):
        with pytest.raises(EntityRequestError):
            catalog.sample(SlotType.DATE, hint, ENG, "s")  # type: ignore[arg-type]
    with pytest.raises(EntityRequestError):
        catalog.sample(SlotType.DATE, "the date", "english", "s")  # type: ignore[arg-type]
    with pytest.raises(UnsupportedEntityFormat):
        catalog.sample("aadhaar", "the date", ENG, "s")  # type: ignore[arg-type]
    with pytest.raises(EntityRequestError):
        catalog.rerender(catalog.sample(SlotType.PERSON_NAME, "the caller", ENG, "s"), "Ravi")
    assert not catalog.supports(SlotType.DATE, "").supported


def test_resource_loading_errors(tmp_path):
    with pytest.raises(ResourceError):
        EntityResources.load(tmp_path / "missing")
    broken = tmp_path / "res"
    shutil.copytree(RESOURCES, broken)
    text = (broken / "names.yaml").read_text(encoding="utf-8").replace("dev: राजेश कुमार", "dev: Rajesh Kumar", 1)
    (broken / "names.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ResourceError, match="Devanagari"):
        EntityResources.load(broken)
    dup = tmp_path / "dup"
    shutil.copytree(RESOURCES, dup)
    text = (dup / "names.yaml").read_text(encoding="utf-8").replace("dev: अमित वर्मा", "dev: राजेश कुमार", 1)
    (dup / "names.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ResourceError, match="duplicate"):
        EntityResources.load(dup)


def test_no_network_or_llm_dependencies():
    import sys
    import sdg.entities as mod
    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+(requests|httpx|openai|anthropic|urllib3|socket)\b", source, re.M)
    assert not [m for m in sys.modules if m.split(".")[0] in ("openai", "anthropic")]


# --------------------------------------------------------------------------- #
# Value forms added 31 Oct 2026: approximate amounts, times with a relation, month-relative dates
# --------------------------------------------------------------------------- #

def test_approximate_amounts_time_relations_and_month_dates_appear_and_render(catalog):
    approx, relations, month_dates = set(), set(), set()
    for i in range(600):
        a = catalog.sample(SlotType.AMOUNT_INR, "the bill", ENG, f"ap-{i}", EntityContext(domain="telecom"))
        if a.attributes.get("approx"):
            approx.add(a.attributes["approx"])
            assert a.attributes["style"] == "standard" and Decimal(a.value) >= 100 and a.surface.startswith(a.attributes["approx"] + " ")
        t = catalog.sample(SlotType.TIME, "the appointment", ENG, f"tm-{i}")
        if t.attributes.get("relation"):
            relations.add(t.attributes["relation"])
            assert t.surface.endswith({"after": "के बाद", "before": "से पहले", "around": "के आसपास"}[t.attributes["relation"]])
        d = catalog.sample(SlotType.DATE, "the due date", ENG, f"dt-{i}")
        if d.attributes["kind"] == "dom_month":
            month_dates.add(d.value.split(":")[0])
            assert d.surface.endswith("तारीख") and d.surface.split()[1] == "महीने" and 1 <= int(d.value.split(":")[1]) <= 28
    assert approx == {"करीब", "लगभग", "यही कोई"} and relations == {"after", "before", "around"} and month_dates == {"this", "next", "last"}


def test_approximate_amount_rerender_keeps_prefix_and_rejects_bad_forms(catalog):
    cv = next(c for c in (catalog.sample(SlotType.AMOUNT_INR, "the bill", ENG, f"ap2-{i}", EntityContext(domain="telecom")) for i in range(400))
              if c.attributes.get("approx"))
    out = catalog.rerender(cv, "2500")
    assert out.surface == f"{cv.attributes['approx']} दो हज़ार पाँच सौ रुपये"
    with pytest.raises(EntityRequestError):
        catalog.rerender(cv.model_copy(update={"attributes": {**cv.attributes, "approx": "बिलकुल"}}), "2500")
