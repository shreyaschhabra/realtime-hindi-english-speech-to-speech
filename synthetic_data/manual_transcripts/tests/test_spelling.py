import random
import re
from decimal import Decimal

import pytest

from recpipe.spelling import (
    ABOUT_PREFIXES,
    DigitReader,
    DigitStyle,
    HindiCalendar,
    HindiNumerals,
    SpellingError,
    about,
    approximate_range,
    verhoeff_check_digit,
    verhoeff_valid,
)

DEVANAGARI_WORDS = re.compile(r"^[ऀ-ॿ ]+$")  # Devanagari letters and spaces only: no digits, no Latin, no hyphens


# ---------------------------------------------------------------- number words
@pytest.mark.parametrize("n,expected", [
    (0, "शून्य"), (7, "सात"), (25, "पच्चीस"), (99, "निन्यानवे"), (100, "एक सौ"), (101, "एक सौ एक"),
    (18500, "अठारह हज़ार पाँच सौ"), (250000, "दो लाख पचास हज़ार"), (10**7, "एक करोड़"),
    (123456789, "बारह करोड़ चौंतीस लाख छप्पन हज़ार सात सौ नवासी"),
])
def test_number_words(n, expected):
    assert HindiNumerals.words(n) == expected


@pytest.mark.parametrize("bad", [-1, 10**11, True, 1.5, "7"])
def test_number_words_reject_bad_input(bad):
    with pytest.raises(SpellingError):
        HindiNumerals.words(bad)


def test_every_number_spells_to_plain_devanagari():
    rng = random.Random(7)
    sample = [*range(0, 300), *(rng.randrange(0, 10**9) for _ in range(500))]
    assert all(DEVANAGARI_WORDS.match(HindiNumerals.words(n)) for n in sample)


def test_the_zero_to_ninety_nine_table_has_one_distinct_word_per_number():
    table = HindiNumerals.ONES_TO_99
    assert len(table) == 100 and len(set(table)) == 100


@pytest.mark.parametrize("n,expected", [(1100, "ग्यारह सौ"), (2550, "पच्चीस सौ पचास"), (9999, "निन्यानवे सौ निन्यानवे"),
                                          (2000, None), (999, None), (10000, None)])
def test_hundreds_based_reading(n, expected):
    assert HindiNumerals.sau_based(n) == expected


@pytest.mark.parametrize("m,expected", [
    ("0.25", "पाव"), ("0.5", "आधा"), ("0.75", "पौन"), ("1.25", "सवा"), ("1.5", "डेढ़"), ("2.25", "सवा दो"), ("2.5", "ढाई"),
    ("2.75", "पौने तीन"), ("3.5", "साढ़े तीन"), ("3.75", "पौने चार"), ("4", None), ("1.1", None), ("0", None), ("100", None),
])
def test_quarter_prefixes(m, expected):
    assert HindiNumerals.quarter_prefix(Decimal(m)) == expected


@pytest.mark.parametrize("n,expected", [(250000, "ढाई लाख"), (150000, "डेढ़ लाख"), (125000, "सवा लाख"), (100000, None), (7, None)])
def test_colloquial_amounts(n, expected):
    assert HindiNumerals.colloquial_amount(n) == expected


def test_decimal_words_and_number_phrases():
    assert HindiNumerals.decimal_words(Decimal("7.5")) == "सात दशमलव पाँच"
    assert HindiNumerals.decimal_words(Decimal("12")) == "बारह"
    assert HindiNumerals.number_phrase(Decimal("250000"), "colloquial") == ("ढाई लाख", "colloquial")
    assert HindiNumerals.number_phrase(Decimal("250000"), "standard") == ("दो लाख पचास हज़ार", "standard")
    assert HindiNumerals.number_phrase(Decimal("3.75"), "standard") == ("पौने चार", "colloquial")
    assert HindiNumerals.number_phrase(Decimal("3.75"), "decimal") == ("तीन दशमलव सात पाँच", "decimal")
    assert HindiNumerals.number_phrase(Decimal("2.3"), "standard") == ("दो दशमलव तीन", "decimal")
    with pytest.raises(SpellingError):
        HindiNumerals.number_phrase(Decimal("-1"), "standard")


# ---------------------------------------------------------------- digit strings
def test_hindi_and_english_digit_names():
    assert DigitReader.read("9876543210", DigitStyle.HINDI_NAMES) == "नौ आठ सात छह पाँच चार तीन दो एक शून्य"
    assert DigitReader.read("98", DigitStyle.ENGLISH_NAMES) == "नाइन एट"
    assert DigitReader.read("0", DigitStyle.ENGLISH_NAMES) == "ज़ीरो"


def test_grouped_digits():
    assert DigitReader.read("1234", DigitStyle.GROUPED) == "बारह चौंतीस"
    assert DigitReader.read("1122", DigitStyle.GROUPED) == "डबल वन डबल टू"
    assert DigitReader.read("07", DigitStyle.GROUPED) == "ज़ीरो सात"
    assert DigitReader.read("123", DigitStyle.GROUPED) == "बारह तीन"


def test_english_grouped_digits():
    assert DigitReader.read("372948", DigitStyle.ENGLISH_GROUPED) == "थर्टी सेवन ट्वेंटी नाइन फोर्टी एट"
    assert DigitReader.read("10", DigitStyle.ENGLISH_GROUPED) == "टेन"
    assert DigitReader.read("19", DigitStyle.ENGLISH_GROUPED) == "नाइन्टीन"
    assert DigitReader.read("00", DigitStyle.ENGLISH_GROUPED) == "ज़ीरो ज़ीरो"
    assert DigitReader.read("05", DigitStyle.ENGLISH_GROUPED) == "ज़ीरो फाइव"
    assert DigitReader.read("20", DigitStyle.ENGLISH_GROUPED) == "ट्वेंटी"
    assert DigitReader.read("45", DigitStyle.ENGLISH_GROUPED) == "फोर्टी फाइव"


def test_letters_and_digits_mix():
    assert DigitReader.read("AB12", DigitStyle.HINDI_NAMES) == "ए बी एक दो"
    assert DigitReader.read("MH12AB1234", DigitStyle.HINDI_NAMES).startswith("एम एच एक दो ए बी")


@pytest.mark.parametrize("bad", ["ab12", "12 34", "12-34", "", "१२"])
def test_digit_reader_rejects_anything_but_capitals_and_digits(bad):
    with pytest.raises(SpellingError):
        DigitReader.read(bad, DigitStyle.HINDI_NAMES)


def test_every_style_produces_plain_devanagari_for_random_strings():
    rng = random.Random(11)
    for style in DigitStyle:
        for _ in range(200):
            digits = "".join(rng.choice("0123456789") for _ in range(rng.randrange(1, 13)))
            assert DEVANAGARI_WORDS.match(DigitReader.read(digits, style)), (style, digits)


# ---------------------------------------------------------------- calendar and clock
@pytest.mark.parametrize("hour,expected", [(3, "रात को"), (4, "सुबह"), (11, "सुबह"), (12, "दोपहर"), (15, "दोपहर"), (16, "शाम को"), (19, "शाम को"), (20, "रात को")])
def test_periods(hour, expected):
    assert HindiCalendar.period(hour) == expected


@pytest.mark.parametrize("hour,minute,expected", [
    (9, 0, "सुबह नौ बजे"), (9, 15, "सुबह सवा नौ बजे"), (9, 30, "सुबह साढ़े नौ बजे"), (13, 30, "दोपहर डेढ़ बजे"),
    (14, 30, "दोपहर ढाई बजे"), (9, 45, "सुबह पौने दस बजे"), (11, 45, "सुबह पौने बारह बजे"), (23, 45, "रात को पौने बारह बजे"),
])
def test_clock_forms(hour, minute, expected):
    assert HindiCalendar.clock(hour, minute, "clock") == (expected, "clock")


def test_odd_minutes_fall_back_to_baje_minute_and_bad_times_are_rejected():
    assert HindiCalendar.clock(9, 7, "clock") == ("सुबह नौ बजकर सात मिनट", "baje_minute")
    assert HindiCalendar.clock(9, 30, "baje_minute") == ("सुबह नौ बजकर तीस मिनट", "baje_minute")
    for bad in ((24, 0), (-1, 0), (9, 60)):
        with pytest.raises(SpellingError):
            HindiCalendar.clock(*bad, "clock")


def test_relative_and_absolute_dates_and_times():
    assert HindiCalendar.relative_weekday(2, "next") == "अगले बुधवार"
    assert HindiCalendar.relative_weekday(6, "last") == "पिछले रविवार"
    assert HindiCalendar.relative_weekday(0, "this") == "इस सोमवार"
    assert HindiCalendar.weekday_of_week(0, "next") == "अगले हफ़्ते सोमवार को"
    assert HindiCalendar.day_of_month(15, "next") == "अगले महीने की पंद्रह तारीख"
    assert HindiCalendar.day_of_month(1, "this") == "इस महीने की पहली तारीख"
    assert HindiCalendar.absolute_date(15, 10) == "पंद्रह अक्टूबर"
    assert HindiCalendar.absolute_date(1, 1) == "पहली जनवरी"
    assert HindiCalendar.relative_time(17, 0, "after") == "शाम को पाँच बजे के बाद"
    assert HindiCalendar.relative_time(9, 30, "around") == "सुबह साढ़े नौ बजे के आसपास"
    assert HindiCalendar.relative_time(11, 0, "before") == "सुबह ग्यारह बजे से पहले"


@pytest.mark.parametrize("call", [
    lambda: HindiCalendar.relative_weekday(7, "next"), lambda: HindiCalendar.relative_weekday(1, "soon"),
    lambda: HindiCalendar.weekday_of_week(1, "never"), lambda: HindiCalendar.day_of_month(0, "next"),
    lambda: HindiCalendar.day_of_month(32, "next"), lambda: HindiCalendar.day_of_month(5, "later"),
    lambda: HindiCalendar.absolute_date(31, 13), lambda: HindiCalendar.relative_time(9, 0, "while"),
])
def test_bad_calendar_requests_are_rejected(call):
    with pytest.raises(SpellingError):
        call()


def test_every_calendar_phrase_is_plain_devanagari():
    for wd in range(7):
        for when in ("next", "this", "last"):
            assert DEVANAGARI_WORDS.match(HindiCalendar.relative_weekday(wd, when))
            assert DEVANAGARI_WORDS.match(HindiCalendar.weekday_of_week(wd, when))
    for day in range(1, 32):
        for when in ("next", "this", "last"):
            assert DEVANAGARI_WORDS.match(HindiCalendar.day_of_month(day, when))
    for hour in range(24):
        for minute in (0, 5, 15, 30, 45):
            for rel in ("after", "before", "around"):
                assert DEVANAGARI_WORDS.match(HindiCalendar.relative_time(hour, minute, rel))


# ---------------------------------------------------------------- approximations
def test_about_values():
    assert about(500) == "करीब पाँच सौ"
    assert about(500, "यही कोई") == "यही कोई पाँच सौ"
    assert set(ABOUT_PREFIXES) == {"करीब", "लगभग", "यही कोई"}
    with pytest.raises(SpellingError):
        about(500, "ज़रूर")


@pytest.mark.parametrize("low,high,expected", [
    (2000, 3000, "दो तीन हज़ार"), (10, 12, "दस बारह"), (500, 600, "पाँच छह सौ"), (200000, 300000, "दो तीन लाख"),
    (20000, 30000, "बीस तीस हज़ार"), (2, 3, "दो तीन"),
])
def test_approximate_ranges(low, high, expected):
    assert approximate_range(low, high) == expected


@pytest.mark.parametrize("low,high", [(3, 3), (3, 7), (10, 25), (0, 5), (5, 3), (1500, 2000), (150, 250)])
def test_ranges_that_cannot_be_said_naturally_are_refused(low, high):
    with pytest.raises(SpellingError):
        approximate_range(low, high)


# ---------------------------------------------------------------- check digits
def test_verhoeff_matches_the_published_test_vector():
    assert verhoeff_check_digit("236") == "3"
    assert verhoeff_valid("2363") and not verhoeff_valid("2364")


def test_verhoeff_check_digit_always_makes_a_valid_number():
    rng = random.Random(3)
    for _ in range(300):
        body = "".join(rng.choice("0123456789") for _ in range(11))
        assert verhoeff_valid(body + verhoeff_check_digit(body))


def test_any_single_digit_change_breaks_a_verhoeff_number():
    rng = random.Random(5)
    body = "".join(rng.choice("23456789") for _ in range(11))
    good = body + verhoeff_check_digit(body)
    for i in range(len(good)):
        for d in "0123456789":
            if d != good[i]:
                assert not verhoeff_valid(good[:i] + d + good[i + 1:])
