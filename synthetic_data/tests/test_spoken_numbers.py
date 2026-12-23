"""Spoken-number reading for created values (1 Nov 2026): Hindi, English and mixed number words, decimals, ordinals, dates, times, units."""
from pathlib import Path

import pytest

from sdg.entities import EntityCatalog
from sdg.models import DigitStyle, SlotType as T

RES = Path(__file__).resolve().parents[1] / "data" / "resources"
CASES = [
    (T.AMOUNT_INR, "फाइव थाउज़ेंड रुपीज़", "five thousand rupees", "5000"), (T.AMOUNT_INR, "टू थाउज़ेंड फाइव हंड्रेड रुपये", "two thousand five hundred rupees", "2500"),
    (T.AMOUNT_INR, "पाँच थाउज़ेंड रुपये", "five thousand rupees", "5000"), (T.AMOUNT_INR, "डेढ़ लाख रुपये", "one lakh fifty thousand rupees", "150000"),
    (T.AMOUNT_INR, "ट्वेंटी फाइव लाख रुपये", "twenty five lakh rupees", "2500000"), (T.AMOUNT_INR, "दो करोड़ रुपये", "two crore rupees", "20000000"),
    (T.PERCENTAGE, "सेवन पॉइंट फाइव परसेंट", "x", "7.5"), (T.PERCENTAGE, "साढ़े सात प्रतिशत", "x", "7.5"), (T.PERCENTAGE, "दो दशमलव पाँच फ़ीसदी", "x", "2.5"),
    (T.COUNT_OR_ORDINAL, "तीसरी", "x", "3"), (T.COUNT_OR_ORDINAL, "पंद्रहवीं", "x", "15"), (T.COUNT_OR_ORDINAL, "ट्वेंटी फर्स्ट", "x", "21"),
    (T.COUNT_OR_ORDINAL, "बयालीस", "x", "42"), (T.COUNT_OR_ORDINAL, "फिफ्टी", "x", "50"),
    (T.DATE, "फिफ्टीन्थ ऑगस्ट", "x", "--08-15"), (T.DATE, "ऑगस्ट फिफ्टीन", "x", "--08-15"), (T.DATE, "पंद्रह अगस्त दो हज़ार छब्बीस", "x", "2026-08-15"),
    (T.DATE, "टेन्थ जनवरी ट्वेंटी ट्वेंटी सिक्स", "x", "2026-01-10"), (T.DATE, "पहली तारीख", "x", "1"), (T.DATE, "अगले महीने की दस तारीख", "x", "next:10"),
    (T.DATE, "अगले सोमवार", "x", "next:mon"), (T.DATE, "नेक्स्ट मंडे", "x", "next:mon"), (T.DATE, "कल", "x", "+1d"),
    (T.TIME, "शाम छह बजे", "x", "18:00"), (T.TIME, "सुबह पौने ग्यारह बजे", "x", "10:45"), (T.TIME, "दोपहर एक बजकर बीस मिनट", "x", "13:20"),
    (T.TIME, "ढाई बजे", "x", "02:30"), (T.TIME, "टेन थर्टी", "x", "10:30"), (T.TIME, "सेवन फिफ्टीन पी एम", "x", "19:15"),
    (T.TIME, "नाइन ओ क्लॉक", "x", "09:00"), (T.TIME, "रात को ग्यारह बजे", "x", "23:00"), (T.TIME, "रात को दो बजे", "x", "02:00"), (T.TIME, "दोपहर बारह बजे", "x", "12:00"),
]
UNITS = [("टू केजी", "2 kg"), ("पाँच सौ एमएल", "500 ml"), ("डेढ़ किलो", "1.5 kg"), ("बत्तीस इंच", "32 inch"), ("दस कनाल", "10 kanal"), ("चार मरले", "4 marla"),
         ("बीस गुंठे", "20 guntha"), ("पचास सेंट", "50 cent"), ("सौ वर्ग गज", "100 sqyard"), ("एक सौ दो डिग्री", "102 degree"), ("टू पॉइंट फाइव एचपी", "2.5 hp"),
         ("पाँच सौ दिरहम", "500 aed"), ("थ्री हंड्रेड डॉलर्स", "300 usd"), ("तीन हफ़्ते", "3 week"), ("पैंतीस साल", "35 year"), ("दो स्ट्रिप", "2 strip"),
         ("फाइव थाउज़ेंड एमएएच", "5000 mah"), ("साठ किलोमीटर प्रति घंटा", "60 kmph"), ("एक सौ पचास सीसी", "150 cc"), ("सवा तोला", "1.25 tola"),
         ("तीन कट्ठा जमीन", "3 katha"), ("टेन जीबी", "10 gb"), ("छह डिसमिल", "6 decimal"), ("स्क्वायर फ़ीट", None)]


@pytest.fixture(scope="module")
def catalog():
    return EntityCatalog.from_directory(RES)


@pytest.mark.parametrize("slot_type,surface,gloss,want", CASES)
def test_created_values_read(catalog, slot_type, surface, gloss, want):
    assert catalog._created_canonical(slot_type, surface, gloss, DigitStyle.HINDI_NAMES).value == want


@pytest.mark.parametrize("surface,want", UNITS)
def test_units_read_in_hindi_and_english(catalog, surface, want):
    if want is None:
        with pytest.raises(Exception):
            catalog._created_canonical(T.QUANTITY_UNIT, surface, "x", DigitStyle.HINDI_NAMES)  # a unit without a number is not a quantity
        return
    assert catalog._created_canonical(T.QUANTITY_UNIT, surface, "x", DigitStyle.HINDI_NAMES).value == want


def test_every_unit_renders_from_the_catalog(catalog):
    for u in catalog.resources.numerics.quantity_units:
        cv = catalog.sample(T.QUANTITY_UNIT, u.keywords[0], DigitStyle.HINDI_NAMES, "s-" + u.key)
        assert catalog.rerender(cv, cv.value).surface == cv.surface


def test_amount_gloss_must_match(catalog):
    with pytest.raises(Exception):
        catalog._created_canonical(T.AMOUNT_INR, "फाइव थाउज़ेंड रुपीज़", "four thousand rupees", DigitStyle.HINDI_NAMES)
