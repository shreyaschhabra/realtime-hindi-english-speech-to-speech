"""Stage 4 value generation: the entity catalog and hard-case builder (ARCHITECTURE.md §8.1-8.2).

A brief may name a catalog id, or a new Devanagari surface when no row fits. This module does not
call a model. Every other value is sampled from a seed, and the same arguments always return the
same value. A sampled value is one sample step (canonical value + style attributes) followed by one
render step (canonical value -> Devanagari surface), so a value can be re-rendered later
(``EntityCatalog.rerender``) and a hard case can build a *wrong* value in the same style.

Curated name / place / lexicon / numeric resources live in ``data/resources/*.yaml``.
Unsupported requests raise :class:`UnsupportedEntityFormat`; nothing is faked.
"""

from __future__ import annotations

import calendar
import hashlib
import random
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date as Date
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from pydantic import ConfigDict, Field, ValidationError, field_validator

from sdg.models import (
    COMPARATORS_BY_TYPE,
    CONSEQUENTS_BY_TYPE,
    CORRECTION_KINDS_BY_TYPE,
    LIST_SLOT_ORDER,
    LIST_SLOT_TYPES,
    REPAIRABLE_SLOT_TYPES,
    BriefEntity,
    CanonicalValue,
    ConditionSpec,
    Contract,
    CorrectionKind,
    DigitStyle,
    EntityContext,
    EntitySlot,
    Gender,
    HardCaseSpec,
    HardCaseType,
    NegatedAction,
    NegationSpec,
    Position,
    SlotPlan,
    SlotType,
)

from sdg import spoken_numbers as SN  # noqa: E402  (spoken Hindi + English numbers, ordinals, decimals; 1 Nov 2026)

CATALOG_VERSION = "entity-catalog-v1"
DEVANAGARI_SURFACE = re.compile(r"^[ऀ-ॿ][ऀ-ॿ \-]*$")

# Scales, colloquial multipliers, and spellings outside HindiNumerals.ONES_TO_99. The 0-99 table
# itself is added in _spoken_number_words, so grouped forms such as सैंतीस and पैंतीस count.
_NUMBER_EXTRA = frozenset(
    "पांच छे छः पन्द्रह सौ हज़ार हजार लाख करोड़ साढ़े सवा पौने ढाई डेढ़ आधा पाव जीरो ज़ीरो".split()
)
_EN_NUMBER = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
    "hundred thousand lakh crore half".split()
)
_RUPEE = frozenset({"रुपया", "रुपये", "रुपए", "रुपैया", "रुपीज़", "रुपीस", "रुपी"})
_MONTH = frozenset(
    "जनवरी फ़रवरी फरवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर सितम्बर अक्टूबर अक्तूबर "
    "नवंबर नवम्बर दिसंबर दिसम्बर".split()
)
_RELATIVE_DAY = frozenset({"आज", "कल", "परसों", "परसो", "टुडे", "टुमॉरो", "टुमारो", "येस्टरडे"})
_UNIT = frozenset("किलो किलोग्राम लीटर ग्राम मीटर क्विंटल बोरी दर्जन पीस नग एकड़ बीघा".split())
_CODE_EXTRA = frozenset({"नंबर", "संख्या", "टोकन", "कोड", "पिन", "ओटीपी"})


def _language(info: dict) -> str:
    """Which number words a created value used: hindi, english or mixed."""
    if info.get("english") and info.get("hindi"):
        return "mixed"
    return "english" if info.get("english") else "hindi"


def _fold_zero(word: str) -> str:
    """जीरो and the reader's ज़ीरो are the same spoken zero."""
    return "ज़ीरो" if word == "जीरो" else word


def _spoken_number_words() -> frozenset[str]:
    return frozenset(HindiNumerals.ONES_TO_99) | _NUMBER_EXTRA | SN.number_words()


def _month_words() -> frozenset[str]:
    return frozenset(_MONTH) | frozenset(_MONTH_INDEX) | frozenset(SN.MONTH_INDEX)


def _unit_words(units: tuple[str, ...]) -> frozenset[str]:
    words = set(_UNIT)
    for unit in units:
        words.update(unit.split())
    return frozenset(words | {w.replace("\u093c", "") for w in words})  # with and without nukta


def _require_spoken_value(
    slot_type: SlotType, surface: str, gloss: str, units: tuple[str, ...] = (),
) -> None:
    """Reject a created amount, date, time or code that is a description rather than the spoken value."""
    words = surface.split()
    word_set = set(words)
    gloss_words = set(gloss.lower().replace("-", " ").split())  # forty-two (140 h run, 1 Nov 2026)
    hi_numbers = {w for w in word_set if w in _spoken_number_words() or SN._ordinal_root(w) is not None}  # incl. पंद्रहवीं
    en_numbers = gloss_words & _EN_NUMBER

    def bad(reason: str) -> None:
        raise EntityRequestError(f"{slot_type.value} surface {surface!r} is not a spoken value: {reason}")

    if slot_type is SlotType.AMOUNT_INR:
        if not (hi_numbers and word_set & _RUPEE):
            bad("an amount is a sum plus रुपये")
        if "rupee" not in gloss.lower() and "rupees" not in gloss.lower():
            bad("the gloss must say rupee or rupees")
        if not en_numbers:
            bad("the gloss must name the same number in English words")
        for hindi, english in (("हज़ार", "thousand"), ("हजार", "thousand"), ("सौ", "hundred"), ("लाख", "lakh"), ("करोड़", "crore"),
                               ("थाउज़ेंड", "thousand"), ("थाउजेंड", "thousand"), ("हंड्रेड", "hundred")):
            if hindi in word_set and english not in gloss_words:
                bad(f"the Hindi has {hindi}, so the gloss must say {english}")
    elif slot_type is SlotType.DATE:
        year_only = bool(word_set) and word_set <= _spoken_number_words() and ("सौ" in word_set or "हज़ार" in word_set or "हजार" in word_set)
        relative_period = len(words) == 2 and words[0] in SN.NEXT_WORDS and words[1] in {"हफ्ते", "हफ़्ते", "सप्ताह", "महीने", "साल", "वर्ष", "वीक", "मंथ", "ईयर"}
        if not (word_set & _month_words() or word_set & _RELATIVE_DAY or word_set & set(SN.WEEKDAYS) or "तारीख" in word_set or year_only
                or relative_period):
            bad("a date is a day: a day and a month, N तारीख, a weekday, or आज, कल, परसों")
    elif slot_type is SlotType.TIME:
        english_clock = word_set & {"क्लॉक", "एएम", "पीएम"} or ("ए" in word_set and "एम" in word_set) or ("पी" in word_set and "एम" in word_set)
        clock_words = word_set - {"सुबह", "दोपहर", "शाम", "रात", "को", "आज", "कल", "परसों", "बाद", "मिनट", "मिनिट", "घंटे", "घंटा", "सेकंड"}  # सुबह टेन थर्टी (pilot, 1 Nov 2026)
        if "बजे" not in word_set and "बजकर" not in word_set and not english_clock and not (clock_words and clock_words <= _spoken_number_words()):
            bad("a time is a clock time with बजे, or an English clock time (टेन थर्टी, सेवन ओ क्लॉक, नाइन ए एम)")
        if not hi_numbers:
            bad("a time names the hour")
        if word_set & {"घंटी", "वाली", "समय"}:
            bad("name the clock time, not the event")
    elif slot_type is SlotType.QUANTITY_UNIT:
        if not hi_numbers or not (word_set & _unit_words(units)):
            bad("a quantity is a number plus a unit")
    elif slot_type is SlotType.PERCENTAGE:
        if not hi_numbers or not (word_set & PERCENT_WORDS):
            bad("a percentage is a number plus प्रतिशत")
        if "percent" not in gloss.lower():
            bad("the gloss must say percent")
    elif slot_type in (SlotType.PHONE_NUMBER, SlotType.REFERENCE_ID, SlotType.OTP_CODE, SlotType.PIN_CODE):
        spoken_ok = (_spoken_number_words() | set(DigitReader.ENGLISH) | set(DigitReader.EN_TEENS)
                     | {w for w in DigitReader.EN_TENS if w} | {"डबल", "जीरो"})
        extra = word_set - spoken_ok - _CODE_EXTRA
        if extra or not (word_set - _CODE_EXTRA):
            bad("speak the digits as words")
    elif slot_type is SlotType.COUNT_OR_ORDINAL:
        if not hi_numbers or len(words) > 4:
            bad("a count is a short number")
PERCENT_WORDS = frozenset({"प्रतिशत", "परसेंट", "पर्सेंट", "परसेन्ट", "फ़ीसद", "फीसद", "फ़ीसदी", "फीसदी"})
QUARTER = Decimal("0.25")
MAX_AMOUNT = 10**9  # rupees; 100 crore

# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class EntityError(ValueError):
    """Base class for entity-catalog failures."""


class UnsupportedEntityFormat(EntityError):
    """The requested entity format is not supported; nothing was generated."""


class EntityRequestError(EntityError):
    """The request itself is malformed (bad seed, hint, style, region ...)."""


class ResourceError(EntityError):
    """A curated resource file is missing or invalid."""


# --------------------------------------------------------------------------- #
# Hindi numerals, digit names, calendar and clock words
# --------------------------------------------------------------------------- #


class HindiNumerals:
    """Hindi number words. One canonical spelling per number (``SPELLING_VERSION``).

    The 0-99 table is irregular and hand-written; larger numbers are composed with
    करोड़ / लाख / हज़ार / सौ in the Indian grouping. Colloquial forms (डेढ़, ढाई, सवा, साढ़े,
    पौने, पाव, आधा) are produced only for exact quarter multiples; otherwise ``None``.
    """

    SPELLING_VERSION = "numerals-v0"
    ONES_TO_99: tuple[str, ...] = (
        "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
        "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
        "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
        "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
        "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
        "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
        "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
        "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी",
        "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
        "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
    )
    SCALES: tuple[tuple[int, str], ...] = ((10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ"))
    MAX_EXCLUSIVE = 10**11

    @classmethod
    def words(cls, n: int) -> str:
        """Standard words, e.g. 18500 -> अठारह हज़ार पाँच सौ."""
        if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n < cls.MAX_EXCLUSIVE:
            raise EntityRequestError(f"cannot spell {n!r}: need an int in [0, {cls.MAX_EXCLUSIVE})")
        if n < 100:
            return cls.ONES_TO_99[n]
        parts: list[str] = []
        crore, rem = divmod(n, 10**7)
        if crore:
            parts.append(f"{cls.words(crore)} करोड़")
        lakh, rem = divmod(rem, 10**5)
        if lakh:
            parts.append(f"{cls.ONES_TO_99[lakh]} लाख")
        thousand, rem = divmod(rem, 1000)
        if thousand:
            parts.append(f"{cls.ONES_TO_99[thousand]} हज़ार")
        hundred, rem = divmod(rem, 100)
        if hundred:
            parts.append(f"{cls.ONES_TO_99[hundred]} सौ")
        if rem:
            parts.append(cls.ONES_TO_99[rem])
        return " ".join(parts)

    @classmethod
    def sau_based(cls, n: int) -> str | None:
        """Hundreds-based reading for 1100-9999: 1100 -> ग्यारह सौ, 2550 -> पच्चीस सौ पचास."""
        if not 1100 <= n <= 9999 or n % 1000 == 0:
            return None
        hundreds, rem = divmod(n, 100)
        text = f"{cls.ONES_TO_99[hundreds]} सौ"
        return f"{text} {cls.ONES_TO_99[rem]}" if rem else text

    @classmethod
    def quarter_prefix(cls, m: Decimal) -> str | None:
        """Colloquial multiplier for a non-integer quarter multiple (1.5 -> डेढ़, 2.75 -> पौने तीन)."""
        if m <= 0 or m >= 100 or (m * 4) % 1 != 0 or m % 1 == 0:
            return None
        whole = int(m)
        frac = m - whole
        if frac == Decimal("0.25"):
            return "पाव" if whole == 0 else ("सवा" if whole == 1 else f"सवा {cls.ONES_TO_99[whole]}")
        if frac == Decimal("0.5"):
            return {0: "आधा", 1: "डेढ़", 2: "ढाई"}.get(whole) or f"साढ़े {cls.ONES_TO_99[whole]}"
        if whole + 1 >= 100:
            return None
        return "पौन" if whole == 0 else f"पौने {cls.ONES_TO_99[whole + 1]}"

    @classmethod
    def colloquial_amount(cls, n: int) -> str | None:
        """Colloquial reading of an integer such as 250000 -> ढाई लाख, or None if it has none."""
        for unit, word in cls.SCALES:
            m = Decimal(n) / unit
            if m < Decimal("1.25") or m >= 100:
                continue
            prefix = cls.quarter_prefix(m)
            if prefix is None:
                return None  # largest usable unit gives no fractional form
            return f"{prefix} {word}"
        return None

    @classmethod
    def decimal_words(cls, value: Decimal) -> str:
        """Non-negative decimal as words, e.g. 7.5 -> सात दशमलव पाँच."""
        text = format(value.normalize(), "f")
        whole, _, frac = text.partition(".")
        if not frac:
            return cls.words(int(whole))
        return f"{cls.words(int(whole))} दशमलव " + " ".join(DigitReader.HINDI[int(d)] for d in frac)

    @classmethod
    def number_phrase(cls, q: Decimal, style: str, *, fractions: bool = True, pav: bool = True) -> tuple[str, str]:
        """Spell ``q``; returns ``(phrase, style used)``.

        ``style`` is ``standard`` | ``colloquial`` | ``decimal``. Integers use the colloquial form
        (250000 -> ढाई लाख) only on request. A non-integer quarter multiple is always read with
        its Hindi multiplier (3.75 -> पौने चार) unless ``decimal`` is requested; any other
        decimal is read with दशमलव.
        """
        if q < 0:
            raise EntityRequestError("negative numbers are not supported")
        if q % 1 == 0:
            if style == "colloquial":
                text = cls.colloquial_amount(int(q))
                if text:
                    return text, "colloquial"
            return cls.words(int(q)), "standard"
        if style != "decimal" and fractions and (q * 4) % 1 == 0 and (pav or q >= 1 or q == Decimal("0.5")):
            prefix = cls.quarter_prefix(q)
            if prefix:
                return prefix, "colloquial"
        return cls.decimal_words(q), "decimal"


class DigitReader:
    """Reads digit strings and letters aloud in Devanagari for the three digit styles."""

    ENGLISH = ("ज़ीरो", "वन", "टू", "थ्री", "फोर", "फाइव", "सिक्स", "सेवन", "एट", "नाइन")
    HINDI = ("शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ")
    LETTERS = {
        "A": "ए", "B": "बी", "C": "सी", "D": "डी", "E": "ई", "F": "एफ", "G": "जी", "H": "एच", "I": "आई",
        "J": "जे", "K": "के", "L": "एल", "M": "एम", "N": "एन", "O": "ओ", "P": "पी", "Q": "क्यू", "R": "आर",
        "S": "एस", "T": "टी", "U": "यू", "V": "वी", "W": "डब्ल्यू", "X": "एक्स", "Y": "वाई", "Z": "ज़ेड",
    }

    @classmethod
    def read(cls, text: str, style: DigitStyle) -> str:
        """Read an alphanumeric string. Letters use English letter names in every style."""
        if not re.fullmatch(r"[A-Z0-9]+", text):
            raise EntityRequestError(f"only upper-case letters and digits can be read aloud, got {text!r}")
        tokens: list[str] = []
        for run in re.findall(r"\d+|[A-Z]+", text):
            if run[0].isalpha():
                tokens.extend(cls.LETTERS[c] for c in run)
            else:
                tokens.append(cls._digits(run, style))
        return " ".join(tokens)

    @classmethod
    def _digits(cls, run: str, style: DigitStyle) -> str:
        if style is DigitStyle.ENGLISH_NAMES:
            return " ".join(cls.ENGLISH[int(d)] for d in run)
        if style is DigitStyle.HINDI_NAMES:
            return " ".join(cls.HINDI[int(d)] for d in run)
        if style is DigitStyle.ENGLISH_GROUPED:
            return " ".join(cls._english_pair(run[i:i + 2]) for i in range(0, len(run), 2))
        out = []
        for i in range(0, len(run), 2):
            chunk = run[i : i + 2]
            if len(chunk) == 1:
                out.append(cls.HINDI[int(chunk)])
            elif chunk[0] == chunk[1]:
                out.append(f"डबल {cls.ENGLISH[int(chunk[0])]}")
            elif chunk[0] == "0":
                out.append(f"ज़ीरो {cls.HINDI[int(chunk[1])]}")
            else:
                out.append(HindiNumerals.ONES_TO_99[int(chunk)])
        return " ".join(out)

    # English two-digit groups. Teens and tens are words, not digit-by-digit.
    EN_TEENS = (
        "टेन", "इलेवन", "ट्वेल्व", "थर्टीन", "फोर्टीन", "फिफ्टीन", "सिक्सटीन", "सेवेन्टीन", "एटीन", "नाइन्टीन",
    )
    EN_TENS = ("", "", "ट्वेंटी", "थर्टी", "फोर्टी", "फिफ्टी", "सिक्सटी", "सेवेंटी", "एटी", "नाइंटी")

    @classmethod
    def _english_pair(cls, chunk: str) -> str:
        if len(chunk) == 1:
            return cls.ENGLISH[int(chunk)]
        n = int(chunk)
        if n < 10:
            return "ज़ीरो ज़ीरो" if n == 0 else f"ज़ीरो {cls.ENGLISH[n]}"
        if n < 20:
            return cls.EN_TEENS[n - 10]
        tens, ones = divmod(n, 10)
        return cls.EN_TENS[tens] if ones == 0 else f"{cls.EN_TENS[tens]} {cls.ENGLISH[ones]}"


class HindiCalendar:
    """Month, weekday, date and clock phrases."""

    MONTHS = ("जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर")
    WHEN_MONTH = {"next": "अगले महीने", "this": "इस महीने", "last": "पिछले महीने"}
    WEEKDAYS = ("सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार")
    WEEKDAY_CODES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
    LEAP_YEAR = 2024  # day-month values without a year are validated against a leap year

    @classmethod
    def day_phrase(cls, day: int) -> str:
        return "पहली" if day == 1 else HindiNumerals.words(day)

    @classmethod
    def period(cls, hour: int) -> str:
        if 4 <= hour < 12:
            return "सुबह"
        if 12 <= hour < 16:
            return "दोपहर"
        if 16 <= hour < 20:
            return "शाम को"
        return "रात को"

    @classmethod
    def clock(cls, hour: int, minute: int, style: str) -> tuple[str, str]:
        """Return ``(phrase, style used)``; ``clock`` falls back to ``baje_minute`` for odd minutes."""
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise EntityRequestError(f"invalid time {hour}:{minute}")
        h12 = hour % 12 or 12
        h12_words = HindiNumerals.ONES_TO_99[h12]
        period = cls.period(hour)
        if style == "clock" and minute in (0, 15, 30, 45):
            if minute == 0:
                body = f"{h12_words} बजे"
            elif minute == 15:
                body = f"सवा {h12_words} बजे"
            elif minute == 30:
                body = {1: "डेढ़ बजे", 2: "ढाई बजे"}.get(h12) or f"साढ़े {h12_words} बजे"
            else:
                body = f"पौने {HindiNumerals.ONES_TO_99[(hour + 1) % 12 or 12]} बजे"
            return f"{period} {body}", "clock"
        body = f"{h12_words} बजे" if minute == 0 else f"{h12_words} बजकर {HindiNumerals.words(minute)} मिनट"
        return f"{period} {body}", "baje_minute"


_HI_SMALL = {word: i for i, word in enumerate(HindiNumerals.ONES_TO_99)}
_HI_SCALE = {"सौ": 100, "हज़ार": 1000, "लाख": 100_000, "करोड़": 10_000_000}
_MONEY_WORDS = frozenset({"रुपया", "रुपये", "रुपए", "रुपैया", "रुपीज़", "रुपीस", "रुपी", "पैसे"})
_MONTH_INDEX = {name: i + 1 for i, name in enumerate(HindiCalendar.MONTHS)}
_MONTH_INDEX.update({
    "फरवरी": 2, "सितम्बर": 9, "सितंबर": 9, "अक्तूबर": 10,
    "नवम्बर": 11, "नवंबर": 11, "दिसम्बर": 12, "दिसंबर": 12,
})
_RELATIVE = {"आज": "0d", "कल": "+1d", "परसों": "+2d", "परसो": "+2d", "टुडे": "0d", "टुमॉरो": "+1d", "टुमारो": "+1d", "येस्टरडे": "-1d"}
_EN_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_EN_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_EN_SCALE = {"hundred": 100, "thousand": 1000, "lakh": 100000, "crore": 10000000}
_EN_SKIP = frozenset({"and", "a", "of", "the", "rupee", "rupees", "percent", "in"})


def _hindi_words(text: str) -> list[str]:
    return text.replace("हजार", "हज़ार").replace("पांच", "पाँच").split()


def _parse_hindi_number(words: list[str]) -> tuple[Decimal, list[str]]:
    """A Hindi number at the start of ``words``, and whatever follows it."""
    if not words:
        raise ValueError("no number")
    i = 0
    head: Decimal | None = None
    if words[0] == "डेढ़":
        head, i = Decimal("1.5"), 1
    elif words[0] == "ढाई":
        head, i = Decimal("2.5"), 1
    elif words[0] == "आधा":
        head, i = Decimal("0.5"), 1
    elif words[0] == "साढ़े" and len(words) > 1 and words[1] in _HI_SMALL:
        head, i = Decimal(_HI_SMALL[words[1]]) + Decimal("0.5"), 2
    elif words[0] == "सवा":
        if len(words) > 1 and words[1] in _HI_SMALL:
            head, i = Decimal(_HI_SMALL[words[1]]) + Decimal("0.25"), 2
        else:
            head, i = Decimal("1.25"), 1
    elif words[0] == "पौने" and len(words) > 1 and words[1] in _HI_SMALL:
        head, i = Decimal(_HI_SMALL[words[1]]) - Decimal("0.25"), 2
    if head is not None:
        if i < len(words) and words[i] in _HI_SCALE:
            return head * _HI_SCALE[words[i]], words[i + 1:]
        return head, words[i:]
    total = Decimal(0)
    current = Decimal(0)
    seen = False
    while i < len(words):
        word = words[i]
        if word in _HI_SMALL:
            current += _HI_SMALL[word]
            seen = True
            i += 1
        elif word in _HI_SCALE:
            if current == 0:
                current = Decimal(1)
            current *= _HI_SCALE[word]
            seen = True
            i += 1
            if _HI_SCALE[word] >= 1000:
                total += current
                current = Decimal(0)
        else:
            break
    if not seen:
        raise ValueError("no number")
    return total + current, words[i:]


def _digits_from_words(words: list[str], style: DigitStyle) -> str | None:
    """Invert :meth:`DigitReader.read` for one style. ``None`` when the words are another style."""
    words = [_fold_zero(word) for word in words]
    if not words:
        return None
    try:
        if style is DigitStyle.HINDI_NAMES:
            return "".join(str(DigitReader.HINDI.index(w)) for w in words)
        if style is DigitStyle.ENGLISH_NAMES:
            return "".join(str(DigitReader.ENGLISH.index(w)) for w in words)
    except ValueError:
        return None
    out: list[str] = []
    i = 0
    teens = {word: n for n, word in enumerate(DigitReader.EN_TEENS, start=10)}
    tens = {word: n * 10 for n, word in enumerate(DigitReader.EN_TENS) if word}
    while i < len(words):
        word = words[i]
        if style is DigitStyle.GROUPED:
            if word == "डबल" and i + 1 < len(words) and words[i + 1] in DigitReader.ENGLISH:
                out.append(str(DigitReader.ENGLISH.index(words[i + 1])) * 2)
                i += 2
                continue
            if word == "ज़ीरो" and i + 1 < len(words) and words[i + 1] in DigitReader.HINDI:
                out.append("0" + str(DigitReader.HINDI.index(words[i + 1])))
                i += 2
                continue
            if word in DigitReader.HINDI:
                out.append(str(DigitReader.HINDI.index(word)))
                i += 1
                continue
            if word in _HI_SMALL:
                out.append(f"{_HI_SMALL[word]:02d}")
                i += 1
                continue
            return None
        if word == "ज़ीरो" and i + 1 < len(words) and words[i + 1] in DigitReader.ENGLISH:
            nxt = DigitReader.ENGLISH.index(words[i + 1])
            out.append(f"0{nxt}")
            i += 2
            continue
        if word in teens:
            out.append(f"{teens[word]:02d}")
            i += 1
            continue
        if word in tens:
            # "नाइंटी" is 90. The next "ज़ीरो" starts the following pair (06), it is not the ones digit.
            n = tens[word]
            if i + 1 < len(words) and words[i + 1] in DigitReader.ENGLISH and words[i + 1] != "ज़ीरो":
                n += DigitReader.ENGLISH.index(words[i + 1])
                i += 2
            else:
                i += 1
            out.append(f"{n:02d}")
            continue
        if word in DigitReader.ENGLISH:
            out.append(str(DigitReader.ENGLISH.index(word)))
            i += 1
            continue
        return None
    return "".join(out)


def _code_format(slot_type: SlotType, digits: str) -> str | None:
    if slot_type is SlotType.PHONE_NUMBER:
        for fmt in ("phone10", "landline10", "landline11"):
            if ID_FORMATS[fmt].fullmatch(digits):
                return fmt
        return None
    if slot_type is SlotType.OTP_CODE:
        if ID_FORMATS["otp6"].fullmatch(digits):
            return "otp6"
        return "otp4" if ID_FORMATS["otp4"].fullmatch(digits) else None
    if slot_type is SlotType.PIN_CODE:
        if ID_FORMATS["pin4"].fullmatch(digits):
            return "pin4"
        if ID_FORMATS["postal6"].fullmatch(digits):
            return "postal6"
        return "pin6" if ID_FORMATS["pin6"].fullmatch(digits) else None
    for fmt in ("token3", "slip6", "cheque6", "id10", "txn12", "land"):
        if ID_FORMATS[fmt].fullmatch(digits):
            return fmt
    return None


def _parse_english_number(text: str) -> int:
    """The number an English gloss names. Reads "one and a half lakh", "two point five lakh", "fifteen hundred", "rupees only", "Rs"
    (1 Nov 2026). Returns an int when the value is whole (amounts are whole rupees)."""
    words = [w for w in text.lower().replace("-", " ").split() if w not in _EN_SKIP and w not in ("only", "rs", "inr", "rupee", "rupees", "and")]
    words = [{"lakhs": "lakh", "crores": "crore", "thousands": "thousand", "hundreds": "hundred"}.get(w, w) for w in words]
    total, current, frac, seen = Decimal(0), Decimal(0), Decimal(0), False
    i = 0
    while i < len(words):
        w = words[i]
        if w in _EN_ONES:
            current += _EN_ONES[w]
        elif w in _EN_TENS:
            current += _EN_TENS[w]
        elif w == "point" and i + 1 < len(words) and words[i + 1] in _EN_ONES:
            digits = []
            while i + 1 < len(words) and words[i + 1] in _EN_ONES and _EN_ONES[words[i + 1]] < 10:
                digits.append(str(_EN_ONES[words[i + 1]]))
                i += 1
            current += Decimal("0." + "".join(digits))
        elif w in ("half", "quarter") or (w == "a" and i + 1 < len(words) and words[i + 1] in ("half", "quarter")):
            if w == "a":
                i += 1
                w = words[i]
            current += Decimal("0.5") if w == "half" else Decimal("0.25")
        elif w in _EN_SCALE:
            current = (current or Decimal(1)) * _EN_SCALE[w]
            if _EN_SCALE[w] >= 1000:
                total += current
                current = Decimal(0)
        else:
            raise ValueError(w)
        seen = True
        i += 1
    if not seen:
        raise ValueError(text)
    value = total + current + frac
    if value != int(value):
        raise ValueError(f"{text} is not a whole number")
    return int(value)


# --------------------------------------------------------------------------- #
# Curated resources
# --------------------------------------------------------------------------- #


class LexEntry(Contract):
    """One curated entry: spoken Devanagari ``dev``, canonical ``roman`` value, matching metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dev: str
    roman: str = Field(min_length=1)
    tags: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    gender: Gender | None = None
    region: str | None = None
    kind: str | None = None

    @field_validator("dev")
    @classmethod
    def _devanagari(cls, v: str) -> str:
        if not DEVANAGARI_SURFACE.match(v):
            raise ValueError(f"{v!r} is not Devanagari text")
        return v


class AmountProfile(Contract):
    name: str
    keywords: tuple[str, ...]
    ranges: tuple[tuple[int, int, int], ...] = Field(min_length=1)  # (min, max, weight)
    paise_prob: float = Field(ge=0, le=1)


class PercentProfile(Contract):
    name: str
    keywords: tuple[str, ...]
    min: Decimal
    max: Decimal
    step: Decimal = Field(gt=0)


class CountProfile(Contract):
    name: str
    keywords: tuple[str, ...] = ()
    min: int
    max: int


class QuantityUnit(Contract):
    key: str
    dev: str
    keywords: tuple[str, ...]
    aliases: tuple[str, ...] = ()   # other spoken forms the reader accepts (English, plural, short); 1 Nov 2026
    fractions: bool
    pav: bool
    min: Decimal | None = None
    max: Decimal | None = None
    step: Decimal | None = None
    values: tuple[Decimal, ...] | None = None

    @field_validator("dev")
    @classmethod
    def _devanagari(cls, v: str) -> str:
        if not DEVANAGARI_SURFACE.match(v):
            raise ValueError(f"{v!r} is not Devanagari text")
        return v

    def candidates(self) -> tuple[Decimal, ...]:
        if self.values is not None:
            return self.values
        assert self.min is not None and self.max is not None and self.step is not None
        out, v = [], self.min
        while v <= self.max:
            out.append(v)
            v += self.step
        return tuple(out)


class Numerics(Contract):
    resources_version: str
    amount_styles: dict[str, float]
    amount_granularity: tuple[tuple[int, int], ...]
    amount_profiles: tuple[AmountProfile, ...]
    domain_amount_profile: dict[str, str]
    default_amount_profile: str
    percent_style_weights: dict[str, float]
    percent_profiles: tuple[PercentProfile, ...]
    default_percent_profile: str
    count_profiles: tuple[CountProfile, ...]
    default_count_profile: CountProfile
    ordinal_keywords: tuple[str, ...]
    ordinal_max: int
    quantity_units: tuple[QuantityUnit, ...]
    domain_quantity_units: dict[str, tuple[str, ...]]
    default_quantity_units: tuple[str, ...]
    date_kind_weights: dict[str, float]
    relative_dates: tuple[tuple[str, str], ...]
    date_years: tuple[int, ...]
    date_day_weights: dict[int, float]
    time_style_weights: dict[str, float]
    # value forms added 31 Oct 2026: an approximate amount ("करीब पाँच सौ रुपये") and a time with a relation ("पाँच बजे के बाद")
    approx_amount_share: float = Field(default=0.0, ge=0, le=1)
    approx_prefixes: tuple[str, ...] = ()
    time_relation_share: float = Field(default=0.0, ge=0, le=1)
    time_relations: dict[str, str] = {}


class EditTerm(Contract):
    dev: str
    weight: float = Field(gt=0)


class Lexicon(Contract):
    resources_version: str
    domain_tags: dict[str, tuple[str, ...]]
    organization: tuple[LexEntry, ...]
    item_product: tuple[LexEntry, ...]
    event: tuple[LexEntry, ...]
    document_or_scheme: tuple[LexEntry, ...]
    media_entity: tuple[LexEntry, ...]
    relation: tuple[LexEntry, ...]
    edit_terms: tuple[EditTerm, ...]
    edit_term_none_weight: float = Field(ge=0)


class NamesFile(Contract):
    resources_version: str
    entries: tuple[LexEntry, ...] = Field(min_length=1)


class PlacesFile(Contract):
    resources_version: str
    entries: tuple[LexEntry, ...] = Field(min_length=1)
    default_place_weights: dict[str, float]
    place_kind_keywords: dict[str, tuple[str, ...]]


class EntityResources:
    """Validated curated data. Load once with :meth:`load`; contents are immutable."""

    FILES = ("numerics.yaml", "names.yaml", "places.yaml", "lexicon.yaml")

    def __init__(self, numerics: Numerics, names: NamesFile, places: PlacesFile, lexicon: Lexicon, fingerprint: str) -> None:
        self.numerics, self.names, self.places, self.lexicon, self.fingerprint = numerics, names, places, lexicon, fingerprint
        self._check()

    @classmethod
    def load(cls, directory: Path) -> EntityResources:
        directory = Path(directory)
        parsed: dict[str, Any] = {}
        digest = hashlib.sha256()
        for name in cls.FILES:
            path = directory / name
            try:
                raw = path.read_bytes()
                parsed[name] = yaml.safe_load(raw)
            except (OSError, yaml.YAMLError) as exc:
                raise ResourceError(f"cannot read {path}: {exc}") from exc
            digest.update(name.encode() + b"\0" + raw + b"\0")
        try:
            return cls(
                Numerics.model_validate(parsed["numerics.yaml"]),
                NamesFile.model_validate(parsed["names.yaml"]),
                PlacesFile.model_validate(parsed["places.yaml"]),
                Lexicon.model_validate(parsed["lexicon.yaml"]),
                digest.hexdigest(),
            )
        except ValidationError as exc:
            raise ResourceError(f"invalid resources in {directory}: {exc}") from exc

    def _check(self) -> None:
        n = self.numerics
        profiles = {p.name for p in n.amount_profiles}
        if n.default_amount_profile not in profiles or not set(n.domain_amount_profile.values()) <= profiles:
            raise ResourceError("amount profile names must refer to defined amount_profiles")
        if n.default_percent_profile not in {p.name for p in n.percent_profiles}:
            raise ResourceError("default_percent_profile is not defined")
        units = {u.key for u in n.quantity_units}
        listed = set(n.default_quantity_units).union(*[set(v) for v in n.domain_quantity_units.values()])
        if not listed <= units:
            raise ResourceError(f"unknown quantity units referenced: {sorted(listed - units)}")
        for u in n.quantity_units:
            if (u.values is None) == (u.min is None):
                raise ResourceError(f"unit {u.key}: give either values or min/max/step")
        for label, entries in (
            ("names", self.names.entries), ("places", self.places.entries),
            *[(k, getattr(self.lexicon, k)) for k in ("organization", "item_product", "event", "document_or_scheme", "media_entity", "relation")],
        ):
            surfaces = [e.dev for e in entries]
            if len(set(surfaces)) != len(surfaces):
                raise ResourceError(f"{label}: duplicate surfaces")
        if any(e.gender is None or e.region is None for e in self.names.entries):
            raise ResourceError("every name needs gender and region")
        for kind in self.places.default_place_weights:
            if not any(e.kind == kind for e in self.places.entries):
                raise ResourceError(f"places: no entries of kind {kind!r}")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _rng(seed: str, *parts: str) -> random.Random:
    """Deterministic RNG: ``random.Random`` seeded with a string is stable across platforms."""
    if not isinstance(seed, str) or not seed.strip():
        raise EntityRequestError("seed must be a non-empty string")
    return random.Random("|".join((seed, *parts)))


def _dec(value: Decimal | int | str) -> str:
    """Plain decimal text without exponent: Decimal('1.85E+4') -> '18500'."""
    return format(Decimal(value).normalize(), "f")


def _matches(hint: str, keyword: str) -> bool:
    """Whole-word match (plural -s/-es allowed). A trailing '*' makes the keyword a prefix."""
    escaped = re.escape(keyword.rstrip("*"))
    pattern = rf"(?<![a-z]){escaped}[a-z]*" if keyword.endswith("*") else rf"(?<![a-z]){escaped}(?:s|es)?(?![a-z])"
    return re.search(pattern, hint) is not None


def _hits(hint: str, keywords: Sequence[str]) -> int:
    """Match score: total length of the keywords found, so a specific keyword beats a generic one."""
    return sum(len(k.rstrip("*")) for k in keywords if _matches(hint, k))


def _weighted(rng: random.Random, weights: Mapping[Any, float]) -> Any:
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys], k=1)[0]


def _good_digits(s: str) -> bool:
    """Reject digit strings that look obviously fake: long runs or monotone sequences."""
    run = 1
    for a, b in zip(s, s[1:]):
        run = run + 1 if a == b else 1
        if run >= 4:
            return False
    ups = sum(int(b) - int(a) == 1 for a, b in zip(s, s[1:]))
    downs = sum(int(a) - int(b) == 1 for a, b in zip(s, s[1:]))
    return max(ups, downs) < min(5, len(s) - 1) if len(s) > 4 else not (ups == len(s) - 1 or downs == len(s) - 1)


def _verhoeff_valid(num: str) -> bool:
    """True when ``num`` is a Verhoeff-valid digit string (the check Aadhaar uses)."""
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def _verhoeff_check_digit(body: str) -> str:
    """Check digit that would make ``body + digit`` Verhoeff-valid."""
    c = 0
    for i, ch in enumerate(reversed(body)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def _luhn_valid(num: str) -> bool:
    total = 0
    alt = False
    for ch in reversed(num):
        n = int(ch)
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        alt = not alt
    return total % 10 == 0


def _luhn_check_digit(body: str) -> str:
    """Check digit that would make ``body + digit`` pass Luhn (the check IMEI uses)."""
    total = 0
    alt = True  # the appended check digit is not doubled
    for ch in reversed(body):
        n = int(ch)
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        alt = not alt
    return str((10 - (total % 10)) % 10)


STATE_CODES = ("MH", "DL", "UP", "BR", "RJ", "GJ", "KA", "TN", "WB", "MP", "PB", "HR", "KL", "OD", "JH", "CG", "TS", "AP", "AS", "UK")
SERIES_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"  # no I or O, as on real plates
POLICY_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"

#: Digit/ID formats: name -> (regex the canonical value must satisfy, generator)
ID_FORMATS: dict[str, re.Pattern[str]] = {
    "phone10": re.compile(r"[6-9]\d{9}"),
    "landline10": re.compile(r"[2-5]\d{9}"),  # STD code + number without the 0 (044 99072079), 140 h run
    "landline11": re.compile(r"0[1-9]\d{9}"),
    "pin6": re.compile(r"\d{6}"),
    "txn12": re.compile(r"\d{12}"),
    "ticket8": re.compile(r"\d{8}"),
    "tracking12": re.compile(r"\d{12}"),
    "pnr10": re.compile(r"\d{10}"),
    "id10": re.compile(r"\d{10}"),
    "account12": re.compile(r"\d{12}"),
    "cheque6": re.compile(r"\d{6}"),
    "vehicle": re.compile(r"[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}"),
    "policy": re.compile(r"[A-Z]{2}\d{8}"),
    "unit_no": re.compile(r"[A-F]\d{3}"),
    "land": re.compile(r"[1-9]\d{1,3}"),  # khasra / survey / plot number
    "tag12": re.compile(r"\d{12}"),  # livestock ear tag (Pashu Aadhaar is 12 digits)
    "slip6": re.compile(r"[1-9]\d{5}"),  # invoice, receipt, challan, slip, batch, lot, FIR ...
    "token3": re.compile(r"[1-9]\d{1,2}"),  # queue / token number
    "otp6": re.compile(r"\d{6}"),
    "otp4": re.compile(r"\d{4}"),
    "pin4": re.compile(r"\d{4}"),
    "postal6": re.compile(r"[1-8]\d{5}"),
    # Identity serials. Shapes are the public ones; generators below keep every value fictional.
    "aadhaar12": re.compile(r"[2-9]\d{11}"),
    "apaar12": re.compile(r"[2-9]\d{11}"),  # Academic Bank of Credits / APAAR student id, 12 digits
    "imei15": re.compile(r"\d{15}"),
    "fssai14": re.compile(r"[1-9]\d{13}"),
    "passport": re.compile(r"[A-HJ-NP-Z]\d{7}"),
    "pan": re.compile(r"[A-HJ-NP-Z]{3}X[A-HJ-NP-Z]\d{4}[A-HJ-NP-Z]"),
    "gstin": re.compile(r"\d{2}[A-HJ-NP-Z]{3}X[A-HJ-NP-Z]\d{4}[A-HJ-NP-Z][A-HJ-NP-Z1-9]Z[A-HJ-NP-Z]"),
    "ifsc": re.compile(r"FCTB0\d{6}"),
    "upi": re.compile(r"[6-9]\d{9}@(?:SAMP|DEMO|MOCK|FICT)"),
    "dl": re.compile(r"[A-Z]{2}\d{2}209\d\d{7}"),
}

#: Digit lengths of the purely numeric reference formats: (shortest, longest), first digit nonzero when shortest < longest.
NUMERIC_ID_LENGTH = {"txn12": (12, 12), "ticket8": (8, 8), "tracking12": (12, 12), "pnr10": (10, 10), "id10": (10, 10),
                     "account12": (12, 12), "cheque6": (6, 6), "tag12": (12, 12), "slip6": (6, 6), "land": (2, 4),
                     "token3": (2, 3), "fssai14": (14, 14)}
#: Formats whose first digit is never 0 (short serials are not read with a leading zero).
NONZERO_FIRST = {"slip6", "land", "token3", "fssai14"}

#: Phrases that name a vehicle number outright. "registration number" counts in a vehicle domain, and "registration"
#: next to a vehicle word anywhere; a vehicle word alone ("the truck booking number") does not make a number plate.
VEHICLE_PHRASES = ("vehicle number", "number plate", "plate number", "registration plate", "car number")
VEHICLE_WORDS = ("vehicle", "car", "bike", "scooter", "motorcycle", "truck", "lorry", "tractor", "rickshaw", "e-rickshaw",
                 "auto", "cab", "van", "bus", "pickup", "tempo", "jeep")
VEHICLE_DOMAINS = ("automotive", "travel_transport")

#: reference_id kinds by hint keywords, checked in this order (specific before generic); the last entry is
#: the default for hints that match nothing. Pashu Aadhaar stays an ear tag and is listed before human Aadhaar.
#: "upi reference" / "upi transaction" stay a 12-digit UTR; "upi id" and "upi number" are the VPA.
REFERENCE_KINDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tag12", ("ear tag", "pashu aadhaar", "animal tag")),
    ("upi", ("upi id", "vpa", "upi number")),
    ("aadhaar12", ("aadhaar number", "aadhar number", "aadhaar", "aadhar")),
    ("apaar12", ("apaar", "academic bank of credits")),
    ("passport", ("passport number",)),
    ("pan", ("pan number", "pan card", "pan")),
    ("gstin", ("gstin", "gst number")),
    ("ifsc", ("ifsc",)),
    ("imei15", ("imei",)),
    ("fssai14", ("fssai",)),
    ("dl", ("licence number", "license number")),
    ("pnr10", ("pnr", "train ticket", "railway ticket")),
    ("tracking12", ("airway bill", "awb", "tracking", "consignment", "shipment", "parcel number", "docket", "e-way bill",
                    "lorry receipt")),
    ("policy", ("policy", "claim number", "claim id", "pre-authorisation", "pre-authorization")),
    ("cheque6", ("cheque", "check number", "demand draft")),
    ("unit_no", ("flat", "room number", "shop number", "house number", "unit number")),
    ("land", ("khasra", "survey number", "plot number", "khata", "khatauni", "gata number")),
    ("account12", ("account number", "loan account")),
    ("txn12", ("transaction", "utr", "upi reference", "payment reference", "bank reference", "debit reference")),
    ("id10", ("folio", "consumer", "customer id", "meter", "connection", "membership", "member id", "member code",
              "admission", "enrolment", "enrollment", "roll number", "employee id", "student id", "fastag", "uan",
              "pensioner id", "pension order", "job card", "ration card")),
    ("slip6", ("invoice", "bill number", "receipt", "challan", "slip", "gate pass", "memo", "batch", "lot", "fir",
               "notice number", "serial number", "certificate number", "part number")),
    ("token3", ("token",)),
    ("ticket8", ("complaint", "ticket", "grievance", "application", "case number", "request number", "order number",
                 "booking")),
)
#: Still refused. Email and IP addresses are not spoken serials. Payment-card numbers have no format yet.
UNSUPPORTED_REFERENCE = ("email", "ip address")
#: UPI handles that are not live NPCI PSPs, so a sampled VPA cannot be a real UPI id.
UPI_HANDLES = ("SAMP", "DEMO", "MOCK", "FICT")
# Verhoeff tables (Aadhaar checksum). Sampled Aadhaar and APAAR values fail this check on purpose.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)
POSTAL_WORDS = ("pin code", "pincode", "postal", "zip", "address", "area", "village", "locality", "city", "district", "delivery")
MALE_CUES = ("father", "brother", "son", "husband", "uncle", "grandfather", "nephew", "boy", "man", "groom")
FEMALE_CUES = ("mother", "sister", "daughter", "wife", "aunt", "grandmother", "niece", "girl", "woman", "bride")
PERIOD_WINDOWS = {"morning": (6, 11), "afternoon": (12, 15), "evening": (16, 19), "night": (20, 23)}
WEEKDAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
POSTAL_DOMAINS = {"logistics_courier", "government_services", "shopping_delivery"}


class SupportResult(Contract):
    supported: bool
    reason: str = ""


# --------------------------------------------------------------------------- #
# Catalog
# --------------------------------------------------------------------------- #


class EntityCatalog:
    """Maps a slot type (plus the brief's ``from`` hint and optional context) to a value and its surface.

    Public interface::

        catalog = EntityCatalog.from_directory(Path("data/resources"))
        catalog.sample(SlotType.AMOUNT_INR, "the bill", DigitStyle.HINDI_NAMES, "seed", EntityContext(domain="telecom"))
        catalog.build_slots(brief.entities, DigitStyle.GROUPED, "seed", context)   # unique slot_ids
        catalog.rerender(canonical_value, "new value")                              # same style, new value
        catalog.supports(SlotType.REFERENCE_ID, "the UPI ID")                       # SupportResult
    """

    def __init__(self, resources: EntityResources) -> None:
        self._res = resources
        self._regions = sorted({e.region for e in resources.names.entries if e.region})

    @classmethod
    def from_directory(cls, directory: Path) -> EntityCatalog:
        return cls(EntityResources.load(directory))

    @property
    def resources(self) -> EntityResources:
        return self._res

    @property
    def fingerprint(self) -> str:
        """Hash of catalog version and resource files, for provenance."""
        return hashlib.sha256(f"{CATALOG_VERSION}|{self._res.fingerprint}".encode()).hexdigest()

    SUPPORTED_TYPES = tuple(SlotType)

    # ---- public API ------------------------------------------------------- #

    def supports(self, slot_type: SlotType, hint: str) -> SupportResult:
        """Say whether a value can be produced for this request, without producing one."""
        try:
            self._check_request(slot_type, hint, DigitStyle.ENGLISH_NAMES, "probe")
            if slot_type is SlotType.REFERENCE_ID:
                self._reference_kind(hint.lower())
        except UnsupportedEntityFormat as exc:
            return SupportResult(supported=False, reason=str(exc))
        except EntityError as exc:
            return SupportResult(supported=False, reason=f"malformed request: {exc}")
        return SupportResult(supported=True)

    def sample(
        self,
        slot_type: SlotType,
        hint: str,
        digit_style: DigitStyle,
        seed: str,
        context: EntityContext | None = None,
    ) -> CanonicalValue:
        """One reproducible value. Same arguments always return the same ``CanonicalValue``."""
        self._check_request(slot_type, hint, digit_style, seed)
        ctx = context or EntityContext()
        h = hint.lower()
        rng = _rng(seed, slot_type.value)
        sampler = self._samplers()[slot_type]
        value, attrs = sampler(rng, h, ctx, digit_style)
        attrs = {**attrs, "catalog": CATALOG_VERSION}
        return self._render(slot_type, value, attrs)

    def entries(self, slot_type: SlotType) -> tuple[LexEntry, ...]:
        """The curated rows a brief may select for a list type."""
        if slot_type is SlotType.PLACE:
            return self._res.places.entries
        if slot_type is SlotType.PERSON_NAME:
            return self._res.names.entries
        if slot_type in LIST_SLOT_TYPES:
            return getattr(self._res.lexicon, slot_type.value)
        raise EntityRequestError(f"{slot_type.value} is sampled by code, not chosen from the catalog")

    def menu(self) -> str:
        """Every selectable entry, one line ``id | spoken Devanagari``, grouped by type."""
        blocks: list[str] = []
        for slot_type in LIST_SLOT_ORDER:
            lines = [slot_type.value]
            lines.extend(f"- {entry.roman} | {entry.dev}" for entry in self.entries(slot_type))
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def lookup(self, slot_type: SlotType, catalog_id: str) -> LexEntry:
        key = " ".join(catalog_id.lower().split())
        hits = [entry for entry in self.entries(slot_type) if " ".join(entry.roman.lower().split()) == key]
        if not hits:
            raise EntityRequestError(f"catalog_id {catalog_id!r} is not in the {slot_type.value} list")
        fold = lambda d: d.replace("\u0901", "\u0902").replace("\u093c", "")  # noqa: E731  जलगाँव = जलगांव
        if len(hits) > 1 and len({fold(h.dev) for h in hits}) > 1:
            raise EntityRequestError(f"catalog_id {catalog_id!r} matches more than one {slot_type.value}")
        return hits[0]  # several entries with the same name and the same spoken words are one value (Jalgaon, 140 h run)

    def value_from_brief(self, ent: BriefEntity, digit_style: DigitStyle | None = None) -> CanonicalValue | None:
        """The brief's own row or invented surface. ``None`` means this type is still sampled.

        A list type with neither choice is refused. A created surface on any type is kept as spoken.
        ``None`` means the caller still samples, which the brief check does not allow.
        """
        if ent.catalog_id and ent.created_surface:
            raise EntityRequestError(f"{ent.type.value} sets catalog_id and created_surface; set only one")
        if ent.catalog_id and ent.type not in LIST_SLOT_TYPES:
            raise EntityRequestError(
                f"{ent.type.value} is spoken by the brief; leave catalog_id out and set created_surface")
        if ent.catalog_id:
            return self._from_entry(ent, self.lookup(ent.type, ent.catalog_id))
        if ent.created_surface:
            return self._from_created(ent, digit_style)
        if ent.type in LIST_SLOT_TYPES:
            raise EntityRequestError(
                f"{ent.type.value} needs a catalog_id from the list, or created_surface and created_value "
                "when nothing on the list is this thing")
        return None

    def _from_entry(self, ent: BriefEntity, entry: LexEntry) -> CanonicalValue:
        if ent.type is SlotType.PERSON_NAME:
            if ent.person_gender is None:
                raise EntityRequestError("person_name needs person_gender, female or male")
            if entry.gender is not None and entry.gender != ent.person_gender:
                raise EntityRequestError(
                    f"catalog_id {ent.catalog_id!r} is {entry.gender.value}; person_gender is {ent.person_gender.value}")
        attrs: dict[str, str] = {"surface": entry.dev, "match_source": "selected", "catalog": CATALOG_VERSION}
        if ent.type is SlotType.PERSON_NAME:
            gender = entry.gender or ent.person_gender
            attrs["gender"] = gender.value if gender is not None else ""
            attrs["region"] = entry.region or ""
            attrs["gender_source"] = "selected"
        elif ent.type is SlotType.PLACE:
            attrs["place_kind"] = entry.kind or ""
            attrs["region"] = entry.region or ""
        return self._render(ent.type, entry.roman, attrs)

    def _from_created(self, ent: BriefEntity, digit_style: DigitStyle | None = None) -> CanonicalValue:
        surface = " ".join((ent.created_surface or "").split())
        words, chars = (8, 80) if ent.type in LIST_SLOT_TYPES else (20, 180)
        if (not DEVANAGARI_SURFACE.match(surface) or re.search(r"[०-९।]", surface)
                or len(surface) > chars or len(surface.split()) > words):
            raise EntityRequestError(
                f"created_surface must be at most {words} words and {chars} characters of Devanagari, "
                "with spaces or hyphens, and no digits")
        gloss = " ".join((ent.created_value or "").split())
        if not re.fullmatch(r"[A-Za-z](?:[A-Za-z '\-]{0,79})?", gloss):
            raise EntityRequestError("created_value must be a short English gloss with no digits")
        if ent.type is SlotType.PERSON_NAME and ent.person_gender is None:
            raise EntityRequestError("a created person_name needs person_gender, female or male")
        if ent.type not in LIST_SLOT_TYPES:
            # Amounts, phones, dates and the other coded types keep the brief's own words.
            _require_spoken_value(
                ent.type, surface, gloss, units=tuple(f for unit in self._res.numerics.quantity_units for f in (unit.dev, *unit.aliases)))
            return self._created_canonical(ent.type, surface, gloss, digit_style)
        attrs: dict[str, str] = {"surface": surface, "match_source": "created", "catalog": CATALOG_VERSION}
        if ent.type is SlotType.PERSON_NAME and ent.person_gender is not None:
            attrs["gender"] = ent.person_gender.value
            attrs["region"] = ""
            attrs["gender_source"] = "created"
        elif ent.type is SlotType.PLACE:
            attrs["place_kind"] = "created"
            attrs["region"] = ""
        return self._render(ent.type, gloss, attrs)

    def _created_canonical(
        self, slot_type: SlotType, surface: str, gloss: str, digit_style: DigitStyle | None,
    ) -> CanonicalValue:
        """Store a brief-written amount, date, time or code as the number the repair builder can nudge."""
        attrs: dict[str, str] = {"match_source": "created", "catalog": CATALOG_VERSION}
        words = _hindi_words(surface)

        def keep(value: str, **extra: str) -> CanonicalValue:
            return CanonicalValue(type=slot_type, value=value, surface=surface, attributes={**attrs, **extra})

        try:
            if slot_type is SlotType.AMOUNT_INR:
                number, rest, info = SN.parse_number([w for w in words if w not in _MONEY_WORDS])
                if rest or info["ordinal"] or number != int(number) or number <= 0:
                    raise ValueError(surface)
                if _parse_english_number(gloss) != int(number):
                    raise EntityRequestError(
                        f"amount gloss {gloss!r} is not the same number as {surface!r}")
                style = "colloquial" if set(words) & {"साढ़े", "सवा", "डेढ़", "ढाई", "पौने", "आधा"} else "standard"
                return keep(str(int(number)), style=style, style_requested=style, language=_language(info))
            if slot_type is SlotType.QUANTITY_UNIT:
                forms = sorted(((f, u) for u in self._res.numerics.quantity_units for f in (u.dev, *u.aliases)),
                               key=lambda fu: len(fu[0].split()), reverse=True)
                unit, head = None, words
                nk = lambda ws: [w.replace("\u093c", "") for w in ws]  # noqa: E731  nukta-blind: वर्ग फुट = वर्ग फ़ुट (140 h run)
                for form, candidate in forms:
                    parts = form.split()
                    if len(words) > len(parts) and nk(words[-len(parts):]) == nk(parts):
                        unit, head = candidate, words[:-len(parts)]
                        break
                if unit is None:
                    raise ValueError(surface)
                number, rest, info = SN.parse_number(head)
                if rest or info["ordinal"] or number <= 0:
                    raise ValueError(surface)
                return keep(f"{_dec(number)} {unit.key}", style="standard", style_requested="standard", unit=unit.key, language=_language(info))
            if slot_type is SlotType.PERCENTAGE:
                number, rest, info = SN.parse_number(words)
                if len(rest) != 1 or rest[0] not in PERCENT_WORDS or info["ordinal"]:
                    raise ValueError(surface)
                if not 0 < number <= 100:
                    raise ValueError(surface)
                return keep(_dec(number), style="decimal", style_requested="decimal", language=_language(info))
            if slot_type is SlotType.COUNT_OR_ORDINAL:
                number, rest, info = SN.parse_number(words)
                if rest or number != int(number) or number < 0 or (number == 0 and info["ordinal"]):
                    raise ValueError(surface)  # zero is a valid count ("the zero for a missed paper", 140 h run)
                return keep(str(int(number)), form="ordinal" if info["ordinal"] else "cardinal", language=_language(info))
            if slot_type is SlotType.DATE:
                return self._created_date(surface, keep)
            if slot_type is SlotType.TIME:
                return self._created_time(words, keep)
            if slot_type in (SlotType.PHONE_NUMBER, SlotType.REFERENCE_ID, SlotType.OTP_CODE, SlotType.PIN_CODE):
                return self._created_code(slot_type, words, digit_style, keep)
        except EntityRequestError:
            raise
        except (ValueError, KeyError, IndexError) as exc:
            raise EntityRequestError(
                f"{slot_type.value} surface {surface!r} is not a spoken value that can be read as a number") from exc
        raise EntityRequestError(f"{slot_type.value} has no spoken-number reading")

    def _created_date(self, surface: str, keep) -> CanonicalValue:
        """आज / कल / परसों; a weekday (सोमवार, अगले मंगलवार, नेक्स्ट मंडे); N तारीख (पहली तारीख, पंद्रहवीं तारीख);
        a day and a month in either order, Hindi or English month names, cardinal or ordinal day (पंद्रह अगस्त, फिफ्टीन्थ ऑगस्ट,
        ऑगस्ट फिफ्टीन); optionally a year (दो हज़ार छब्बीस, ट्वेंटी ट्वेंटी सिक्स)."""
        words = [w for w in _hindi_words(surface) if w not in ("की", "को", "ता.")]
        if len(words) > 1 and words[-1] in ("तक", "से"):  # आने वाले शनिवार तक (140 h run)
            words = words[:-1]
        if len(words) == 2 and words[0] in _RELATIVE and words[1] in ("सुबह", "दोपहर", "शाम", "रात"):  # आज सुबह
            words = words[:1]
        period_words = {"हफ्ते": "week", "हफ़्ते": "week", "सप्ताह": "week", "महीने": "month", "साल": "year", "वर्ष": "year",
                        "वीक": "week", "मंथ": "month", "ईयर": "year"}
        if len(words) == 2 and words[0] in SN.NEXT_WORDS and words[1] in period_words:  # अगले हफ्ते, पिछले साल (140 h run)
            mode = SN.NEXT_WORDS[words[0]]
            return keep(f"{'this' if mode == 'on' else mode}:{period_words[words[1]]}", kind="relative_period",
                        direction={"next": "future", "last": "past"}.get(mode, "today"))
        if len(words) >= 3 and words[0] in SN.NEXT_WORDS and words[1] in SN.MONTH_INDEX:  # पिछले दिसंबर की दस तारीख
            words = words[1:]
        if len(words) >= 3 and words[1] == "सौ" or (len(words) >= 3 and words[0] == "दो" and words[1] in ("हज़ार", "हजार")):
            try:  # a year on its own: उन्नीस सौ चौरानवे, दो हज़ार छब्बीस (140 h run)
                y, rest, _ = SN.parse_number(words) if words[1] != "सौ" else (SN.parse_number(words[:1])[0] * 100 + SN.parse_number(words[2:])[0], [], {})
                if not rest and 1900 <= int(y) <= 2100:
                    return keep(str(int(y)), kind="year")
            except (ValueError, KeyError):
                pass
        if len(words) == 1 and words[0] in _RELATIVE:
            token = _RELATIVE[words[0]]
            offset = int(token.removesuffix("d"))
            direction = "past" if offset < 0 else ("future" if offset > 0 else "today")
            return keep(token, kind="relative", direction=direction)
        if len(words) >= 3 and words[0] in SN.MONTH_INDEX and words[-1] == "तारीख":  # "की" is already dropped above
            words = words[1:-1] + [words[0]]  # अक्टूबर की पच्चीस तारीख = पच्चीस अक्टूबर (140 h run, 1 Nov 2026)
        if len(words) == 3 and words[0] == "आने" and words[1] in ("वाले", "वाला", "वाली") and words[2] in SN.WEEKDAYS:
            words = ["अगले", words[2]]  # आने वाले शुक्रवार = next Friday (pilot, 1 Nov 2026)
        if words and words[-1] in SN.WEEKDAYS and len(words) <= 2:
            mode = SN.NEXT_WORDS.get(words[0], "on") if len(words) == 2 else "on"
            if len(words) == 2 and words[0] not in SN.NEXT_WORDS:
                raise ValueError(surface)
            return keep(f"{'next' if mode == 'next' else 'on'}:{SN.WEEKDAYS[words[-1]]}", kind="weekday")
        if words and words[-1] == "तारीख":
            when = None
            if len(words) >= 4 and words[1] == "महीने" and words[0] in ("इस", "अगले", "पिछले"):
                when, words = {"इस": "this", "अगले": "next", "पिछले": "last"}[words[0]], words[2:]
            number, rest, _ = SN.parse_number(words[:-1])
            if rest or number != int(number) or not 1 <= number <= 31:
                raise ValueError(surface)
            if when:  # इस महीने की तीस तारीख is fine (140 h run)
                return keep(f"{when}:{int(number)}", kind="dom_month")
            return keep(str(int(number)), kind="dom")
        month_pos = next((i for i, w in enumerate(words) if w in SN.MONTH_INDEX or w in _MONTH_INDEX), None)
        if month_pos is None:
            raise ValueError(surface)
        month = SN.MONTH_INDEX.get(words[month_pos]) or _MONTH_INDEX[words[month_pos]]
        before, after = words[:month_pos], words[month_pos + 1:]
        if before:
            day_words, year_words = before, after
        else:  # English order: ऑगस्ट फिफ्टीन [year]
            number, rest, _ = SN.parse_number(after)
            day_words, year_words = after[: len(after) - len(rest)], rest
        day, rest, _ = SN.parse_number(day_words)
        if rest or day != int(day):
            raise ValueError(surface)
        Date(HindiCalendar.LEAP_YEAR, month, int(day))
        if not year_words:
            return keep(f"--{month:02d}-{int(day):02d}", kind="day_month")
        year = SN.parse_english_year_pair(year_words)
        if year is None:
            y, rest, _ = SN.parse_number(year_words)
            if rest or y != int(y):
                raise ValueError(surface)
            year = int(y)
        if not 1900 <= year <= 2099:  # a birth or purchase year can be in the 1900s (140 h run: उन्नीस सौ पचासी)
            raise ValueError(surface)
        Date(year, month, int(day))
        return keep(f"{year}-{month:02d}-{int(day):02d}", kind="full_date")

    def _created_time(self, words: list[str], keep) -> CanonicalValue:
        """Hindi: [सुबह|दोपहर|शाम|रात] [को] H बजे; सवा / साढ़े / पौने H बजे; डेढ़ / ढाई बजे; H बजकर M मिनट.
        English: H ओ क्लॉक; H M; with ए एम / पी एम (टेन थर्टी, सेवन फिफ्टीन पी एम, नाइन ए एम). H and M in Hindi or English words."""
        words = list(words)
        period = None
        if len(words) > 2 and words[0] in {"आज", "कल", "परसों"}:  # कल रात नौ बजे: the clock time is read, the day is left to the text
            words = words[1:]
        if len(words) >= 2 and words[0] == "आधी" and words[1] == "रात":  # आधी रात (बारह बजे) = midnight
            return keep("00:00", period="रात")
        if len(words) >= 2 and words[-1] in ("मिनट", "मिनिट", "मिनट्स", "घंटे", "घंटा", "सेकंड") and words[0] not in {"सुबह", "दोपहर", "शाम", "रात"}:
            n, rest, _ = SN.parse_number(words[:-1])  # a duration where a card's "time" means how long (140 h run: बीस मिनट)
            if not rest and n == int(n) and n > 0:
                unit = "h" if words[-1] in ("घंटे", "घंटा") else ("s" if words[-1] == "सेकंड" else "min")
                return keep(f"dur:{int(n)}{unit}", kind="duration")
        if words and words[0] in {"सुबह", "दोपहर", "शाम", "रात"}:
            period = words.pop(0)
            if words and words[0] in ("बाद", "के"):  # दोपहर बाद दो बजे
                words.pop(0)
            if words and words[0] == "को":
                words.pop(0)
        meridiem = None
        joined = " ".join(words)
        for tail, mer in ((" ए एम", "am"), (" पी एम", "pm"), (" एएम", "am"), (" पीएम", "pm")):
            if joined.endswith(tail):
                meridiem, joined = mer, joined[: -len(tail)]
        words = joined.split()
        minute = 0
        if len(words) == 3 and words[-1] in ("बजे", "बज") and words[1] in SN.EN_TENS | {"फिफ्टीन": 0, "फोर्टी फाइव": 0}:
            words = words[:-1]  # शाम फाइव थर्टी बजे: an English clock time with बजे (pilot, 1 Nov 2026)
        if words and words[-1] in ("बजे", "बज"):
            body = words[:-1]
            if body and body[0] in ("साढ़े", "सवा", "पौने") and len(body) == 2:
                h = SN.parse_number(body[1:])[0]
                hour12, minute = (int(h), 30) if body[0] == "साढ़े" else ((int(h), 15) if body[0] == "सवा" else ((int(h) - 1) or 12, 45))
            elif body in (["डेढ़"], ["ढाई"]):
                hour12, minute = (1, 30) if body == ["डेढ़"] else (2, 30)
            else:
                h, rest, _ = SN.parse_number(body)
                if rest or h != int(h):
                    raise ValueError(words)
                hour12 = int(h)
        elif "बजकर" in words:
            k = words.index("बजकर")
            h, rest, _ = SN.parse_number(words[:k])
            m, rest2, _ = SN.parse_number(words[k + 1:])
            if rest or rest2 not in ([], ["मिनट"]) or h != int(h) or m != int(m):
                raise ValueError(words)
            hour12, minute = int(h), int(m)
        else:  # English clock
            if words[-2:] == ["ओ", "क्लॉक"] or words[-1:] == ["ओक्लॉक"]:
                words = words[:-2] if words[-1] == "क्लॉक" else words[:-1]
            h, rest, _ = SN.parse_number(words[:1])
            if rest:
                raise ValueError(words)
            hour12 = int(h)
            if len(words) > 1:
                m, rest, _ = SN.parse_number(words[1:])
                if rest or m != int(m):
                    raise ValueError(words)
                minute = int(m)
        if not (1 <= hour12 <= 12 and 0 <= minute <= 59):
            raise ValueError(words)
        if meridiem == "pm" or period in ("दोपहर", "शाम") or (period == "रात" and hour12 >= 6):
            hour = 12 if (hour12 == 12 and period == "दोपहर") or (hour12 == 12 and meridiem == "pm") else (hour12 % 12) + 12
        elif period == "रात":
            hour = 0 if hour12 == 12 else hour12
        else:
            hour = 0 if hour12 == 12 and meridiem == "am" else (hour12 if hour12 != 12 or period != "सुबह" else 12)
        if not 0 <= hour <= 23:
            raise ValueError(hour)
        return keep(f"{hour:02d}:{minute:02d}", style="clock", style_requested="clock")

    def _created_code(self, slot_type: SlotType, words: list[str], digit_style: DigitStyle | None, keep) -> CanonicalValue:
        spoken = [_fold_zero(w) for w in words if w not in _CODE_EXTRA]
        styles = (digit_style,) if digit_style is not None else tuple(DigitStyle)
        wrong_length: list[str] = []
        for style in styles:
            digits = _digits_from_words(spoken, style)
            if digits is None or DigitReader.read(digits, style) != " ".join(spoken):
                continue
            fmt = _code_format(slot_type, digits)
            if fmt is None:
                wrong_length.append(digits)
                continue
            return keep(digits, format=fmt, digit_style=style.value, synthetic="true")
        if wrong_length:
            digits = wrong_length[0]
            raise EntityRequestError(
                f"{slot_type.value} is length {len(digits)}; no {slot_type.value} format has that length")
        wanted = digit_style.value if digit_style is not None else "a digit style"
        raise EntityRequestError(f"{slot_type.value} must be spoken in {wanted}")

    def build_slots(
        self,
        entities: Sequence[BriefEntity],
        digit_style: DigitStyle,
        seed: str,
        context: EntityContext | None = None,
    ) -> tuple[EntitySlot, ...]:
        """Assign values to a brief's entities.

        A list entity uses ``catalog_id``, or ``created_surface`` when the brief invented one.
        The same type, source, label, catalog id and created surface (case and spacing ignored)
        share one slot. Every other entity is sampled from ``BriefEntity.hint``. A transcript
        mentions an entity again by repeating its slot_id.
        """

        def norm(text: str | None) -> str:
            return " ".join((text or "").lower().split())

        slots: list[EntitySlot] = []
        seen: dict[tuple, str] = {}
        counters: dict[SlotType, int] = {}
        for ent in entities:
            key = (ent.type, norm(ent.source), norm(ent.value_label), norm(ent.catalog_id), norm(ent.created_surface))
            if key in seen:
                continue
            counters[ent.type] = counters.get(ent.type, 0) + 1
            slot_id = f"{ent.type.value}_{counters[ent.type]}"
            seen[key] = slot_id
            base = context or EntityContext()
            ctx = base.model_copy(update={"person_gender": ent.person_gender or base.person_gender})
            picked = self.value_from_brief(ent, digit_style)
            value = picked if picked is not None else self.sample(ent.type, ent.hint, digit_style, f"{seed}|{slot_id}", ctx)
            slots.append(EntitySlot(slot_id=slot_id, value=value, source_description=ent.source,
                                    value_label=ent.value_label))
        return tuple(slots)

    def rerender(self, value: CanonicalValue, new_value: str) -> CanonicalValue:
        """Render ``new_value`` in the same style as ``value`` (used to build wrong values)."""
        if value.type not in REPAIRABLE_SLOT_TYPES:
            raise EntityRequestError(f"{value.type.value} values cannot be re-rendered")
        return self._render(value.type, new_value, dict(value.attributes))

    def approximate(self, value: CanonicalValue, seed: str) -> CanonicalValue:
        """The same fact said approximately or relative to now (amount, time, date); used by the approximate_relative hard case.

        An amount gets करीب / लगभग / यही कोई (rounded to a plain standard amount of 100 or more); a time gets के बाद / से पहले / के आसपास;
        a date that is not already relative becomes इस / अगले / पिछले महीने की N तारीख.
        """
        rng = _rng(seed, "approximate")
        n = self._res.numerics
        attrs = dict(value.attributes)
        if value.type is SlotType.AMOUNT_INR:
            amount = Decimal(value.value)
            if amount < 100 or amount % 1:
                amount = Decimal(max(100, round(float(amount) / 100) * 100))
            attrs.update(style="standard", approx=rng.choice(n.approx_prefixes))
            return self._render(value.type, _dec(amount), attrs)
        if value.type is SlotType.TIME:
            attrs["relation"] = rng.choice(sorted(n.time_relations))
            return self._render(value.type, value.value, attrs)
        if value.type is SlotType.DATE:
            if attrs.get("kind") in ("relative", "weekday", "dom_month"):
                return value
            day = int(value.value) if attrs.get("kind") == "dom" else int(value.value[-2:])
            return self._render(value.type, f"{rng.choice(('this', 'next', 'last'))}:{min(day, 28)}", {"kind": "dom_month"})
        raise EntityRequestError(f"{value.type.value} cannot be approximate or relative")

    # ---- request checks --------------------------------------------------- #

    def _check_request(self, slot_type: Any, hint: Any, digit_style: Any, seed: Any) -> None:
        if not isinstance(slot_type, SlotType):
            raise UnsupportedEntityFormat(f"unknown slot type {slot_type!r}")
        if not isinstance(hint, str) or not hint.strip():
            raise EntityRequestError("hint must be a non-empty string")
        if not isinstance(digit_style, DigitStyle):
            raise EntityRequestError(f"unknown digit style {digit_style!r}")
        _rng(seed)

    def _samplers(self) -> dict[SlotType, Callable[..., tuple[str, dict[str, str]]]]:
        return {
            SlotType.AMOUNT_INR: self._sample_amount,
            SlotType.QUANTITY_UNIT: self._sample_quantity,
            SlotType.PERCENTAGE: self._sample_percentage,
            SlotType.COUNT_OR_ORDINAL: self._sample_count,
            SlotType.PHONE_NUMBER: self._sample_phone,
            SlotType.REFERENCE_ID: self._sample_reference,
            SlotType.OTP_CODE: self._sample_otp,
            SlotType.PIN_CODE: self._sample_pin,
            SlotType.PERSON_NAME: self._sample_person,
            SlotType.RELATION: self._sample_relation,
            SlotType.ORGANIZATION: lambda r, h, c, d: self._sample_lexicon("organization", r, h, c),
            SlotType.PLACE: self._sample_place,
            SlotType.EVENT: lambda r, h, c, d: self._sample_lexicon("event", r, h, c),
            SlotType.ITEM_PRODUCT: lambda r, h, c, d: self._sample_lexicon("item_product", r, h, c),
            SlotType.DOCUMENT_OR_SCHEME: lambda r, h, c, d: self._sample_lexicon("document_or_scheme", r, h, c),
            SlotType.MEDIA_ENTITY: lambda r, h, c, d: self._sample_lexicon("media_entity", r, h, c),
            SlotType.DATE: self._sample_date,
            SlotType.TIME: self._sample_time,
        }


    # ---- render: (canonical value text, attributes) -> CanonicalValue ------ #

    def _render(self, slot_type: SlotType, value: str, attrs: dict[str, str]) -> CanonicalValue:
        renderers: dict[SlotType, Callable[[str, dict[str, str]], tuple[str, str, dict[str, str]]]] = {
            SlotType.AMOUNT_INR: self._render_amount,
            SlotType.QUANTITY_UNIT: self._render_quantity,
            SlotType.PERCENTAGE: self._render_percentage,
            SlotType.COUNT_OR_ORDINAL: self._render_count,
            SlotType.PHONE_NUMBER: self._render_digits,
            SlotType.REFERENCE_ID: self._render_digits,
            SlotType.OTP_CODE: self._render_digits,
            SlotType.PIN_CODE: self._render_digits,
            SlotType.DATE: self._render_date,
            SlotType.TIME: self._render_time,
        }
        attrs = dict(attrs)
        if slot_type in renderers:
            canonical, surface, attrs = renderers[slot_type](value, attrs)
        else:  # curated lexicon types: the sampler already chose the surface
            canonical, surface = value, attrs.pop("surface")
        return CanonicalValue(type=slot_type, value=canonical, surface=surface, attributes=attrs)

    @staticmethod
    def _decimal(value: str, what: str) -> Decimal:
        if not isinstance(value, str) or not re.fullmatch(r"\d+(\.\d+)?", value):
            raise EntityRequestError(f"{what} value {value!r} must be plain decimal text such as '18500' or '7.5'")
        return Decimal(value)

    def _render_amount(self, value: str, attrs: dict[str, str]) -> tuple[str, str, dict[str, str]]:
        d = self._decimal(value, "amount")
        rupees = int(d)
        paise = int((d - rupees) * 100)
        if d <= 0 or d >= MAX_AMOUNT or Decimal(rupees) + Decimal(paise) / 100 != d:
            raise EntityRequestError(f"amount {value!r} must be positive, below {MAX_AMOUNT}, with whole paise")
        requested = attrs.get("style", "standard")
        if paise:
            surface = (f"{HindiNumerals.words(rupees)} रुपये " if rupees else "") + f"{HindiNumerals.words(paise)} पैसे"
            used, canonical = "standard", f"{rupees}.{paise:02d}"
        else:
            canonical = str(rupees)
            text = HindiNumerals.sau_based(rupees) if requested == "sau_based" else (
                HindiNumerals.colloquial_amount(rupees) if requested == "colloquial" else None)
            used = requested if text else "standard"
            prefix = attrs.get("approx", "")
            if prefix and (used != "standard" or prefix not in self._res.numerics.approx_prefixes):
                raise EntityRequestError(f"approximation {prefix!r} needs a standard whole-rupee amount")
            surface = f"{prefix + ' ' if prefix else ''}{text or HindiNumerals.words(rupees)} रुपये"  # the unit is always inside the span
        attrs.setdefault("style_requested", requested)
        attrs["style"] = used
        return canonical, surface, attrs

    def _unit(self, key: str) -> QuantityUnit:
        for u in self._res.numerics.quantity_units:
            if u.key == key:
                return u
        raise EntityRequestError(f"unknown quantity unit {key!r}")

    def _render_quantity(self, value: str, attrs: dict[str, str]) -> tuple[str, str, dict[str, str]]:
        m = re.fullmatch(r"(\d+(?:\.\d+)?) (\w+)", value)
        if not m:
            raise EntityRequestError(f"quantity {value!r} must look like '1.5 kg'")
        q, unit = Decimal(m.group(1)), self._unit(m.group(2))
        if q <= 0:
            raise EntityRequestError("quantity must be positive")
        if q % 1 != 0 and not unit.fractions:
            raise EntityRequestError(f"unit {unit.key} does not take fractional quantities")
        requested = attrs.get("style", "standard")
        phrase, used = HindiNumerals.number_phrase(q, requested, fractions=unit.fractions, pav=unit.pav)
        attrs.setdefault("style_requested", requested)
        attrs.update(style=used, unit=unit.key)
        return f"{_dec(q)} {unit.key}", f"{phrase} {unit.dev}", attrs

    def _render_percentage(self, value: str, attrs: dict[str, str]) -> tuple[str, str, dict[str, str]]:
        p = self._decimal(value, "percentage")
        if not 0 < p <= 100 or p != p.quantize(Decimal("0.01")):
            raise EntityRequestError(f"percentage {value!r} must be in (0, 100] with at most 2 decimals")
        requested = attrs.get("style", "decimal")
        phrase, used = HindiNumerals.number_phrase(p, requested, pav=False)
        attrs.setdefault("style_requested", requested)
        attrs["style"] = used
        return _dec(p), f"{phrase} प्रतिशत", attrs

    ORDINALS = {
        "masculine": ("पहला", "दूसरा", "तीसरा", "चौथा", "पाँचवाँ", "छठा", "सातवाँ", "आठवाँ", "नौवाँ", "दसवाँ"),
        "feminine": ("पहली", "दूसरी", "तीसरी", "चौथी", "पाँचवीं", "छठी", "सातवीं", "आठवीं", "नौवीं", "दसवीं"),
    }

    def _render_count(self, value: str, attrs: dict[str, str]) -> tuple[str, str, dict[str, str]]:
        if not re.fullmatch(r"[1-9]\d*", value):
            raise EntityRequestError(f"count {value!r} must be a positive integer without leading zeros")
        n, form = int(value), attrs.get("form", "cardinal")
        if form == "ordinal":
            agreement = attrs.get("agreement", "masculine")
            if agreement not in self.ORDINALS or not 1 <= n <= len(self.ORDINALS[agreement]):
                raise UnsupportedEntityFormat(f"ordinals are supported for 1..{len(self.ORDINALS['masculine'])} only")
            surface = self.ORDINALS[agreement][n - 1]
            attrs["agreement"] = agreement
        elif form == "year":
            if not 2000 <= n <= 2099:
                raise UnsupportedEntityFormat("years are supported for 2000..2099 only")
            surface = HindiNumerals.words(n)
        elif form == "cardinal":
            surface = HindiNumerals.words(n)
        else:
            raise EntityRequestError(f"unknown count form {form!r}")
        attrs["form"] = form
        return value, surface, attrs

    def _render_digits(self, value: str, attrs: dict[str, str]) -> tuple[str, str, dict[str, str]]:
        fmt = attrs.get("format", "")
        pattern = ID_FORMATS.get(fmt)
        if pattern is None:
            raise EntityRequestError(f"unknown digit format {fmt!r}")
        if not pattern.fullmatch(value):
            raise EntityRequestError(f"{value!r} does not satisfy format {fmt}")
        if fmt in ("aadhaar12", "apaar12") and _verhoeff_valid(value):
            raise EntityRequestError(f"{value!r} is Verhoeff-valid and is refused so it cannot be a real Aadhaar")
        if fmt == "imei15" and _luhn_valid(value):
            raise EntityRequestError(f"{value!r} passes Luhn and is refused so it cannot be a real IMEI")
        try:
            style = DigitStyle(attrs.get("digit_style", ""))
        except ValueError as exc:
            raise EntityRequestError(f"unknown digit style {attrs.get('digit_style')!r}") from exc
        attrs["synthetic"] = "true"
        if fmt == "upi":
            local, handle = value.split("@", 1)
            surface = f"{DigitReader.read(local, style)} एट द रेट {DigitReader.read(handle, style)}"
            return value, surface, attrs
        return value, DigitReader.read(value, style), attrs

    def _render_date(self, value: str, attrs: dict[str, str]) -> tuple[str, str, dict[str, str]]:
        kind = attrs.get("kind", "")
        try:
            if kind == "dom":
                day = int(value)
                if not 1 <= day <= 31 or str(day) != value:
                    raise ValueError(value)
                return value, f"{HindiCalendar.day_phrase(day)} तारीख", attrs
            if kind == "day_month":
                m = re.fullmatch(r"--(\d\d)-(\d\d)", value)
                month, day = int(m.group(1)), int(m.group(2))  # type: ignore[union-attr]
                Date(HindiCalendar.LEAP_YEAR, month, day)
                return value, f"{HindiNumerals.words(day)} {HindiCalendar.MONTHS[month - 1]}", attrs
            if kind == "dom_month":
                m = re.fullmatch(r"(this|next|last):(\d{1,2})", value)
                day = int(m.group(2))  # type: ignore[union-attr]
                if not 1 <= day <= 28:
                    raise ValueError(value)  # up to 28 so the day exists in every month
                return value, f"{HindiCalendar.WHEN_MONTH[m.group(1)]} की {HindiCalendar.day_phrase(day)} तारीख", attrs  # type: ignore[union-attr]
            if kind == "full_date":
                m = re.fullmatch(r"(\d{4})-(\d\d)-(\d\d)", value)
                year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))  # type: ignore[union-attr]
                Date(year, month, day)
                if not 2000 <= year <= 2099:
                    raise UnsupportedEntityFormat("full dates are supported for 2000..2099 only")
                return value, f"{HindiNumerals.words(day)} {HindiCalendar.MONTHS[month - 1]} {HindiNumerals.words(year)}", attrs
            if kind == "relative":
                words = {token: dev for dev, token in self._res.numerics.relative_dates}
                offset = int(value.removesuffix("d"))
                # कल / परसों are past or future: record which, so the writer can use the right tense
                attrs["direction"] = "past" if offset < 0 else ("future" if offset > 0 else "today")
                return value, words[value], attrs
            if kind == "weekday":
                m = re.fullmatch(r"(on|next):(mon|tue|wed|thu|fri|sat|sun)", value)
                name = HindiCalendar.WEEKDAYS[HindiCalendar.WEEKDAY_CODES.index(m.group(2))]  # type: ignore[union-attr]
                return value, ("अगले " if m.group(1) == "next" else "") + name, attrs  # type: ignore[union-attr]
        except UnsupportedEntityFormat:
            raise
        except (ValueError, AttributeError, KeyError, TypeError) as exc:
            raise EntityRequestError(f"invalid {kind or 'date'} value {value!r}") from exc
        raise EntityRequestError(f"unknown date kind {kind!r}")

    def _render_time(self, value: str, attrs: dict[str, str]) -> tuple[str, str, dict[str, str]]:
        m = re.fullmatch(r"([01]\d|2[0-3]):([0-5]\d)", value)
        if not m:
            raise EntityRequestError(f"time {value!r} must be HH:MM on a 24-hour clock")
        requested = attrs.get("style", "clock")
        phrase, used = HindiCalendar.clock(int(m.group(1)), int(m.group(2)), requested)
        relation = attrs.get("relation")
        if relation:
            if relation not in self._res.numerics.time_relations:
                raise EntityRequestError(f"unknown time relation {relation!r}")
            phrase = f"{phrase} {self._res.numerics.time_relations[relation]}"
        attrs.setdefault("style_requested", requested)
        attrs["style"] = used
        return value, phrase, attrs

    # ---- samplers: (rng, lower-cased hint, context, digit style) -> (value, attributes) ---- #

    def _amount_profile(self, hint: str, domain: str | None) -> tuple[AmountProfile, str]:
        n = self._res.numerics
        scored = [(_hits(hint, p.keywords), i) for i, p in enumerate(n.amount_profiles)]
        best = max(scored, key=lambda t: (t[0], -t[1]))
        by_name = {p.name: p for p in n.amount_profiles}
        if best[0] > 0:
            return n.amount_profiles[best[1]], "hint"
        if domain in n.domain_amount_profile:
            return by_name[n.domain_amount_profile[domain]], "domain"
        return by_name[n.default_amount_profile], "default"

    def _draw_amount(self, rng: random.Random, profile: AmountProfile, style: str) -> tuple[int, str]:
        n = self._res.numerics
        lo, hi, _ = _weighted(rng, {r: r[2] for r in profile.ranges})
        if style == "sau_based":
            lo2, hi2 = max(lo, 1100), min(hi, 9999)
            if lo2 <= hi2:
                step = 100 if rng.random() < 0.7 else 50
                v = max(lo2, min(hi2, round(rng.randint(lo2, hi2) / step) * step))
                if v % 1000 == 0:
                    v += 100 if v + 100 <= hi2 else -100
                return v, "sau_based"
            style = "standard"
        if style == "colloquial":
            feasible = [u for u, _ in HindiNumerals.SCALES if hi >= Decimal("1.25") * u and u >= 100]
            if feasible:
                unit = rng.choice(feasible)
                low_m = max(Decimal("1.25"), Decimal(lo) / unit)
                high_m = min(Decimal("99.75"), Decimal(hi) / unit)
                options = [Decimal(k) / 4 for k in range(int(low_m * 4), int(high_m * 4) + 1) if k % 4 != 0]
                options = [m for m in options if low_m <= m <= high_m]
                if options:
                    return int(rng.choice(options) * unit), "colloquial"
            style = "standard"
        v = rng.randint(lo, hi)
        steps = {g: w for g, w in n.amount_granularity if g * 5 <= v} or {1: 1}
        g = _weighted(rng, steps)
        return max(lo, min(hi, round(v / g) * g)), "standard"

    def _sample_amount(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        profile, source = self._amount_profile(hint, ctx.domain)
        requested = _weighted(rng, self._res.numerics.amount_styles)
        rupees, style = self._draw_amount(rng, profile, requested)
        value = Decimal(rupees)
        if style == "standard" and rupees < 10000 and rng.random() < profile.paise_prob:
            value += Decimal(rng.choice((10, 25, 50, 75))) / 100
        attrs = {"style": style, "style_requested": requested, "profile": profile.name, "profile_source": source}
        n = self._res.numerics
        if style == "standard" and value % 1 == 0 and value >= 100 and n.approx_prefixes and rng.random() < n.approx_amount_share:
            attrs["approx"] = rng.choice(n.approx_prefixes)
        return _dec(value) if value % 1 == 0 else f"{value:.2f}", attrs

    def _sample_quantity(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        n = self._res.numerics
        scored = [(_hits(hint, u.keywords), u) for u in n.quantity_units]
        top = max(s for s, _ in scored)
        if top > 0:
            unit, source = rng.choice([u for s, u in scored if s == top]), "hint"
        else:
            keys, source = (n.domain_quantity_units[ctx.domain], "domain") if ctx.domain in n.domain_quantity_units else (
                n.default_quantity_units, "default")
            unit = self._unit(rng.choice(keys))
        candidates = unit.candidates()
        q = candidates[int(len(candidates) * rng.random() ** 2)]
        return f"{_dec(q)} {unit.key}", {"style": "colloquial" if rng.random() < 0.5 else "standard", "unit_source": source}

    def _sample_percentage(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        n = self._res.numerics
        scored = [(_hits(hint, p.keywords), -i, p) for i, p in enumerate(n.percent_profiles)]
        best = max(scored)
        by_name = {p.name: p for p in n.percent_profiles}
        profile, source = (best[2], "hint") if best[0] > 0 else (by_name[n.default_percent_profile], "default")
        k = rng.randint(0, int((profile.max - profile.min) / profile.step))
        style = _weighted(rng, n.percent_style_weights)
        return _dec(profile.min + k * profile.step), {"style": style, "profile": profile.name, "profile_source": source}

    def _sample_count(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        n = self._res.numerics
        if _hits(hint, n.ordinal_keywords):
            return str(1 + int(n.ordinal_max * rng.random() ** 1.5)), {
                "form": "ordinal", "agreement": rng.choice(("masculine", "feminine")), "profile_source": "hint"}
        scored = [(_hits(hint, p.keywords), -i, p) for i, p in enumerate(n.count_profiles)]
        best = max(scored)
        profile, source = (best[2], "hint") if best[0] > 0 else (n.default_count_profile, "default")
        value = profile.min + int((profile.max - profile.min + 1) * rng.random() ** 2)
        return str(value), {"form": "year" if profile.name == "year" else "cardinal",
                            "profile": profile.name, "profile_source": source}

    @staticmethod
    def _digit_string(rng: random.Random, length: int, first: str = "0123456789") -> str:
        while True:
            s = rng.choice(first) + "".join(rng.choice("0123456789") for _ in range(length - 1))
            if _good_digits(s):
                return s

    def _bad_checksum(self, rng, length: int, first: str, check_digit, is_valid) -> str:  # type: ignore[no-untyped-def]
        """A digit string of ``length`` whose checksum does not validate."""
        while True:
            body = self._digit_string(rng, length - 1, first)
            valid = check_digit(body)
            last = str((int(valid) + 1 + rng.randrange(9)) % 10)
            if last == valid:
                last = str((int(valid) + 1) % 10)
            full = body + last
            if not is_valid(full) and _good_digits(full):
                return full

    @staticmethod
    def _letters(rng: random.Random, n: int) -> str:
        return "".join(rng.choice(SERIES_LETTERS) for _ in range(n))

    def _fictional_pan(self, rng) -> str:  # type: ignore[no-untyped-def]
        """Person-shaped PAN with holder type X, which is not an issued PAN type."""
        return f"{self._letters(rng, 3)}X{self._letters(rng, 1)}{self._digit_string(rng, 4, '123456789')}{self._letters(rng, 1)}"

    def _sample_phone(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        return self._digit_string(rng, 10, "6789"), {"format": "phone10", "digit_style": digit_style.value}

    def _reference_kind(self, hint: str, domain: str | None = None) -> str:
        for phrase in UNSUPPORTED_REFERENCE:
            if _matches(hint, phrase):
                raise UnsupportedEntityFormat(
                    f"reference format {phrase!r} is not supported by the catalog (hint: {hint!r})")
        if any(_matches(hint, p) for p in VEHICLE_PHRASES) or (
                (_matches(hint, "registration number") and domain in VEHICLE_DOMAINS)
                or (_matches(hint, "registration") and any(_matches(hint, w) for w in VEHICLE_WORDS))):
            return "vehicle"
        for kind, words in REFERENCE_KINDS:
            if any(_matches(hint, w) for w in words):
                return kind
        return REFERENCE_KINDS[-1][0]

    def _sample_reference(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        kind = self._reference_kind(hint, ctx.domain)
        if kind == "vehicle":
            letters = "".join(rng.choice(SERIES_LETTERS) for _ in range(rng.choice((1, 2))))
            value = f"{rng.choice(STATE_CODES)}{rng.randint(1, 99):02d}{letters}{rng.randint(1, 9999):04d}"
        elif kind == "policy":
            value = "".join(rng.choice(POLICY_LETTERS) for _ in range(2)) + self._digit_string(rng, 8)
        elif kind == "unit_no":
            value = f"{rng.choice('ABCDEF')}{rng.randint(101, 999)}"
        elif kind in ("aadhaar12", "apaar12"):
            value = self._bad_checksum(rng, 12, "23456789", _verhoeff_check_digit, _verhoeff_valid)
        elif kind == "imei15":
            value = self._bad_checksum(rng, 15, "123456789", _luhn_check_digit, _luhn_valid)
        elif kind == "passport":
            value = rng.choice(SERIES_LETTERS) + self._digit_string(rng, 7)
        elif kind == "pan":
            value = self._fictional_pan(rng)
        elif kind == "gstin":
            value = (f"{rng.randint(1, 37):02d}{self._fictional_pan(rng)}"
                     f"{rng.choice(SERIES_LETTERS)}Z{rng.choice(SERIES_LETTERS)}")
        elif kind == "ifsc":
            value = "FCTB0" + self._digit_string(rng, 6)  # FCTB is not a real bank code
        elif kind == "upi":
            value = self._digit_string(rng, 10, "6789") + "@" + rng.choice(UPI_HANDLES)
        elif kind == "dl":
            # Issue year 2090-2099 is not a licence that exists in 2026.
            value = (rng.choice(STATE_CODES) + f"{rng.randint(1, 99):02d}"
                     + str(rng.randint(2090, 2099)) + self._digit_string(rng, 7, "123456789"))
        else:
            shortest, longest = NUMERIC_ID_LENGTH[kind]
            first = "123456789" if kind in NONZERO_FIRST else "0123456789"
            value = self._digit_string(rng, rng.randint(shortest, longest), first)
        return value, {"format": kind, "digit_style": digit_style.value}

    def _sample_otp(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        four = re.search(r"\b(4|four)[- ]digit", hint) is not None
        return self._digit_string(rng, 4 if four else 6), {
            "format": "otp4" if four else "otp6", "digit_style": digit_style.value}

    def _sample_pin(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        if any(_matches(hint, w) for w in POSTAL_WORDS):
            postal, source = True, "hint"
        elif re.search(r"\b(atm|card|upi|debit|kiosk|gate|locker|door|safe|phone|passcode|secret|reset)\b", hint):
            postal, source = False, "hint"
        else:
            postal, source = ctx.domain in POSTAL_DOMAINS, "domain_default"
        if postal:
            return self._digit_string(rng, 6, "12345678"), {
                "format": "postal6", "pin_kind": "postal", "pin_kind_source": source, "digit_style": digit_style.value}
        return self._digit_string(rng, 4), {
            "format": "pin4", "pin_kind": "secret", "pin_kind_source": source, "digit_style": digit_style.value}

    def _pick_entry(self, entries: Sequence[LexEntry], rng: random.Random, hint: str, domain: str | None,
                    restrict: Callable[[LexEntry], bool] | None = None) -> tuple[LexEntry, str]:
        pool = [e for e in entries if restrict is None or restrict(e)]
        if not pool:
            raise EntityRequestError("no curated entries satisfy the requested constraints")
        scored = [(_hits(hint, e.keywords), e) for e in pool]
        top = max(s for s, _ in scored)
        if top > 0:
            return rng.choice([e for s, e in scored if s == top]), "hint"
        # sample() still falls through so a direct caller gets a value. Briefs use value_from_brief
        # and never reach this branch: a miss there is a new surface, or the entity is refused.
        tags = set(self._res.lexicon.domain_tags.get(domain or "", ()))
        tagged = [e for e in pool if tags & set(e.tags)]
        if tagged:
            return rng.choice(tagged), "domain"
        return rng.choice(pool), "generic"

    def _sample_lexicon(self, kind: str, rng: random.Random, hint: str, ctx: EntityContext) -> tuple[str, dict[str, str]]:
        entry, source = self._pick_entry(getattr(self._res.lexicon, kind), rng, hint, ctx.domain)
        return entry.roman, {"surface": entry.dev, "match_source": source}

    def _sample_relation(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        entry, source = self._pick_entry(self._res.lexicon.relation, rng, hint, None)
        return entry.roman, {"surface": entry.dev, "match_source": source, "gender": entry.gender.value if entry.gender else ""}

    def _sample_person(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        gender, source = ctx.person_gender, "context"
        if gender is None:
            male, female = any(_matches(hint, w) for w in MALE_CUES), any(_matches(hint, w) for w in FEMALE_CUES)
            if male != female:
                gender, source = (Gender.MALE if male else Gender.FEMALE), "hint"
            else:
                source = "random"
        if ctx.region is not None and ctx.region not in self._regions:
            raise EntityRequestError(f"unknown region {ctx.region!r}; available: {self._regions}")
        pool = [e for e in self._res.names.entries
                if (gender is None or e.gender == gender) and (ctx.region is None or e.region == ctx.region)]
        entry = rng.choice(pool)
        return entry.roman, {"surface": entry.dev, "gender": entry.gender.value, "region": entry.region or "",  # type: ignore[union-attr]
                             "gender_source": source}

    def _sample_place(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        p = self._res.places
        entries = [e for e in p.entries if ctx.region is None or e.region in (None, ctx.region)]
        generic = [e for e in entries if e.kind == "generic"]
        scored = [(_hits(hint, e.keywords), e) for e in generic]
        top = max((s for s, _ in scored), default=0)
        if top > 0:
            entry, source = rng.choice([e for s, e in scored if s == top]), "hint"
        else:
            kinds = [k for k, words in p.place_kind_keywords.items() if _hits(hint, words)]
            if kinds:
                kind, source = rng.choice(kinds), "hint"
            else:
                kind, source = _weighted(rng, {k: w for k, w in p.default_place_weights.items()
                                               if any(e.kind == k for e in entries)}), "default"
            pool = [e for e in entries if e.kind == kind]
            if not pool:
                raise EntityRequestError(f"no {kind} places for region {ctx.region!r}")
            entry = rng.choice(pool)
        return entry.roman, {"surface": entry.dev, "place_kind": entry.kind or "", "region": entry.region or "",
                             "match_source": source}

    def _sample_date(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        n = self._res.numerics
        named = [i for i, w in enumerate(WEEKDAY_NAMES) if _matches(hint, w)]
        kind = "weekday" if named else _weighted(rng, n.date_kind_weights)
        weights = {d: n.date_day_weights.get(d, 1.0) for d in range(1, 32)}

        def day_for(year: int, month: int) -> int:
            last = calendar.monthrange(year, month)[1]
            return _weighted(rng, {d: w for d, w in weights.items() if d <= last})

        if kind == "dom":
            return str(_weighted(rng, weights)), {"kind": kind}
        if kind == "dom_month":
            return f"{rng.choice(('this', 'next', 'last'))}:{_weighted(rng, {d: w for d, w in weights.items() if d <= 28})}", {"kind": kind}
        if kind == "day_month":
            month = rng.randint(1, 12)
            return f"--{month:02d}-{day_for(HindiCalendar.LEAP_YEAR, month):02d}", {"kind": kind}
        if kind == "full_date":
            year, month = rng.choice(n.date_years), rng.randint(1, 12)
            return f"{year}-{month:02d}-{day_for(year, month):02d}", {"kind": kind}
        if kind == "relative":
            return rng.choice(n.relative_dates)[1], {"kind": kind}
        idx = rng.choice(named) if named else rng.randrange(7)
        return f"{rng.choice(('on', 'next'))}:{HindiCalendar.WEEKDAY_CODES[idx]}", {"kind": "weekday"}

    def _sample_time(self, rng, hint, ctx, digit_style):  # type: ignore[no-untyped-def]
        windows = [w for name, w in PERIOD_WINDOWS.items() if _matches(hint, name)]
        lo, hi = rng.choice(windows) if windows else (7, 21)
        minute = _weighted(rng, {0: 4, 30: 4, 15: 2, 45: 2, **{m: 1 for m in range(5, 60, 5) if m % 15}})
        if rng.random() < 0.1:
            minute = rng.randint(1, 59)
        style = _weighted(rng, self._res.numerics.time_style_weights)
        attrs = {"style": style}
        n = self._res.numerics
        if n.time_relations and rng.random() < n.time_relation_share:
            attrs["relation"] = rng.choice(sorted(n.time_relations))
        return f"{rng.randint(lo, hi):02d}:{minute:02d}", attrs


# --------------------------------------------------------------------------- #
# Hard cases
# --------------------------------------------------------------------------- #

#: Claims that make sense to deny or affirm, by the type of entity they are about.
NEGATION_ACTIONS: dict[SlotType | None, tuple[NegatedAction, ...]] = {
    SlotType.AMOUNT_INR: (NegatedAction.PAID, NegatedAction.RECEIVED, NegatedAction.REFUNDED, NegatedAction.SENT, NegatedAction.APPROVED),
    SlotType.PERCENTAGE: (NegatedAction.AGREED, NegatedAction.APPROVED),
    SlotType.QUANTITY_UNIT: (NegatedAction.ORDERED, NegatedAction.DELIVERED, NegatedAction.RECEIVED),
    SlotType.COUNT_OR_ORDINAL: (NegatedAction.ORDERED, NegatedAction.DELIVERED, NegatedAction.BOOKED),
    SlotType.PHONE_NUMBER: (NegatedAction.CALLED, NegatedAction.SHARED),
    SlotType.REFERENCE_ID: (NegatedAction.SENT, NegatedAction.RECEIVED, NegatedAction.APPLIED),
    SlotType.OTP_CODE: (NegatedAction.SHARED, NegatedAction.RECEIVED),
    SlotType.PIN_CODE: (NegatedAction.SHARED,),
    SlotType.DATE: (NegatedAction.BOOKED, NegatedAction.AGREED, NegatedAction.CANCELLED),
    SlotType.TIME: (NegatedAction.BOOKED, NegatedAction.AGREED, NegatedAction.CALLED),
    SlotType.PERSON_NAME: (NegatedAction.CALLED, NegatedAction.SIGNED, NegatedAction.AGREED),
    SlotType.RELATION: (NegatedAction.CALLED, NegatedAction.AGREED),
    SlotType.ORGANIZATION: (NegatedAction.APPROVED, NegatedAction.SIGNED, NegatedAction.CALLED),
    SlotType.PLACE: (NegatedAction.DELIVERED, NegatedAction.BOOKED),
    SlotType.EVENT: (NegatedAction.BOOKED, NegatedAction.AGREED, NegatedAction.CANCELLED),
    SlotType.ITEM_PRODUCT: (NegatedAction.ORDERED, NegatedAction.DELIVERED, NegatedAction.RECEIVED),
    SlotType.DOCUMENT_OR_SCHEME: (NegatedAction.SIGNED, NegatedAction.APPLIED, NegatedAction.APPROVED, NegatedAction.RECEIVED),
    SlotType.MEDIA_ENTITY: (NegatedAction.RECEIVED, NegatedAction.AGREED),
    None: (NegatedAction.AGREED, NegatedAction.CALLED, NegatedAction.SIGNED, NegatedAction.CANCELLED, NegatedAction.APPROVED),
}
CONFUSABLE_MONTHS = ((6, 7), (3, 5), (9, 11), (8, 10), (2, 3), (1, 7))


# Same number, a measure a speaker might grab instead. किलो/लीटर is the cross-family slip.
_UNIT_SWAPS: dict[str, tuple[str, ...]] = {
    "kg": ("gram", "litre"),
    "gram": ("kg",),
    "litre": ("kg",),
    "quintal": ("kg", "tonne"),
    "tonne": ("quintal",),
    "km": ("metre",),
    "metre": ("km",),
    "acre": ("bigha",),
    "bigha": ("acre",),
    "minute": ("hour",),
    "hour": ("minute",),
    "day": ("month",),
    "month": ("day",),
}


def _nearby_group(g: int, single_digit: bool = False) -> list[int]:
    """Sound-alike alternatives for a 1-99 group: चार/चालीस and पंद्रह/पचास. Not ±5 or ±10."""
    if single_digit:
        out = {g + 1, g - 1, g + 2, g - 2}
        return sorted(v for v in out if 1 <= v <= 9 and v != g)
    out: set[int] = set()
    if 13 <= g <= 19:
        out.add((g - 10) * 10)  # पंद्रह <-> पचास
    if 4 <= g <= 9:  # चार/चालीस, सात/सत्तर, and the same pattern through नौ/नब्बे
        out.add(g * 10)
    if g % 10 == 0 and 30 <= g <= 90:
        out.add(g // 10 + 10)  # पचास <-> पंद्रह
    if g in (40, 60, 70, 80, 90):
        out.add(g // 10)  # चालीस <-> चार, and the same for सात/सत्तर through नौ/नब्बे
    return sorted(v for v in out if 1 <= v <= 99 and v != g)


def _nearby_ints(n: int) -> list[int]:
    """Nearby confusable integers made by changing one nonzero Indian-grouped component of ``n``."""
    parts = ((10**7, n // 10**7, False), (10**5, n // 10**5 % 100, False), (1000, n // 1000 % 100, False),
             (100, n // 100 % 10, True), (1, n % 100, False))
    out: set[int] = set()
    for scale, g, single in parts:
        if g <= 0 or (scale == 10**7 and g > 99):
            continue
        for g2 in _nearby_group(g, single):
            new = n + (g2 - g) * scale
            if 1 <= new < MAX_AMOUNT:
                out.add(new)
    return sorted(out)


#: Slot types that can be said approximately or relative to now.
APPROXIMATE_SLOT_TYPES = frozenset((SlotType.AMOUNT_INR, SlotType.TIME, SlotType.DATE))


