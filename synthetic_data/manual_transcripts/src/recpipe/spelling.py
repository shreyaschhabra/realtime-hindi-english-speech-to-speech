"""Hindi number, digit, calendar and clock spelling, plus the check-digit helpers. Pure functions, no resources, no randomness.

Provenance: HindiNumerals, DigitReader, HindiCalendar (month, weekday, clock) and the Verhoeff helpers are COPIED from the synthetic
pipeline (sdg-reference, branch final_v1, commit ce50b7b, ``src/sdg/entities.py``) with its error type and enum replaced by this
module's own. From here on this copy belongs to Pipeline R: a change to the synthetic pipeline does not change it, and its behaviour is
pinned by ``tests/test_spelling.py``. No taxonomy, lexicon or scenario content is copied; these are language mechanics.

New here (not in the synthetic pipeline): approximations and ranges, relative weekdays and dates, relative times.
Every output is plain Devanagari words: no digits, no hyphens, no Latin letters.
"""

from __future__ import annotations

import re
from decimal import Decimal
from enum import StrEnum


class SpellingError(ValueError):
    """A value cannot be spelled (out of range, bad characters, invalid combination)."""


class DigitStyle(StrEnum):
    HINDI_NAMES = "hindi_names"
    ENGLISH_NAMES = "english_names"
    GROUPED = "grouped"
    ENGLISH_GROUPED = "english_grouped"


class HindiNumerals:
    """Hindi number words. One canonical spelling per number.

    The 0-99 table is irregular and hand-written; larger numbers are composed with करोड़ / लाख / हज़ार / सौ in the Indian grouping.
    Colloquial forms (डेढ़, ढाई, सवा, साढ़े, पौने, पाव, आधा) are produced only for exact quarter multiples; otherwise ``None``.
    """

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
            raise SpellingError(f"cannot spell {n!r}: need an int in [0, {cls.MAX_EXCLUSIVE})")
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

        ``style`` is ``standard`` | ``colloquial`` | ``decimal``. Integers use the colloquial form (250000 -> ढाई लाख) only on
        request. A non-integer quarter multiple is always read with its Hindi multiplier (3.75 -> पौने चार) unless ``decimal`` is
        requested; any other decimal is read with दशमलव.
        """
        if q < 0:
            raise SpellingError("negative numbers are not supported")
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
    """Reads digit strings and letters aloud in Devanagari for the four digit styles."""

    ENGLISH = ("ज़ीरो", "वन", "टू", "थ्री", "फोर", "फाइव", "सिक्स", "सेवन", "एट", "नाइन")
    HINDI = ("शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ")
    LETTERS = {
        "A": "ए", "B": "बी", "C": "सी", "D": "डी", "E": "ई", "F": "एफ", "G": "जी", "H": "एच", "I": "आई",
        "J": "जे", "K": "के", "L": "एल", "M": "एम", "N": "एन", "O": "ओ", "P": "पी", "Q": "क्यू", "R": "आर",
        "S": "एस", "T": "टी", "U": "यू", "V": "वी", "W": "डब्ल्यू", "X": "एक्स", "Y": "वाई", "Z": "ज़ेड",
    }
    EN_TEENS = ("टेन", "इलेवन", "ट्वेल्व", "थर्टीन", "फोर्टीन", "फिफ्टीन", "सिक्सटीन", "सेवेन्टीन", "एटीन", "नाइन्टीन")
    EN_TENS = ("", "", "ट्वेंटी", "थर्टी", "फोर्टी", "फिफ्टी", "सिक्सटी", "सेवेंटी", "एटी", "नाइंटी")

    @classmethod
    def read(cls, text: str, style: DigitStyle) -> str:
        """Read an alphanumeric string. Letters use English letter names in every style."""
        if not re.fullmatch(r"[A-Z0-9]+", text):
            raise SpellingError(f"only upper-case letters and digits can be read aloud, got {text!r}")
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
            chunk = run[i:i + 2]
            if len(chunk) == 1:
                out.append(cls.HINDI[int(chunk)])
            elif chunk[0] == chunk[1]:
                out.append(f"डबल {cls.ENGLISH[int(chunk[0])]}")
            elif chunk[0] == "0":
                out.append(f"ज़ीरो {cls.HINDI[int(chunk[1])]}")
            else:
                out.append(HindiNumerals.ONES_TO_99[int(chunk)])
        return " ".join(out)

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
    """Month, weekday, date and clock phrases (clock and day phrases copied; relative forms are new)."""

    MONTHS = ("जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर")
    WEEKDAYS = ("सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार")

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
            raise SpellingError(f"invalid time {hour}:{minute}")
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

    # ---- new in Pipeline R ------------------------------------------------------------------------------------------- #

    WHEN_WEEKDAY = {"next": "अगले", "this": "इस", "last": "पिछले"}
    WHEN_WEEK = {"next": "अगले हफ़्ते", "this": "इस हफ़्ते", "last": "पिछले हफ़्ते"}
    WHEN_MONTH = {"next": "अगले महीने", "this": "इस महीने", "last": "पिछले महीने"}
    TIME_SUFFIX = {"after": "के बाद", "before": "से पहले", "around": "के आसपास"}

    @classmethod
    def relative_weekday(cls, weekday: int, when: str) -> str:
        """अगले बुधवार / इस बुधवार / पिछले बुधवार. ``weekday`` 0 = Monday."""
        if not 0 <= weekday <= 6 or when not in cls.WHEN_WEEKDAY:
            raise SpellingError(f"bad relative weekday {weekday!r}, {when!r}")
        return f"{cls.WHEN_WEEKDAY[when]} {cls.WEEKDAYS[weekday]}"

    @classmethod
    def weekday_of_week(cls, weekday: int, when: str) -> str:
        """अगले हफ़्ते सोमवार को."""
        if not 0 <= weekday <= 6 or when not in cls.WHEN_WEEK:
            raise SpellingError(f"bad week phrase {weekday!r}, {when!r}")
        return f"{cls.WHEN_WEEK[when]} {cls.WEEKDAYS[weekday]} को"

    @classmethod
    def day_of_month(cls, day: int, when: str) -> str:
        """अगले महीने की पंद्रह तारीख; day 1 is पहली तारीख."""
        if not 1 <= day <= 31 or when not in cls.WHEN_MONTH:
            raise SpellingError(f"bad day of month {day!r}, {when!r}")
        return f"{cls.WHEN_MONTH[when]} की {cls.day_phrase(day)} तारीख"

    @classmethod
    def absolute_date(cls, day: int, month: int) -> str:
        """पंद्रह अक्टूबर; day 1 is पहली अक्टूबर."""
        if not (1 <= month <= 12 and 1 <= day <= 31):
            raise SpellingError(f"bad date {day!r}/{month!r}")
        return f"{cls.day_phrase(day)} {cls.MONTHS[month - 1]}"

    @classmethod
    def relative_time(cls, hour: int, minute: int, relation: str) -> str:
        """शाम को पाँच बजे के बाद. Uses the clock form when the minute allows it."""
        if relation not in cls.TIME_SUFFIX:
            raise SpellingError(f"bad time relation {relation!r}")
        phrase, _ = cls.clock(hour, minute, "clock")
        return f"{phrase} {cls.TIME_SUFFIX[relation]}"


ABOUT_PREFIXES = ("करीब", "लगभग", "यही कोई")


def about(n: int, prefix: str = "करीब") -> str:
    """An approximate value: करीब पाँच सौ. The prefix must be one of ``ABOUT_PREFIXES``."""
    if prefix not in ABOUT_PREFIXES:
        raise SpellingError(f"unknown prefix {prefix!r}")
    return f"{prefix} {HindiNumerals.words(n)}"


def approximate_range(low: int, high: int) -> str:
    """Two close numbers said together as Hindi speakers do: 2000, 3000 -> दो तीन हज़ार; 10, 12 -> दस बारह.

    The scale word is said once, after both numbers. ``high`` must be above ``low`` and at most twice it, and both must be
    exact multiples of the same scale (हज़ार, लाख, करोड़, सौ), otherwise the two numbers are said plainly one after the other.
    """
    if not 0 < low < high <= 2 * low:
        raise SpellingError(f"a range needs 0 < low < high <= 2 x low, got {low}, {high}")
    for unit, word in HindiNumerals.SCALES:
        limit = 10 if unit == 100 else 100  # 'पाँच छह सौ' is natural; 'पंद्रह बीस सौ' is not
        if low % unit == 0 and high % unit == 0 and high // unit < limit:
            return f"{HindiNumerals.words(low // unit)} {HindiNumerals.words(high // unit)} {word}"
    if high < 100:
        return f"{HindiNumerals.words(low)} {HindiNumerals.words(high)}"
    raise SpellingError(f"{low} and {high} share no scale; say them separately")


# ---------------------------------------------------------------------------------------------------------------------- #
# Check digits (copied). Aadhaar-like values must FAIL the Verhoeff check so none can equal a real identifier.
# ---------------------------------------------------------------------------------------------------------------------- #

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


def verhoeff_valid(num: str) -> bool:
    """True when ``num`` is a Verhoeff-valid digit string (the check Aadhaar uses)."""
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(body: str) -> str:
    """The check digit that would make ``body + digit`` Verhoeff-valid."""
    c = 0
    for i, ch in enumerate(reversed(body)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])
