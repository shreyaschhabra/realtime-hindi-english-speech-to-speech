"""Entity value generators: code, never a model, chooses every value and its spoken (Devanagari) form.

``ValueFactory.draw(cls, subform, ...)`` returns a ``Value``: the entity class, its subform, the exact surface a transcript must contain
(plain Devanagari words, no digits), a canonical form (the digit or id string, or the number as text) and a few attributes. Draws are
deterministic: the same seed and the same sequence of calls give the same values.

A ``ValueLedger`` inside the factory enforces the set-wide rules of the plan: no digit or id string is ever used twice; a full person
name at most ``overlap.name_use_max`` times and a first name at most ``FIRST_NAME_USE_MAX`` times; one organisation or place at most
``overlap.org_or_place_class_share_max`` of its class; OTP and PIN values at most ``coverage.otp_pin_entity_share_max`` of all entities.

Safety rules (plan 3.4): phone numbers are ten digits starting 6 to 9 and never look patterned; no four-digit code equals a known
helpline or a year; Aadhaar-like numbers deliberately FAIL the Verhoeff check; bank codes in IFSC-like values are invented and
checked against real prefixes. Numbers are random, so a value can by chance equal a real person's number or plate: accepted and stated.
"""

from __future__ import annotations

import hashlib
import math
import random
import string
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from recpipe.config import PipelineConfig
from recpipe.lexicon import Lexicons, Town
from recpipe.spelling import (DigitReader, DigitStyle, HindiCalendar, HindiNumerals, SpellingError, about, approximate_range, verhoeff_check_digit,
                              verhoeff_valid)
from recpipe.taxonomy import Taxonomy

FIRST_NAME_USE_MAX = 12  # owner decision 30 Oct: a full name at most 3 uses, a first name at most 12
MAX_ATTEMPTS = 200
HELPLINES = frozenset({"112", "100", "101", "102", "108", "181", "1098", "1930", "1915", "1551", "139", "1947", "1800"})
REAL_IFSC_PREFIXES = frozenset("SBIN HDFC ICIC UTIB KKBK PUNB BARB CNRB UBIN IDIB YESB INDB IBKL BKID MAHB CBIN UCBA ANDB ALLA SYNB VIJB ORBC".split())
INVENTED_BANK_CODES = ("NVJB", "CHDB", "SPTB", "SWRB", "DNDB", "ARNB", "SGMB", "NVDB")
STATE_CODES = ("MH", "DL", "UP", "BR", "RJ", "GJ", "KA", "TN", "WB", "MP", "PB", "HR", "KL", "OD", "JH", "CG", "TS", "AP", "AS", "UK")
SERIES_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"  # no I or O, as on real plates
PAN_FOURTH = "PCHFATBLJG"
MAGNITUDE_WEIGHTS = {"small": 0.20, "medium": 0.55, "large": 0.22, "huge": 0.03}
RELATIVE_DATE_KINDS = {"relative_day": 0.35, "relative_weekday": 0.25, "weekday_of_week": 0.15, "day_of_month": 0.25}
COUNT_NOUNS = (("दिन", "दिन"), ("बार", "बार"), ("आदमी", "आदमी"), ("महीना", "महीने"), ("हफ्ता", "हफ्ते"), ("साल", "साल"), ("कमरा", "कमरे"),
               ("टिकट", "टिकट"), ("पैकेट", "पैकेट"), ("किताब", "किताबें"))
QUANTITY_UNITS = (("किलो", 1, 80), ("लीटर", 1, 150), ("क्विंटल", 1, 40), ("बोरी", 1, 80), ("मीटर", 2, 60), ("ग्राम", 50, 900), ("बीघा", 1, 25), ("दर्जन", 1, 12))
ORDINALS = ("पहली बार", "दूसरी बार", "तीसरी बार", "चौथी बार", "पहली किस्त", "दूसरी किस्त", "तीसरी किस्त", "छठी तारीख", "पाँचवीं तारीख", "दसवीं तारीख")
PERCENTAGES = ("0.5", "1", "1.5", "2", "2.5", "3", "4", "5", "6", "7", "7.5", "8", "8.5", "9", "10", "12", "12.5", "15", "18", "20", "25", "30")
DURATION_UNITS = (("मिनट", (5, 10, 15, 20, 30, 45)), ("घंटे", (2, 3, 4, 5, 6, 8, 10)), ("दिन", (2, 3, 5, 7, 10, 15)))
SUBFORMS = {
    "person": ("full",), "place": ("town", "landmark"), "org": ("public", "company"), "product": ("generic",),
    "amount": ("rupees",), "number": ("count", "quantity_unit", "percentage", "ordinal"), "date": ("absolute", "relative"),
    "time": ("clock", "relative", "duration", "deadline"), "phone": ("mobile_10_digit",),
    "account_id": ("bank_account", "reference", "policy", "order", "ticket", "pnr", "vehicle", "aadhaar_like", "pan_like", "ifsc_like", "otp", "pin"),
}


class ValueDrawError(ValueError):
    """A value cannot be drawn (unknown class or subform, or the ledger rules leave nothing to draw)."""


@dataclass(frozen=True)
class Value:
    cls: str
    subform: str
    surface: str
    canonical: str
    attrs: dict[str, str] = field(default_factory=dict)


@dataclass
class ValueLedger:
    """What has been used so far. ``accept`` registers a value; ``allows`` says whether a value may still be used."""

    cfg: PipelineConfig
    strings: set[str] = field(default_factory=set)
    full_names: Counter[str] = field(default_factory=Counter)
    first_names: Counter[str] = field(default_factory=Counter)
    class_surfaces: dict[str, Counter[str]] = field(default_factory=dict)
    entities: int = 0
    otp_pin: int = 0
    # Set-wide caps are measured against the FINAL totals (known once all seeds exist), not the running total, which is misleading early on.
    expected_class_totals: dict[str, int] = field(default_factory=dict)
    expected_entities: int | None = None

    def allows(self, v: Value) -> bool:
        if v.cls in ("phone", "account_id") and v.canonical in self.strings:
            return False
        if v.cls == "person":
            first = v.attrs.get("first", "")
            if self.full_names[v.canonical] >= self.cfg.overlap.name_use_max or self.first_names[first] >= FIRST_NAME_USE_MAX:
                return False
        if v.cls in ("org", "place") and v.cls in self.expected_class_totals:
            limit = max(1, math.floor(self.cfg.overlap.org_or_place_class_share_max * self.expected_class_totals[v.cls]))
            if self.class_surfaces.get(v.cls, Counter())[v.surface] >= limit:
                return False
        if v.subform in ("otp", "pin") and self.expected_entities is not None:
            if self.otp_pin + 1 > math.floor(self.cfg.coverage.otp_pin_entity_share_max * self.expected_entities):
                return False
        return True

    def accept(self, v: Value) -> None:
        self.entities += 1
        if v.cls in ("phone", "account_id"):
            self.strings.add(v.canonical)
        if v.cls == "person":
            self.full_names[v.canonical] += 1
            self.first_names[v.attrs.get("first", "")] += 1
        if v.cls in ("org", "place"):
            self.class_surfaces.setdefault(v.cls, Counter())[v.surface] += 1
        if v.subform in ("otp", "pin"):
            self.otp_pin += 1


def _patterned(s: str) -> bool:
    """True for digit strings that look made up: runs of three, long ascending or descending stretches, repeated halves, palindromes."""
    digits = [c for c in s if c.isdigit()]
    if len(digits) < 4:
        return False
    run = 1
    for a, b in zip(digits, digits[1:]):
        run = run + 1 if a == b else 1
        if run >= 3:
            return True
    up = down = 1
    for a, b in zip(digits, digits[1:]):
        up = up + 1 if int(b) - int(a) == 1 else 1
        down = down + 1 if int(a) - int(b) == 1 else 1
        if up >= 4 or down >= 4:
            return True
    joined = "".join(digits)
    half = len(joined) // 2
    return joined == joined[::-1] or (len(joined) % 2 == 0 and joined[:half] == joined[half:])


class ValueFactory:
    def __init__(self, cfg: PipelineConfig, taxonomy: Taxonomy, lexicons: Lexicons, seed: str | None = None) -> None:
        self._cfg = cfg
        self._tax = taxonomy
        self._lex = lexicons
        self._seed = seed if seed is not None else cfg.planner.seed
        self.ledger = ValueLedger(cfg)
        self._max_digits = cfg.reader_text.max_digit_string_length

    def expect(self, class_totals: dict[str, int], total_entities: int) -> None:
        """Tell the ledger the final totals (facts per class, all entities) so the set-wide share caps can be applied exactly."""
        self.ledger.expected_class_totals = dict(class_totals)
        self.ledger.expected_entities = total_entities

    def _rng(self, key: str, attempt: int) -> random.Random:
        digest = hashlib.sha256(f"{self._seed}|values|{key}|{attempt}".encode()).hexdigest()
        return random.Random(int(digest, 16))

    # ---- public --------------------------------------------------------------------------------------------------- #

    def draw(self, cls: str, subform: str, *, key: str, domain: str | None = None, gender: str | None = None, region: str | None = None,
             digit_style: str = "hindi_names", allow_non_hindi_region: bool = False, kind: str | None = None) -> Value:
        """Draw one value. ``key`` names the draw (for example the clip id and slot) and makes it reproducible; ``kind`` forces a variant
        (an amount magnitude, a date kind). Raises ``ValueDrawError`` for an unknown class or subform or when nothing allowed is left."""
        if cls not in SUBFORMS or subform not in SUBFORMS[cls]:
            raise ValueDrawError(f"unknown entity {cls!r}/{subform!r}")
        style = DigitStyle(digit_style)
        for attempt in range(MAX_ATTEMPTS):
            rng = self._rng(f"{cls}/{subform}/{key}", attempt)
            value = self._make(rng, cls, subform, domain=domain, gender=gender, region=region, style=style, allow_far=allow_non_hindi_region, kind=kind)
            if self.ledger.allows(value):
                self.ledger.accept(value)
                return value
        raise ValueDrawError(f"no allowed {cls}/{subform} value left for {key!r} after {MAX_ATTEMPTS} tries")

    # ---- dispatch ------------------------------------------------------------------------------------------------- #

    def _make(self, rng: random.Random, cls: str, subform: str, *, domain: str | None, gender: str | None, region: str | None, style: DigitStyle,
              allow_far: bool, kind: str | None) -> Value:
        if cls == "person":
            return self._person(rng, gender, region)
        if cls == "place":
            return self._place(rng, subform, region, allow_far)
        if cls == "org":
            return self._pick_named(rng, "org", subform, domain)
        if cls == "product":
            return self._pick_named(rng, "product", subform, domain)
        if cls == "amount":
            return self._amount(rng, kind)
        if cls == "number":
            return self._number(rng, subform)
        if cls == "date":
            return self._date(rng, subform, kind)
        if cls == "time":
            return self._time(rng, subform)
        if cls == "phone":
            return self._phone(rng, style)
        return self._account(rng, subform, style)

    # ---- names, places, organisations, products ------------------------------------------------------------------------ #

    def _person(self, rng: random.Random, gender: str | None, region: str | None) -> Value:
        gender = {"female": "f", "male": "m"}.get(gender, gender) if gender else None  # slots say female/male, the lexicon says f/m
        firsts = [f for f in self._lex.first_names if (gender is None or f.gender == gender) and (region is None or f.region in (region, "pan_india"))]
        surnames = [s for s, r in self._lex.surnames if region is None or r in (region, "pan_india")]
        if not firsts or not surnames:
            raise ValueDrawError(f"no names for gender {gender!r}, region {region!r}")
        first = rng.choice(firsts)
        last = rng.choice(surnames)
        full = f"{first.name} {last}"
        return Value("person", "full", full, full, {"first": first.name, "surname": last, "gender": first.gender, "region": first.region})

    def _place(self, rng: random.Random, subform: str, region: str | None, allow_far: bool) -> Value:
        if subform == "landmark":
            phrase = rng.choice(self._lex.landmarks)
            return Value("place", "landmark", phrase, phrase)
        near = ("north_hindi", "north_other")
        pool: list[Town] = [t for t in self._lex.towns if (region is None and (allow_far or t.region in near)) or (region is not None and t.region == region)]
        if not pool:
            raise ValueDrawError(f"no towns for region {region!r}")
        town = rng.choice(pool)
        return Value("place", "town", town.name, town.name, {"state": town.state, "region": town.region})

    def _pick_named(self, rng: random.Random, cls: str, subform: str, domain: str | None) -> Value:
        if cls == "org":
            options = [(o.name, o.kind) for o in self._lex.orgs if (domain is None or o.domain == domain) and (subform == "any" or o.kind == subform)]
        else:
            options = [(name, "generic") for d, name in self._lex.products if domain is None or d == domain]
        if not options:
            raise ValueDrawError(f"no {cls} entries for domain {domain!r} and subform {subform!r}")
        name, kind = rng.choice(options)
        return Value(cls, subform, name, name, {"kind": kind})

    # ---- amounts and numbers --------------------------------------------------------------------------------------------- #

    def _amount(self, rng: random.Random, kind: str | None) -> Value:
        magnitude = kind or rng.choices(list(MAGNITUDE_WEIGHTS), weights=list(MAGNITUDE_WEIGHTS.values()))[0]
        if magnitude == "small":
            value = rng.choice([rng.randrange(5, 100, 5), rng.randrange(100, 1000, 50), rng.randrange(100, 1000)])
        elif magnitude == "medium":
            value = self._round_number(rng, 1000, 100_000)
        elif magnitude == "large":
            value = self._round_number(rng, 100_000, 2_500_000, lakh=True)
        elif magnitude == "huge":
            value = rng.randrange(1, 20) * 10_000_000 + rng.choice([0, 0, 2_500_000, 5_000_000])
        else:
            raise ValueDrawError(f"unknown amount magnitude {magnitude!r}")
        surface, style = self._spell_amount(rng, value)
        return Value("amount", "rupees", surface, str(value), {"magnitude": magnitude, "style": style})

    @staticmethod
    def _round_number(rng: random.Random, low: int, high: int, lakh: bool = False) -> int:
        step = rng.choices([500, 100, 50, 0], weights=[0.5, 0.25, 0.10, 0.15])[0]
        if lakh:
            step = rng.choice([25_000, 50_000, 10_000, 100_000])
        if step == 0:
            return rng.randrange(low, high)
        return max(low, rng.randrange(low // step, high // step) * step)

    @staticmethod
    def _spell_amount(rng: random.Random, value: int) -> tuple[str, str]:
        unit = "रुपया" if value == 1 else "रुपये"
        colloquial = HindiNumerals.colloquial_amount(value)
        if colloquial and rng.random() < 0.6:
            return f"{colloquial} {unit}", "colloquial"
        sau = HindiNumerals.sau_based(value)
        if sau and rng.random() < 0.35:
            return f"{sau} {unit}", "sau_based"
        return f"{HindiNumerals.words(value)} {unit}", "standard"

    def _number(self, rng: random.Random, subform: str) -> Value:
        if subform == "count":
            n = rng.choice([1, *range(2, 31)])
            singular, plural = rng.choice(COUNT_NOUNS)
            return Value("number", "count", f"{HindiNumerals.words(n)} {singular if n == 1 else plural}", str(n), {"noun": singular})
        if subform == "quantity_unit":
            unit, low, high = rng.choice(QUANTITY_UNITS)
            q = Decimal(rng.randrange(low, high + 1))
            if unit != "ग्राम" and rng.random() < 0.3:
                q += rng.choice([Decimal("0.5"), Decimal("0.25"), Decimal("0.75")])
            phrase, _ = HindiNumerals.number_phrase(q, "standard")
            return Value("number", "quantity_unit", f"{phrase} {unit}", format(q, "f"), {"unit": unit})
        if subform == "percentage":
            q = Decimal(rng.choice(PERCENTAGES))
            phrase, _ = HindiNumerals.number_phrase(q, "standard")
            return Value("number", "percentage", f"{phrase} प्रतिशत", format(q, "f"))
        phrase = rng.choice(ORDINALS)
        return Value("number", "ordinal", phrase, phrase)

    # ---- dates and times -------------------------------------------------------------------------------------------------- #

    def _date(self, rng: random.Random, subform: str, kind: str | None) -> Value:
        chosen = "absolute" if subform == "absolute" else (kind or rng.choices(list(RELATIVE_DATE_KINDS), weights=list(RELATIVE_DATE_KINDS.values()))[0])
        if chosen == "absolute":
            month = rng.randrange(1, 13)
            day = rng.randrange(1, (28 if month == 2 else 30 if month in (4, 6, 9, 11) else 31) + 1)
            return Value("date", "absolute", HindiCalendar.absolute_date(day, month), f"{month:02d}-{day:02d}", {"kind": "absolute"})
        if chosen == "relative_day":
            word = rng.choice(["कल", "परसों", "आज"])
            return Value("date", "relative", word, word, {"kind": chosen})
        when = rng.choice(["next", "this", "last"])
        if chosen == "relative_weekday":
            wd = rng.randrange(7)
            return Value("date", "relative", HindiCalendar.relative_weekday(wd, when), f"{when}-{wd}", {"kind": chosen})
        if chosen == "weekday_of_week":
            wd = rng.randrange(7)
            when = rng.choice(["next", "this"])
            return Value("date", "relative", HindiCalendar.weekday_of_week(wd, when), f"{when}-week-{wd}", {"kind": chosen})
        if chosen == "day_of_month":
            day = rng.randrange(1, 29)
            when = rng.choice(["next", "this"])
            return Value("date", "relative", HindiCalendar.day_of_month(day, when), f"{when}-month-{day}", {"kind": chosen})
        raise ValueDrawError(f"unknown date kind {chosen!r}")

    def _clock(self, rng: random.Random) -> tuple[int, int]:
        hour = rng.choice(list(range(7, 22)))
        minute = rng.choice([0, 15, 30, 45]) if rng.random() < 0.7 else rng.choice([5, 10, 20, 25, 35, 40, 50, 55])
        return hour, minute

    def _time(self, rng: random.Random, subform: str) -> Value:
        if subform == "duration":
            unit, amounts = rng.choice(DURATION_UNITS)
            n = rng.choice(amounts)
            return Value("time", "duration", f"{HindiNumerals.words(n)} {unit}", f"{n} {unit}")
        hour, minute = self._clock(rng)
        if subform == "clock":
            phrase, style = HindiCalendar.clock(hour, minute, "clock")
            return Value("time", "clock", phrase, f"{hour:02d}:{minute:02d}", {"style": style})
        if subform == "relative":
            relation = rng.choice(list(HindiCalendar.TIME_SUFFIX))
            return Value("time", "relative", HindiCalendar.relative_time(hour, minute, relation), f"{relation} {hour:02d}:{minute:02d}")
        phrase, _ = HindiCalendar.clock(hour, minute, "clock")
        return Value("time", "deadline", f"{phrase} तक", f"until {hour:02d}:{minute:02d}")

    # ---- digit strings and ids ----------------------------------------------------------------------------------------------- #

    @staticmethod
    def _digits(rng: random.Random, n: int, first: str = "0123456789") -> str:
        return rng.choice(first) + "".join(rng.choice("0123456789") for _ in range(n - 1))

    def _clean_digits(self, rng: random.Random, n: int, first: str = "123456789") -> str:
        for _ in range(50):
            s = self._digits(rng, n, first)
            if not _patterned(s):
                return s
        return s

    def _phone(self, rng: random.Random, style: DigitStyle) -> Value:
        digits = self._clean_digits(rng, 10, "6789")
        return Value("phone", "mobile_10_digit", DigitReader.read(digits, style), digits, {"style": style.value})

    def _account(self, rng: random.Random, subform: str, style: DigitStyle) -> Value:
        if subform == "bank_account":
            text = self._clean_digits(rng, rng.choice([10, 11, 12]))
        elif subform == "reference":
            text = self._clean_digits(rng, rng.choice([10, 12]))
        elif subform == "ticket":
            text = self._clean_digits(rng, 8)
        elif subform == "pnr":
            text = self._clean_digits(rng, 10, "12345678")
        elif subform == "order":
            text = rng.choice(["OD", "OR", "ND", "PK"]) + self._clean_digits(rng, 8)
        elif subform == "policy":
            text = "".join(rng.choice(string.ascii_uppercase.replace("I", "").replace("O", "")) for _ in range(2)) + self._clean_digits(rng, 8)
        elif subform == "vehicle":
            text = f"{rng.choice(STATE_CODES)}{rng.randrange(1, 100):02d}{''.join(rng.choice(SERIES_LETTERS) for _ in range(rng.choice([1, 2])))}{rng.randrange(1000, 10000)}"
        elif subform == "aadhaar_like":
            text = self._failing_aadhaar(rng)
        elif subform == "pan_like":
            text = "".join(rng.choice(SERIES_LETTERS) for _ in range(3)) + rng.choice(PAN_FOURTH) + rng.choice(SERIES_LETTERS) + self._clean_digits(rng, 4) + rng.choice(SERIES_LETTERS)
        elif subform == "ifsc_like":
            code = rng.choice(INVENTED_BANK_CODES)
            if code in REAL_IFSC_PREFIXES:
                raise ValueDrawError("invented bank code equals a real IFSC prefix")
            text = f"{code}0{self._digits(rng, 6)}"
        elif subform in ("otp", "pin"):
            n = rng.choice([4, 6]) if subform == "otp" else 4
            text = self._safe_code(rng, n)
        else:
            raise ValueDrawError(f"unknown account subform {subform!r}")
        digit_count = sum(c.isdigit() for c in text)
        if digit_count > self._max_digits:
            raise ValueDrawError(f"{subform} value has {digit_count} digits, above the reader limit {self._max_digits}")
        return Value("account_id", subform, DigitReader.read(text, style), text, {"style": style.value, "digits": str(digit_count)})

    def _failing_aadhaar(self, rng: random.Random) -> str:
        for _ in range(100):
            s = self._clean_digits(rng, 12, "23456789")
            if not verhoeff_valid(s):
                return s
        body = self._clean_digits(rng, 11, "23456789")
        wrong = (int(verhoeff_check_digit(body)) + 1) % 10
        return body + str(wrong)

    def _safe_code(self, rng: random.Random, n: int) -> str:
        for _ in range(100):
            s = self._digits(rng, n)
            if s in HELPLINES or _patterned(s) or (n == 4 and 1900 <= int(s) <= 2099):
                continue
            return s
        raise ValueDrawError("could not draw a safe code")


__all__ = ["FIRST_NAME_USE_MAX", "HELPLINES", "SUBFORMS", "Value", "ValueDrawError", "ValueFactory", "ValueLedger"]


def approx_surface(value: Value) -> str | None:
    """The approximate spoken form of an amount or a whole-number count or quantity, or None when it has no natural one."""
    if value.cls == "amount":
        n = int(value.canonical)
        unit = "रुपये"
        if n < 10_000:
            for step in (1000, 100):
                if n % step == 0 and n // step < 10 and n + step <= 2 * n:
                    try:
                        return f"{approximate_range(n, n + step)} {unit}"
                    except SpellingError:
                        break  # no natural spoken range (for example 900 and 1000): say 'करीब ...' instead
        return f"{about(n)} {unit}"
    if value.cls == "number" and value.subform == "count":
        n = int(value.canonical)
        noun = value.surface.split(" ", 1)[1]
        return f"{about(n)} {noun}"
    if value.cls == "number" and value.subform == "quantity_unit" and "." not in value.canonical:
        n = int(value.canonical)
        return f"{about(n)} {value.attrs['unit']}"
    return None
