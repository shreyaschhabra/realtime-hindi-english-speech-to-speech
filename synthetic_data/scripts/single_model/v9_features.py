"""v9 runner features (3 Nov 2026 audit). Every feature is ON by default and is turned off by its own environment variable (value 0),
or all together with ``SDG_V9=0`` / ``bplus_run.py --v9-off``.

    SDG_PROSE_GENDER=0     listener (and speaker preference) gender of a neutral role is no longer read from the card's scenario prose
    SDG_LISTENER_UNSPECIFIED=0  a neutral listener with no gender in the card gets a random gender again (rng.choice) instead of "not fixed"
    SDG_NO_MENU=0          the sampled catalog menu is shown again (prompt v7 needs it; v8 renders it only through ${catalog_block})
    SDG_NO_PLACEHOLDER=0   approximate_relative on a card with no amount/time/date injects the three placeholder entities again (old path)
    SDG_CODE_VALUES=0      the model invents every value again (no code-chosen facts)
    SDG_COND_NO_CODE=0     a condition may again target an OTP or PIN
    SDG_AGE_NUMBER_LANG=0  speakers aged 51+ say values in English words again when the digit style is English
    SDG_GATE_PRONOUN_SPLIT=0, SDG_GATE_ADDRESS=0, SDG_GATE_LISTENER_GENDER=0   the three new rejecting gates (bplus_checks.py)

No network, no model. Used by bplus_run.py and bplus_checks.py; checked offline by v9_offline_checks.py.
"""
from __future__ import annotations

import os
import random
import re
from decimal import Decimal

from sdg.entities import APPROXIMATE_SLOT_TYPES, EntityRequestError, HindiNumerals
from sdg.models import (
    COMPARATORS_BY_TYPE, LIST_SLOT_TYPES, REPAIRABLE_SLOT_TYPES, AgeBand, BriefEntity, DigitStyle, EntityContext, HardCaseType, SlotType,
)

import v11_values as V  # noqa: E402  (v11 picker rules; same folder)

SWITCHES = (*V.SWITCHES, "UNIT_FROM_DESC", "VALUE_OPTIONS", "PROSE_GENDER", "LISTENER_UNSPECIFIED", "NO_MENU", "NO_PLACEHOLDER", "CODE_VALUES", "COND_NO_CODE", "AGE_NUMBER_LANG", "GATE_CASE_AGREEMENT", "GATE_SPEAKER_ROLE", "COND_ONLY_COMPARABLE", "GATE_POSSESSIVE", "COND_NO_DATETIME", "APPROX_NO_BARE_TAK", "GATE_QTY_UNIT",
            "GATE_PRONOUN_SPLIT", "GATE_ADDRESS", "GATE_LISTENER_GENDER")


# v11 UNIT_FROM_DESC: a unit the card description names ("weight in quintals", "a few kilowatts") is the unit of the value
EXPLICIT_UNITS = (
    (r"kilowatt|\bkw\b", "kw"), (r"\bkilograms?\b|\bkilos?\b|\bkgs?\b", "kg"), (r"\bquintals?\b", "quintal"),
    (r"\btonn(?:es?|age)\b|\btons?\b", "tonne"), (r"\blit(?:re|er)s?\b", "litre"), (r"\binch(?:es)?\b", "inch"), (r"\bacres?\b", "acre"),
    (r"\bhectares?\b", "hectare"), (r"\bkilomet(?:re|er)s?\b|\bkms?\b", "km"), (r"\bmet(?:re|er)s?\b", "metre"),
    (r"\bgb\b|gigabytes?", "gb"), (r"\bmbps\b", "mbps"), (r"\bwatts?\b", "watt"), (r"\bhorsepower\b|\bhp\b", "hp"),
    (r"\bsquare feet\b|\bsq ?ft\b", "sqft"), (r"\bbighas?\b", "bigha"), (r"\bgrams?\b", "gram"), (r"\bdozens?\b", "dozen"),
)


def explicit_unit(hint: str) -> str | None:
    """The one unit key a description names, or None when it names none or several different ones."""
    found = {key for pat, key in EXPLICIT_UNITS if re.search(pat, hint)}
    if "kg" in found and "gram" in found:
        found.discard("gram")  # 'kilogram' also contains 'gram'
    return next(iter(found)) if len(found) == 1 else None


def on(name: str) -> bool:
    """A v9 switch: default on; SDG_<NAME>=0 (or SDG_V9=0 for all) turns it off."""
    if os.environ.get("SDG_V9", "1").strip() == "0":
        return False
    return os.environ.get(f"SDG_{name}", "1").strip() not in ("0", "false", "off", "no")


def switch_state() -> dict[str, bool]:
    return {name: on(name) for name in SWITCHES}


# ============================================================================ 1. gender from the scenario prose
_SENT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z]+(?:'s)?")
SUBJECT_PRONOUNS = {"he": "male", "himself": "male", "she": "female", "herself": "female"}
# generic person nouns; the bank's own role heads are added at run time (person_vocabulary)
_PERSON_NOUNS = set("""man men woman women boy boys girl girls lady ladies gentleman person people persons customer customers family families
child children kid kids baby son sons daughter daughters wife husband mother father parent parents brother sister uncle aunt friend friends
neighbour neighbours neighbor neighbors someone somebody everyone everybody anyone nobody others they them we you i staff team crowd
owner agent officer clerk guard driver doctor nurse teacher student students patient patients worker workers farmer farmers buyer seller
vendor manager boss colleague caller passenger passengers tenant landlord landlady relative relatives couple who whom""".split())
_BLOCKERS = {"and", "or", "but", "while", "whereas", "who", "whom", "whose", "that", "which", "because", "so", "says", "say", "said",
             "tells", "told", "asks", "asked"}  # a clause boundary or a speech verb: a later pronoun may be someone else


def person_vocabulary(cards, tagger=None) -> frozenset[str]:
    """Person nouns: the generic list plus the last word of every role in the bank (agent, manager, conductor ...)."""
    out = set(_PERSON_NOUNS)
    for card in cards:
        for p in card.people:
            words = p.role.lower().split("_")
            if words:
                out.add(words[-1])
                out.add(words[-1] + "s")
    if tagger is not None:
        w = tagger._words  # noqa: SLF001 - read-only use of the word lists
        out |= set(w.head_words.female) | set(w.head_words.male) | set(w.modifiers.female) | set(w.modifiers.male)
    return frozenset(out)


def _phrase(role: str) -> list[str]:
    return [w for w in role.lower().replace("-", "_").split("_") if w]


def _find(tokens: list[str], phrase: list[str]) -> list[int]:
    """Start indexes where `phrase` occurs in `tokens` (no possessive: "the vendor's" is not the vendor as a subject)."""
    n = len(phrase)
    return [i for i in range(len(tokens) - n + 1) if tokens[i:i + n] == phrase]


_CLAUSE = {"and", "but", "while", "whereas"}
_STOP = _BLOCKERS | {"if", "when", "unless", "until", "after", "before", "explains", "offers", "suggests", "notices", "claims", "insists",
                     "warns", "replies", "agrees", "refuses", "than", "his", "her", "him", "them", "they", "their"}
_CALL_VERBS = {"calls", "phones", "rings", "messages", "writes", "texts", "comes", "returns"}


def prose_gender(card, role: str, vocab: frozenset[str], max_gap: int = 8):
    """The gender the scenario prose gives a neutral role, or None. Deliberately narrow (3 Nov 2026 audit): in this bank a he / she after a
    role usually means the unnamed protagonist ("the librarian says she must pay the fine" - she is the student), so "role ... he/she" is NOT
    used. Measured on the bank's gendered roles, the 'next sentence starts with He/She' rule was wrong 2 times in 5 and was dropped.
    Kept rules, each requiring the role (full phrase, or its last word when that word is unique among the card's roles) to be the subject
    of its clause (nothing but determiners and adjectives before it since the clause start; a possessive right before is allowed) and no
    other person noun, clause word or speech verb between it and the pronoun:
      - a reflexive: "the clerk ... himself";
      - a call to say: "the delivery person calls to say he will wait".
    All hits must agree. Returns (gender, evidence sentence, rule) or None."""
    phrase = _phrase(role)
    if not phrase:
        return None
    heads = [_phrase(p.role)[-1] for p in card.people if _phrase(p.role)]
    forms = [phrase] + ([[phrase[-1]]] if len(phrase) > 1 and heads.count(phrase[-1]) == 1 else [])
    own = set(phrase)

    def person(w: str) -> bool:
        base = w[:-2] if w.endswith("'s") else w
        return (base in vocab and base not in own) or w in ("he", "she", "they", "i", "we")

    found: list[tuple[str, str, str]] = []
    for sent in _SENT.split(card.scenario or ""):
        t = _WORD.findall(sent.lower())
        for form in forms:
            for a in _find(t, form):
                b = a + len(form)
                pre = t[:a]
                cut = max([k + 1 for k, w in enumerate(pre) if w in _CLAUSE] + [0])
                pre = pre[cut:]
                if any(person(w) and not (w.endswith("'s") and k + cut == a - 1) for k, w in enumerate(pre)) or any(w in _STOP for w in pre):
                    continue
                for j in range(b, min(len(t), b + max_gap)):
                    w = t[j]
                    if w in ("himself", "herself"):
                        found.append((SUBJECT_PRONOUNS[w], sent.strip(), "reflexive"))
                        break
                    if (w == "to" and j > b and t[j - 1] in _CALL_VERBS and j + 2 < len(t) and t[j + 1] in ("say", "tell")
                            and t[j + 2] in ("he", "she")):
                        found.append((SUBJECT_PRONOUNS[t[j + 2]], sent.strip(), "calls to say"))
                        break
                    if w in _STOP or person(w):
                        break
    genders = {g for g, _, _ in found}
    if len(genders) != 1:
        return None
    return found[0]


# ============================================================================ 3 + 5d. hard case fit
CODE_TARGETS = frozenset({SlotType.OTP_CODE, SlotType.PIN_CODE})
# v12 COND_ONLY_COMPARABLE: an "if" about a phone number or reference id ("अगर ऑर्डर नंबर ... हो तो ...") has no meaning; of 582 condition clips
# in the 31 h run 230 were bad, and 99 of the 131 whose if-part named a number or code were bad. Only amounts, dates, times, counts,
# percentages and quantities can be compared.
ID_TARGETS = CODE_TARGETS | frozenset({SlotType.PHONE_NUMBER, SlotType.REFERENCE_ID})
# v12b COND_NO_DATETIME: in the 1,352 new clips (strict read, 8 Nov) 96 of 200 condition clips were bad and most of them were an "if" about a fixed
# date or clock time ("अगर बाईस तारीख तक नाम समान हो तो", "अगर परसों परीक्षा हो तो"): a date or time is not met, it just comes.
DATETIME_TARGETS = frozenset({SlotType.DATE, SlotType.TIME})
APPROX_WIDE = APPROXIMATE_SLOT_TYPES | {SlotType.COUNT_OR_ORDINAL, SlotType.QUANTITY_UNIT}  # the gate already accepts these two


def condition_targets() -> frozenset:
    allowed = frozenset(COMPARATORS_BY_TYPE)
    if on("COND_ONLY_COMPARABLE"):
        allowed = allowed - ID_TARGETS
        return allowed - DATETIME_TARGETS if on("COND_NO_DATETIME") else allowed
    return allowed - CODE_TARGETS if on("COND_NO_CODE") else allowed


def approx_targets(card_types: set) -> frozenset:
    """amount, time or date; when the card has none of them, a count or quantity (the hard_case gate accepts both)."""
    if card_types & APPROXIMATE_SLOT_TYPES:
        return APPROXIMATE_SLOT_TYPES
    return APPROX_WIDE


def target_types(kind: str, card_types: set) -> frozenset | None:
    if kind == "self_correction_entity":
        return REPAIRABLE_SLOT_TYPES
    if kind == "condition":
        return condition_targets()
    if kind == "approximate_relative":
        return approx_targets(card_types)
    return None


def fit_hard_case(card, plan, supported_types: set):
    """(plan, note). A single slot whose hard case has no fitting entity on the card is moved to another hard case that needs none, so no
    placeholder entity is invented: approximate_relative -> refusal_confirmation, condition / self_correction -> negation.
    A minimal-pair half keeps its type (the pair is fixed by the planner); the note says so."""
    kind = plan.hard_case_type.value
    need = target_types(kind, supported_types)
    if need is None or supported_types & need:
        note = None
        if kind == "approximate_relative" and not supported_types & APPROXIMATE_SLOT_TYPES:
            note = "approximate_relative: card has no amount/time/date; target widened to count/quantity"
        return plan, note
    if plan.pair_half is not None:
        return plan, f"{kind}: no fitting entity on the card, but a minimal-pair half cannot change type (kept)"
    new = {"approximate_relative": HardCaseType.REFUSAL_CONFIRMATION}.get(kind, HardCaseType.NEGATION)
    return plan.model_copy(update={"hard_case_type": new}), f"{kind} -> {new.value}: no entity of type {sorted(t.value for t in need)} on the card"


# ============================================================================ 4. values chosen by code
EN1 = "ज़ीरो वन टू थ्री फोर फाइव सिक्स सेवन एट नाइन टेन इलेवन ट्वेल्व थर्टीन फोर्टीन फिफ्टीन सिक्सटीन सेवनटीन एटीन नाइनटीन".split()
EN10 = {2: "ट्वेंटी", 3: "थर्टी", 4: "फोर्टी", 5: "फिफ्टी", 6: "सिक्सटी", 7: "सेवेंटी", 8: "एटी", 9: "नाइंटी"}
GL1 = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
GL10 = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}


def _words(n: int, ones, tens, scales) -> str:
    if n < 20:
        return ones[n]
    if n < 100:
        return tens[n // 10] + ("" if n % 10 == 0 else " " + ones[n % 10])
    for size, word in scales:
        if n >= size:
            head, rest = divmod(n, size)
            return f"{_words(head, ones, tens, scales)} {word}" + ("" if rest == 0 else " " + _words(rest, ones, tens, scales))
    return str(n)


def en_dev(n: int) -> str:
    """English number words in Devanagari, Indian scale; लाख and करोड़ stay Hindi (as the prompt asks)."""
    return _words(n, EN1, EN10, ((10**7, "करोड़"), (10**5, "लाख"), (1000, "थाउज़ेंड"), (100, "हंड्रेड")))


def en_gloss(n: int) -> str:
    return _words(n, GL1, GL10, ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand"), (100, "hundred")))


_SCALE_WORDS = (("crore", 10**7), ("lakh", 10**5), ("thousand", 1000), ("hundred", 100))
_REL = (  # (pattern, low factor, high factor): relative to the previous value of the same kind on the card
    (r"\b(?:double|twice)\b", 1.9, 2.1),
    (r"\babout half|\bhalf (?:of|the)|\bhalf\b", 0.45, 0.55),
    (r"\ba (?:little|bit|touch|shade) (?:above|more|higher|over)|\bslightly (?:above|more|higher)|\bjust (?:above|over)", 1.04, 1.2),
    (r"\ba (?:little|bit|touch|shade) (?:below|less|lower|short|under)|\bslightly (?:below|less|lower)|\bjust (?:below|under|short)|\ba little short", 0.8, 0.96),
    (r"\b(?:a small share|a fraction|a small part|a small portion|a small cut)\b", 0.05, 0.2),
    (r"\b(?:most of)\b", 0.7, 0.9),
    (r"\b(?:higher|more than|above|over the|bigger|larger|extra)\b", 1.2, 1.7),
    (r"\b(?:lower|less than|below|smaller|short of|fewer)\b", 0.6, 0.85),
)


def magnitude_range(desc: str) -> tuple[int, int] | None:
    """A rupee (or plain number) range the description's own words give, or None.
    'a few tens of rupees' -> 20..90; 'in the hundreds' -> 100..990; 'a few thousands' -> 2000..5000; 'tens of thousands' -> 10k..99k;
    'lakhs' -> 1 lakh..9.9 lakh; 'tens of lakhs' -> 10 lakh..99 lakh; 'crores' -> 1..9.9 crore."""
    d = desc.lower()
    m = re.search(r"\btens of (crore|lakh|thousand)s?\b", d)
    if m:
        base = dict(_SCALE_WORDS)[m.group(1)] * 10
        lo, hi = base, base * 10 - 1
    else:
        m = re.search(r"\b(crore|lakh|thousand|hundred)s?\b", d)
        if m:
            base = dict(_SCALE_WORDS)[m.group(1)]
            lo, hi = base, base * 10 - 1
        elif re.search(r"\b(?:a few |several |some )?tens\b", d):
            base, lo, hi = 10, 20, 90
        else:
            return None
    head = d[: m.start()] if m else d
    if re.search(r"\ba (?:few|couple of)\s*$|\bfew\s*$", head):
        lo, hi = 2 * base if base >= 10 else lo, 5 * base
    elif re.search(r"\b(?:low|lower)\s*(?:the\s*)?$|\bthe low\s*$", head):
        lo, hi = base, 3 * base
    elif re.search(r"\b(?:several|many)\s*$", head):
        lo, hi = 3 * base, 9 * base
    elif re.search(r"\b(?:high|upper)\s*(?:the\s*)?$", head):
        lo, hi = 6 * base, 10 * base - 1
    if re.search(r"\b(?:under|below|less than) a (hundred|thousand|lakh|crore)\b", d):
        top = dict(_SCALE_WORDS)[re.search(r"\b(?:under|below|less than) a (hundred|thousand|lakh|crore)\b", d).group(1)]
        lo, hi = max(1, top // 10), top - 1
    return lo, hi


def small_count_range(desc: str) -> tuple[int, int] | None:
    d = desc.lower()
    m = re.search(r"\bin (?:his|her|their) (twenties|thirties|forties|fifties|sixties|seventies|eighties|nineties)\b", d)
    if m:
        dec = {"twenties": 20, "thirties": 30, "forties": 40, "fifties": 50, "sixties": 60, "seventies": 70, "eighties": 80, "nineties": 90}[m.group(1)]
        return dec, dec + 9
    for pat, rng in ((r"\ba couple\b", (2, 3)), (r"\bsingle[- ]digit\b", (1, 9)), (r"\bdouble[- ]digit\b", (10, 99)),
                     (r"\bdozens\b", (24, 90)), (r"\ba few\b", (2, 5)), (r"\bseveral\b", (3, 9)), (r"\ba small number\b|\bsmall\b", (1, 9)),
                     (r"\bmany\b|\blarge number\b", (10, 60))):
        if re.search(pat, d):
            return rng
    return None


def percent_range(desc: str) -> tuple[float, float] | None:
    d = desc.lower()
    for pat, rng in ((r"\bsmall single[- ]digit\b", (1, 4)), (r"\bsingle[- ]digit\b", (1, 9)), (r"\bsmall double[- ]digit\b", (10, 25)),
                     (r"\blarge double[- ]digit\b|\bhigh double[- ]digit\b", (40, 90)), (r"\bdouble[- ]digit\b", (10, 60)),
                     (r"\babout half\b|\bhalf\b", (45, 55)), (r"\bmost\b|\bmajority\b", (60, 90)),
                     (r"\bsmall\b|\bmodest\b|\bfew\b|\blow\b", (2, 15))):
        if re.search(pat, d):
            return rng
    return None


def relation(desc: str) -> tuple[float, float] | None:
    d = desc.lower()
    for pat, lo, hi in _REL:
        if re.search(pat, d):
            return lo, hi
    return None


def nice_round(rng: random.Random, v: float, lo: int, hi: int) -> int:
    """Round to a step a person would say, varied, and keep inside [lo, hi]."""
    v = max(lo, min(hi, v))
    if v < 100:
        steps = (5, 10, 1)
    elif v < 1000:
        steps = (10, 50, 100, 20)
    elif v < 10_000:
        steps = (100, 500, 50, 250)
    elif v < 100_000:
        steps = (500, 1000, 5000, 100)
    elif v < 10**7:
        steps = (5000, 10_000, 25_000, 50_000, 100_000, 1000)
    else:
        steps = (100_000, 500_000, 1_000_000)
    for step in sorted(steps, key=lambda s: rng.random()):
        r = int(round(v / step) * step)
        if lo <= r <= hi and r > 0:
            return r
    return int(round(v))


class ValuePicker:
    """Chooses, in code and seeded by the slot, which value entities a clip carries and their spoken values.

    For every value-type entity of the card (amount, percentage, count, quantity, date, time, phone, OTP, PIN, reference) a value is drawn in
    card order, so a relation ('a little above the day price') reads the earlier value of the same kind. Magnitude words in the description
    bound the draw ('a few hundreds of rupees' -> 200..500). Each surface is checked with the catalog's own reader (value_from_brief on a
    created entity), the same reader the plan check and the gates use, so a fact always passes them."""

    VALUE_TYPES = frozenset(SlotType) - LIST_SLOT_TYPES
    CODE_TYPES = frozenset({SlotType.PHONE_NUMBER, SlotType.OTP_CODE, SlotType.PIN_CODE, SlotType.REFERENCE_ID})

    def __init__(self, catalog) -> None:
        self.catalog = catalog

    # -- language: English number words only for an English digit style and a speaker under 51 (switch AGE_NUMBER_LANG)
    @staticmethod
    def english(plan) -> bool:
        if plan.digit_style.value not in ("english_names", "english_grouped"):
            return False
        return not (on("AGE_NUMBER_LANG") and plan.profile.age_band is AgeBand.SENIOR)

    def _check(self, etype, desc, surface, gloss, style) -> BriefEntity | None:
        ent = BriefEntity(type=etype, source=desc, created_surface=surface, created_value=gloss)
        try:
            self.catalog.value_from_brief(ent, style)
        except (EntityRequestError, ValueError):
            return None
        return ent

    def draw(self, e, rng: random.Random, plan, earlier: dict) -> tuple[str, str, str, float | None] | None:
        """(surface, gloss, meaning, numeric value or None) for one card entity."""
        t, desc, cat = e.type, e.description, self.catalog
        hint, eng = desc.lower(), self.english(plan)
        ctx = EntityContext(domain=plan.domain)
        if t is SlotType.AMOUNT_INR:
            rel, mag, prev = relation(desc), magnitude_range(desc), earlier.get(t)
            drawn = earlier.get("_amounts", [])
            if rel is not None and drawn and on("AMOUNT_RELATIONS"):  # v11: relative to the amount it names, not just the latest one
                ref = V.reference(desc, drawn, ("base", "ceiling", "part"))
                prev = ref[1] if ref else prev
            if mag is None and rel is not None and prev:
                lo, hi = max(10, int(prev * rel[0])), max(11, int(prev * rel[1]))
            elif mag is not None:
                lo, hi = mag
            else:  # no magnitude words: the catalog's own profile for this hint / domain (numerics.yaml amount_profiles), weighted
                prof, _ = cat._amount_profile(hint, plan.domain)  # noqa: SLF001
                lo, hi, _ = rng.choices(prof.ranges, [r[2] for r in prof.ranges])[0]
            if on("AMOUNT_RELATIONS") and not (mag is None and rel is not None and prev):
                lo, hi, _note = V.amount_bounds(desc, int(lo), int(hi), drawn)  # v11: a fee below its base, a cover above the purchases
            v = rng.uniform(lo, hi) if hi - lo > 50 else rng.randint(lo, hi)
            n = nice_round(rng, v, lo, hi)
            if eng:
                surface = f"{en_dev(n)} रुपीज़"
            else:
                style = "colloquial" if rng.random() < 0.25 else "standard"
                surface = cat._render(t, str(n), {"style": style}).surface  # noqa: SLF001
            return surface, f"{en_gloss(n)} rupees", f"{n} rupees", float(n)
        if t is SlotType.PERCENTAGE:
            rel, rngp, prev = relation(desc), percent_range(desc), earlier.get(t)
            if rngp is None and rel is not None and prev:
                lo, hi = max(0.5, prev * rel[0]), min(100.0, prev * rel[1])
            elif rngp is not None:
                lo, hi = rngp
            else:
                lo, hi = 2, 30
            step = Decimal("0.5") if hi <= 12 and rng.random() < 0.3 else Decimal(1)
            p = Decimal(str(round(rng.uniform(lo, hi) / float(step)) * float(step))).quantize(step)
            p = max(step, min(Decimal(100), p))
            if on("PCT_BY_KIND"):  # v11: GST 5/12/18/28, monthly interest 1-4, annual 6-24, discount in steps of 5 ...
                kp = V.percent_draw(hint, rng, rngp, (lo, hi) if (rngp is None and rel is not None and prev) else None)
                if kp is not None:
                    p = Decimal(str(kp)).quantize(Decimal("0.5"))
            if eng:
                whole, frac = int(p), (p - int(p))
                surface = (en_dev(whole) if whole else "ज़ीरो") + (" पॉइंट फाइव" if frac else "") + " परसेंट"
                gloss = (en_gloss(whole) if whole else "zero") + (" point five" if frac else "") + " percent"
            else:
                surface = cat._render(t, format(p.normalize(), "f"), {"style": "colloquial" if rng.random() < 0.6 else "decimal"}).surface  # noqa: SLF001
                gloss = (en_gloss(int(p)) if int(p) else "zero") + (" point five" if p % 1 else "") + " percent"
            return surface, gloss, f"{format(p.normalize(), 'f')} percent", float(p)
        if t is SlotType.COUNT_OR_ORDINAL:
            rel, rngc, prev = relation(desc), small_count_range(desc), earlier.get(t)
            mag = magnitude_range(desc)
            sampled = cat.sample(t, desc, plan.digit_style, f"{plan.seed}|v9|{rng.random()}", ctx)
            ckind = V.count_kind(hint) if on("COUNT_KIND") else None  # v11: a count of years is a number of years, not a calendar year
            if sampled.attributes.get("form") == "ordinal" and (rngc or mag or ckind or re.search(r"\b(?:points|number of|how many|minutes|days|people)\b", hint)):
                sampled = sampled.model_copy(update={"attributes": {**sampled.attributes, "form": "cardinal"}})  # 'the last round' is not a rank
            if ckind and sampled.attributes.get("form") == "year":
                sampled = sampled.model_copy(update={"value": str(rng.randint(*V.COUNT_DEFAULT.get(ckind, (1, 10)))),
                                                     "attributes": {**sampled.attributes, "form": "cardinal"}})
            if sampled.attributes.get("form") in ("ordinal", "year"):
                return sampled.surface, "the " + ("ordinal " if sampled.attributes.get("form") == "ordinal" else "year ") + en_gloss(int(sampled.value)), sampled.value, None
            if rngc is None and rel is not None and prev:
                lo, hi = max(1, int(prev * rel[0])), max(1, int(round(prev * rel[1])))
                if rel[1] < 1:
                    hi = min(hi, int(prev) - 1)
                elif rel[0] > 1:
                    lo = max(lo, int(prev) + 1)
                if lo > hi:
                    return None
            elif rngc is not None:
                lo, hi = rngc
            elif mag is not None:
                lo, hi = mag
            else:
                lo = hi = int(sampled.value)
            n = rng.randint(lo, hi)
            if n >= 100:
                n = nice_round(rng, n, lo, hi)
            surface = en_dev(n) if eng else HindiNumerals.words(n)
            meaning = f"{n} ({ckind}s, a count)" if ckind and ckind not in ("people", "point") else str(n)
            return surface, en_gloss(n), meaning, float(n)
        if t is SlotType.QUANTITY_UNIT:
            sampled = cat.sample(t, desc, plan.digit_style, f"{plan.seed}|v9|{rng.random()}", ctx)
            q, unit = sampled.value.split()
            forced = False
            want = explicit_unit(hint) if on("UNIT_FROM_DESC") else None
            if want and want != unit:
                try:
                    cat._unit(want)  # noqa: SLF001
                    unit, forced = want, True
                except Exception:  # noqa: BLE001 - not a catalog unit: keep the sampled one
                    pass
            u = cat._unit(unit)  # noqa: SLF001
            cands = [float(c) for c in u.candidates()]
            rel, prev = relation(desc), earlier.get((t, unit))
            rngq = small_count_range(desc) if re.search(r"\b(?:a few|several|a couple|small)\b", hint) else None
            mag = magnitude_range(desc)
            if rel is not None and prev:
                lo, hi = prev * rel[0], prev * rel[1]
                if rel[1] < 1:
                    hi = min(hi, prev * 0.97)
            elif mag is not None:
                lo, hi = mag
            elif rngq is not None:
                lo, hi = rngq
            else:
                lo, hi = None, None
            pool = [c for c in cands if lo is None or lo <= c <= hi]
            if not pool:
                return None
            val = rng.choice(pool) if (lo is not None or forced) else float(q)
            style = "colloquial" if rng.random() < 0.5 else "standard"
            cv = cat._render(t, f"{_fmt(val)} {unit}", {"style": style})  # noqa: SLF001
            gloss = f"{_fmt(val).replace('.', ' point ')} {unit}"
            gloss = re.sub(r"\d+", lambda m: en_gloss(int(m.group(0))), gloss)
            return cv.surface, gloss, f"{_fmt(val)} {unit}", val
        if t is SlotType.DATE:
            win = V.date_window(hint, rng) if on("DATE_WINDOWS") else None  # v11: 'a few days ahead' -> परसों / इस शनिवार, never a far date
            if win is not None:
                value, kind, override = win
                label = V.date_class(hint).replace("_", " ")
                if kind == "relative_period":
                    return override, "a date", value.replace(":", " ") + f" ({label})", None
                cv = cat._render(t, value, {"kind": kind})  # noqa: SLF001
                return override or cv.surface, "a date", _date_meaning(value, kind) + f" ({label})", None
            value, kind = self._date(rng, hint)
            if kind == "relative_period":  # अगले / पिछले हफ़्ते: read by the catalog, not rendered by it
                return {"next:week": "अगले हफ़्ते", "last:week": "पिछले हफ़्ते"}[value], "a date", value.replace(":", " ").replace("last", "last (past tense)"), None
            cv = cat._render(t, value, {"kind": kind})  # noqa: SLF001
            return cv.surface, "a date", _date_meaning(value, kind), None
        if t is SlotType.TIME:
            if re.search(r"\bhow long\b|\blasted\b|\bduration\b|\bminutes\b|\bfor how\b", hint):
                if "hour" in hint:
                    n = rng.randint(1, 6)
                    return f"{HindiNumerals.words(n)} घंटे", f"{en_gloss(n)} hours", f"{n} hours (a duration)", None
                n = rng.choice((2, 3, 5, 10) if re.search(r"\b(?:a few|short|couple|only)\b", hint) else (5, 10, 15, 20, 25, 30, 40, 45, 50))
                return f"{HindiNumerals.words(n)} मिनट", f"{en_gloss(n)} minutes", f"{n} minutes (a duration)", None
            sampled = cat.sample(t, desc, plan.digit_style, f"{plan.seed}|v9|{rng.random()}", ctx)
            hh, mm = sampled.value.split(":")
            h, m = int(hh), int(mm)
            style = sampled.attributes.get("style", "clock")
            if on("NICE_TIMES"):  # v11: :00/:15/:30/:45 (बजे, सवा, साढ़े, पौने) and the description's part of day
                h, m, style = V.nice_time(hint, h, m, rng)
            else:
                h = _hour_for(hint, h, rng)
            cv = cat._render(t, f"{h:02d}:{m:02d}", {"style": style})  # noqa: SLF001  (no relation word: the model adds के बाद etc. outside)
            return cv.surface, "a clock time", f"{h:02d}:{m:02d} (24-hour clock)", None
        if t in self.CODE_TYPES:
            sampled = cat.sample(t, desc, plan.digit_style, f"{plan.seed}|v9|{rng.random()}", ctx)
            return sampled.surface, "a code", "a " + t.value.replace("_", " "), None
        return None

    @staticmethod
    def _date(rng: random.Random, hint: str) -> tuple[str, str]:
        past = re.search(r"\b(?:ago|back|last|earlier|previous|yesterday|was|were|already|before|since|old|missed|lapsed|purchase|bought|paid)\b", hint)
        future = re.search(r"\b(?:next|coming|due|deadline|away|upcoming|tomorrow|will|expiry|expires|later|scheduled|planned|by)\b", hint)
        if re.search(r"\btoday\b|\btonight\b|\bthis morning\b|\bthis evening\b", hint):
            return "0d", "relative"
        if re.search(r"\btomorrow\b", hint):
            return "+1d", "relative"
        if re.search(r"\byesterday\b|\bthe night before\b", hint):
            return "-1d", "relative"
        if re.search(r"\byears? (?:ago|back)\b|\blast year\b|\bbirth\b|\bborn\b", hint):
            year = rng.randint(2015, 2025)
            month = rng.randint(1, 12)
            return f"{year}-{month:02d}-{rng.randint(1, 28):02d}", "full_date"
        if re.search(r"\bnext month\b|\bthis month\b|\blast month\b", hint):
            when = "next" if "next month" in hint else ("last" if "last month" in hint else "this")
            return f"{when}:{rng.randint(1, 28)}", "dom_month"
        if re.search(r"\bnext week\b|\bcoming week\b", hint):
            return "next:week", "relative_period"
        if re.search(r"\blast week\b|\bprevious week\b", hint):
            return "last:week", "relative_period"
        if re.search(r"\bweekend\b|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", hint):
            day = re.search(r"\b(mon|tue|wed|thu|fri|sat|sun)", hint)
            code = day.group(1) if day else ("sat", "sun")[rng.randrange(2)] if "weekend" in hint else rng.choice(("mon", "tue", "wed", "thu", "fri", "sat", "sun"))
            return f"{rng.choice(('on', 'next')) if not past or future else 'on'}:{code}", "weekday"
        kind = rng.choices(("day_month", "dom", "dom_month", "weekday", "relative", "full_date"), (0.42, 0.14, 0.12, 0.10, 0.08, 0.14))[0]
        if kind == "relative":
            opts = (["-1d", "-2d", "last:week"] if past and not future else
                    (["+1d", "+2d", "next:week"] if future and not past else ["0d", "-1d", "+1d", "+2d", "-2d", "next:week", "last:week"]))
            v = rng.choice(opts)
            return v, ("relative_period" if "week" in v else "relative")
        if kind == "dom":
            return str(rng.randint(1, 30)), "dom"
        if kind == "dom_month":
            return f"{'last' if past and not future else rng.choice(('this', 'next'))}:{rng.randint(1, 28)}", "dom_month"
        if kind == "weekday":
            return f"{rng.choice(('on', 'next'))}:{rng.choice(('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'))}", "weekday"
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        if kind == "full_date":
            return f"{rng.choice((2025, 2026, 2027) if not past else (2023, 2024, 2025))}-{month:02d}-{day:02d}", "full_date"
        return f"--{month:02d}-{day:02d}", "day_month"

    def world(self, card, plan, eligible: frozenset[int] | None = None) -> dict[int, tuple]:
        """Values for every value-type card entity (index -> (surface, gloss, meaning)), seeded by the slot; unusable ones are left out."""
        rng = random.Random(f"{plan.seed}|v9-values")
        earlier: dict = {}
        out: dict[int, tuple] = {}
        used_surfaces: set = set()
        order = [i for i in range(len(card.entities)) if eligible is None or i in eligible]
        if on("AMOUNT_RELATIONS"):  # v11: bases first, then covers, then fees / cuts, so a relation reads the amount it is about
            order = V.amount_order(card, order)
        for i in order:
            e = card.entities[i]
            if e.type not in self.VALUE_TYPES or not getattr(self.catalog.supports(e.type, e.description), "supported", True):
                continue
            for _ in range(8):
                got = self.draw(e, rng, plan, earlier)
                if got is None:
                    continue
                surface, gloss, meaning, num = got
                if surface in used_surfaces:
                    continue
                ent = self._check(e.type, e.description, surface, gloss, plan.digit_style)
                if ent is None:
                    continue
                out[i] = (ent, meaning)
                used_surfaces.add(surface)
                if num is not None:  # a relation reads the most recent earlier value of the same kind (same unit for a quantity)
                    earlier[e.type if e.type is not SlotType.QUANTITY_UNIT else (e.type, meaning.split()[-1])] = num
                    if e.type is SlotType.AMOUNT_INR:
                        earlier.setdefault("_amounts", []).append((e.description, num, V.amount_role(e.description)))
                break
        return dict(sorted(out.items()))

    def pick(self, card, plan, prefer: dict | None = None, word_target: int | None = None,
             eligible: frozenset[int] | None = None) -> dict:
        """The facts for one clip: {"entities": [BriefEntity ...], "rows": [prompt rows], "list_range": (lo, hi), "target": type or None}.
        v10: `prefer` (entity index -> overlap with the clip's focus) puts related values first; None keeps the v9 order exactly.
        v11 FACT_BUDGET: with a word_target, at most V.fact_budget(word_target) facts (1 under 25 words, 2 under 45, 3 under 80)."""
        rng = random.Random(f"{plan.seed}|v9-pick")
        world = self.world(card, plan, eligible)
        lo, hi = plan.entity_count_range
        n_list = sum(1 for e in card.entities if e.type in LIST_SLOT_TYPES)
        idx = list(world)
        if eligible is None:
            total = rng.randint(lo, hi)
            share = len(idx) / max(1, len(idx) + n_list)
            k = max(1 if idx else 0, round(total * share), lo - n_list)
        else:
            k = len(idx)  # Reviewed facts compete only with the existing clip and word caps.
        k = min(k, len(idx), hi)
        if word_target is not None and on("FACT_BUDGET"):
            k = min(k, V.fact_budget(word_target))
        need =target_types(plan.hard_case_type.value, {card.entities[i].type for i in idx})
        chosen: list[int] = []
        if need:
            fit = [i for i in idx if card.entities[i].type in need]
            plain = [i for i in fit if card.entities[i].type not in self.CODE_TYPES]
            fit = plain or fit  # a condition / correction on an amount, date, time or count reads better than on a dictated code
            if fit and prefer:  # v10: the hard part sits on a value that belongs to the clip's point, when one does
                best = max(prefer.get(i, 0) for i in fit)
                if best > 0:
                    fit = [i for i in fit if prefer.get(i, 0) == best]
            if fit:
                chosen.append(rng.choice(fit))
        rest = [i for i in idx if i not in chosen]
        rng.shuffle(rest)
        if prefer:  # v10: stable sort, so ties keep the seeded shuffle
            rest.sort(key=lambda i: -prefer.get(i, 0))
        codes = sum(card.entities[i].type in self.CODE_TYPES for i in chosen)
        for i in rest:
            if len(chosen) >= k:
                break
            if card.entities[i].type in self.CODE_TYPES:
                if codes >= 1:
                    continue  # at most one dictated code per clip: real speakers rarely read out two
                codes += 1
            chosen.append(i)
        required = chosen[0] if need and chosen else None
        chosen.sort()
        counters: dict = {}
        rows, ents = [], []
        target = target_sid = None
        for i in chosen:
            ent, meaning = world[i]
            counters[ent.type] = counters.get(ent.type, 0) + 1
            sid = f"{ent.type.value}_{counters[ent.type]}"
            rows.append({"slot_id": sid, "ref": f"E{i + 1}", "what": card.entities[i].description, "say": ent.created_surface, "means": meaning})
            ents.append(ent)
            if i == required:
                target, target_sid = ent.type, sid
        list_lo, list_hi = max(0, lo - len(ents)), max(0, hi - len(ents))
        if n_list == 0:
            list_lo = list_hi = 0
        return {"entities": ents, "rows": rows, "list_range": (min(list_lo, n_list), min(list_hi, n_list)), "target": target,
                "target_sid": target_sid}


def _fmt(v: float) -> str:
    d = Decimal(str(v)).normalize()
    return format(d, "f")


def _hour_for(hint: str, h: int, rng: random.Random) -> int:
    """Keep the sampled hour unless the description names a part of the day the catalog does not read."""
    windows = ((r"\bearly (?:in the )?morning\b|\bdawn\b", (5, 7)), (r"\blate (?:at )?night\b|\bafter midnight\b", (22, 23)),
               (r"\bmidnight\b", (23, 23)), (r"\bnoon\b|\bmidday\b|\blunch\b", (12, 13)), (r"\bmorning\b", (7, 11)),
               (r"\bafternoon\b", (13, 16)), (r"\bevening\b", (17, 20)), (r"\bnight\b|\btonight\b", (20, 23)))
    for pat, (a, b) in windows:
        if re.search(pat, hint):
            return h if a <= h <= b else rng.randint(a, b)
    return h


def _date_meaning(value: str, kind: str) -> str:
    if kind == "relative":
        return {"0d": "today", "-1d": "yesterday (past tense)", "+1d": "tomorrow (future tense)", "-2d": "the day before yesterday (past tense)",
                "+2d": "the day after tomorrow (future tense)"}.get(value, value)
    if kind == "weekday":
        mode, day = value.split(":")
        return ("next " if mode == "next" else "this ") + day
    if kind == "dom_month":
        when, day = value.split(":")
        return f"day {day} of {when} month"
    if kind == "dom":
        return f"day {value} of the month"
    return value.lstrip("-")


# ============================================================================ 5. gate helpers (used by bplus_checks.run_checks)
_DEV_TOKEN = re.compile(r"[ऀ-ॣ०-ॿ‌‍]+")
POSTPOSITIONS_AFTER_MAIN = frozenset({"ने", "को", "से", "का", "की", "के", "में", "पर"})


def pronoun_split_issues(text: str) -> list[str]:
    """'मैं ने', 'मैं को', 'मैं से', 'मैं का' ...: मैं followed by a postposition is never written or said that way (मैंने, मुझको, मुझसे, मेरा);
    it is how a repetition 'मैं मैं' breaks the word मैंने. Precise by construction: the pair is ungrammatical in every context."""
    toks = _DEV_TOKEN.findall(text)
    for a, b in zip(toks, toks[1:]):
        if a == "मैं" and b in POSTPOSITIONS_AFTER_MAIN:
            return [f"'{a} {b}' splits a word (मैंने, मुझको, मुझसे, मेरा ...); a repetition repeats a whole word: 'मैंने मैंने' or 'मैं, मैंने'"]
    return []


TUM_IMPERATIVES = ("रहो|करो|जाओ|बोलो|देखो|आओ|सुनो|कहो|बताओ|भेजो|रखो|चलो|सोचो|समझो|लगाओ|मिलो|पढ़ो|लिखो|दिखाओ|लौटाओ|पहुँचो|उठाओ|खाओ|"
                   "पियो|बैठो|रुको|छोड़ो|निकालो|डालो|भरो|सुनाओ|मानो|माँगो|पूछो")
_ADDR = re.compile(r"(?:^|(?<=[\s,\"'—]))आप(?=[\s,])([^।?!\"]{0,40}?)(?<![^\s,])(" + TUM_IMPERATIVES + r")(?=[\s।?!,…\"'—-]|$)")
AAP_FORMS = frozenset({"आप", "आपको", "आपका", "आपकी", "आपके", "आपने", "आपसे"})
TUM_FORMS = frozenset({"तुम", "तुम्हें", "तुम्हारा", "तुम्हारी", "तुम्हारे", "तुमने", "तुमसे", "तुमको", "तू", "तेरा", "तेरी", "तेरे", "तुझे", "तुझसे"})


def address_issues(text: str) -> list[str]:
    """आप with a तुम imperative in the same stretch (आप सब सुनो), or one clip addressing the listener both as आप and as तुम / तू.
    The old flag never fired: its trailing \\b cannot match after a vowel sign such as ो."""
    m = _ADDR.search(text)
    if m:
        return [f"'आप ... {m.group(2)}': आप takes a polite verb ({m.group(2)} is a तुम form); keep one address style"]
    toks = set(_DEV_TOKEN.findall(text))
    a, t = sorted(toks & AAP_FORMS), sorted(toks & TUM_FORMS)
    if a and t:
        return [f"the listener is addressed both as आप ({a[0]}) and as तुम/तू ({t[0]}); keep one address style for the whole clip"]
    return []


_FEM_2P = re.compile(r"(?:^|[\s,])आप((?:\s+[^\s।?!,]+){0,3}?)\s+([^\s।?!,]*(?:ईं|थीं|तीं|रहीं|सकीं|चुकीं|लीं|दीं|कीं|गईं|पाईं|आईं|हुईं|बैठीं))(?=[\s।?!,…]|$)")
_WINDOW_STOP = frozenset({"की", "के", "का", "को", "ने", "से", "कि", "जो", "वो", "वह", "ये", "यह", "वे", "लोग", "सब", "बिना"})


def listener_gender_issues(text: str, listener_gender: str | None) -> list[str]:
    """A male listener addressed with a feminine plural verb right after आप (आप ... पाईं / गईं / थीं / रहीं), with no possessive, clause word
    or third person between them. Masculine forms to a woman are not checked: 'आप ... गए' is common colloquially and the replay showed
    false positives ('आप बिना फ़ीस दिए')."""
    if listener_gender != "male":
        return []
    for m in _FEM_2P.finditer(text):
        between = m.group(1).split()
        if any(w in _WINDOW_STOP for w in between):
            continue
        return [f"'आप ... {m.group(2)}' is a feminine verb, but the listener is a man (use the masculine form, e.g. पाए / गए / थे / रहे)"]
    return []


def condition_target_issue(target_type) -> list[str]:
    if on("COND_NO_DATETIME") and target_type in DATETIME_TARGETS:
        return [f"a condition cannot be about a {target_type.value} (a date or time is not 'met'); put the if-part on an amount, count, percentage or quantity"]
    if on("COND_ONLY_COMPARABLE") and target_type in ID_TARGETS:
        return [f"a condition cannot be about a {target_type.value} (an id or number cannot be 'met'); put it on an amount, date, time, count, percentage or quantity"]
    if on("COND_NO_CODE") and target_type in CODE_TARGETS:
        return [f"a condition cannot be about an {target_type.value} (the speaker cannot know a code someone else receives); "
                "put the condition on an amount, date, time, count or quantity"]
    return []
