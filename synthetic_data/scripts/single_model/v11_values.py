"""v11 picker rules (3 Nov 2026): values that fit the story the card tells. Used by v9_features.ValuePicker; each rule has its own switch
(default on; SDG_<NAME>=0 turns it off, SDG_V9=0 turns all v9/v11 picker features off):

    SDG_NICE_TIMES=0       clock times keep the catalog's odd minutes (पाँच बजकर तिरपन मिनट) and the old part-of-day windows
    SDG_PCT_BY_KIND=0      percentages ignore what they are (monthly interest, GST, discount ...) and use the old 2-30 range
    SDG_AMOUNT_RELATIONS=0 amounts of one card are drawn in card order with no fee < base / cover > purchases relation
    SDG_DATE_WINDOWS=0     dates ignore 'a few days ahead', 'recently', 'after the weekend' ... (far dates for near events)
    SDG_COUNT_KIND=0       a count of years can be drawn as a calendar year (warranty 'two thousand seventeen')
    SDG_FACT_BUDGET=0      the number of facts per clip is not bounded by the word target (1 under 25 words, 2 under 45, 3 under 80)

The same module holds the rule checkers (`violations`) used by scripts/single_model/v11_picker_audit.py to count, over all cards, how many
drawn values break each rule before and after. The checkers read the drawn surface / meaning, not the code path that drew them, but they
use the same keyword classes as the fixes (so they measure consistency with these rules, not an independent truth).
No network, no model.
"""
from __future__ import annotations

import random
import re

SWITCHES = ("NICE_TIMES", "PCT_BY_KIND", "AMOUNT_RELATIONS", "DATE_WINDOWS", "COUNT_KIND", "FACT_BUDGET")

_RX: dict[str, re.Pattern] = {}


def _s(pat, text: str):
    """re.search with our own compiled-pattern cache (the catalog's patterns overflow re's 512-entry cache: 3x slower without this)."""
    if not isinstance(pat, str):
        return pat.search(text)
    rx = _RX.get(pat)
    if rx is None:
        rx = _RX[pat] = re.compile(pat)
    return rx.search(text)


_W = re.compile(r"[a-z]+")
_STOP = set("""a an the of to in on at by for from with and or but if is are was were be been has have had do does did not no this that
these those it its his her their them they he she him who which what when where while as than then so only also very more most less some
any each one two few several after before into out over under about just still already can could will would should may might must""".split())


def words(text: str) -> set[str]:
    out = set()
    for w in _W.findall((text or "").lower()):
        if w in _STOP or len(w) < 3:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > 4 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.add(w)
    return out


# ============================================================================ (a) times
# windows agree with HindiCalendar.period(): सुबह 4-11, दोपहर 12-15, शाम 16-19, रात 20-3
PART_OF_DAY = (
    (r"\bearly(?:[- ]in the)?[- ]morning\b|\bdawn\b|\bdaybreak\b|\bsunrise\b|\bfirst light\b|\bpre-?dawn\b", (5, 7), "सुबह"),
    (r"\blate (?:at )?night\b|\bafter midnight\b|\bmidnight\b|\bpast midnight\b", (22, 23), "रात"),
    (r"\bnoon\b|\bmidday\b|\blunch\b", (12, 13), "दोपहर"),
    (r"\blate afternoon\b", (14, 15), "दोपहर"),
    (r"\bmornings?\b|\bbreakfast\b|\bbefore office\b", (7, 11), "सुबह"),
    (r"\bafternoons?\b", (12, 15), "दोपहर"),
    (r"\bevenings?\b|\bdusk\b|\bsunset\b|\bafter office\b|\bend of the (?:day|workday)\b|\blast hour of the day\b", (16, 19), "शाम"),
    (r"\btonight\b|\bnights?\b|\bdinner\b|\bovernight\b", (20, 23), "रात"),
)
SPECIFIC_MINUTE = re.compile(r"\bexact(?:ly)?\b|\bprecise(?:ly)?\b|\bto the minute\b|\bodd minute\b|\bminutes? (?:past|after|before|to)\b")
NICE_MINUTES = ((0, 8), (30, 5), (15, 2), (45, 2))  # (minute, weight): o'clock and half past dominate in speech


def part_of_day(hint: str) -> tuple[tuple[int, int], str] | None:
    """The hour window and the Hindi period word a description's part-of-day words call for, or None."""
    for pat, window, word in PART_OF_DAY:
        if _s(pat, hint):
            return window, word
    return None


def nice_time(hint: str, h: int, m: int, rng: random.Random) -> tuple[int, int, str]:
    """(hour, minute, catalog style): the hour inside the description's part of day, the minute on :00/:15/:30/:45 (said as बजे / सवा /
    साढ़े / पौने, or डेढ़ / ढाई) unless the description asks for a specific minute."""
    pod = part_of_day(hint)
    if pod:
        a, b = pod[0]
        if not a <= h <= b:
            h = rng.randint(a, b)
    if SPECIFIC_MINUTE.search(hint):
        return h, m, "baje_minute" if m % 15 else "clock"
    if m not in (0, 15, 30, 45):
        m = rng.choices([x for x, _ in NICE_MINUTES], [w for _, w in NICE_MINUTES])[0]
    return h, m, "clock"


# ============================================================================ (b) percentages by what they are
# (pattern, low, high, step or None, discrete values or None, label). First match wins: specific before generic.
PCT_KINDS = (
    (r"\bgst\b|\bgoods and services tax\b", None, None, None, (5, 12, 18, 28), "GST"),
    (r"\btds\b|\btax deducted\b", None, None, None, (1, 2, 5, 10), "TDS"),
    (r"(?:\b(?:per month|a month|monthly|every month|each month)\b.*\b(?:interest|rate|charge)\b)|(?:\b(?:interest|rate|charge)\b.*\b(?:per month|a month|monthly|every month|each month)\b)|\bcredit[- ]card\b.*\b(?:interest|rate)\b|\b(?:interest|rate)\b.*\bcredit[- ]card\b",
     1.0, 4.0, 0.5, None, "monthly interest"),
    (r"\bstamp duty\b|\bregistration (?:fee|charge)s? rate\b", 1.0, 8.0, 0.5, None, "stamp duty"),
    (r"\bincome tax\b|\btax slab\b|\bslab\b", None, None, None, (5, 10, 15, 20, 30), "income-tax slab"),
    (r"\bcommission\b|\bbrokerage\b|\bagent'?s cut\b|\bmiddleman\b|\bdalali\b", 1.0, 10.0, 0.5, None, "commission"),
    (r"\bdiscount\b|\bcashback\b|\b(?:\d+% )?off\b|\bsale\b|\boffer\b|\bconcession\b|\brebate\b", 5.0, 50.0, 5.0, None, "discount"),
    (r"\b(?:fixed |bank |term )?deposit\b|\bfd\b|\bsavings\b|\bpost office scheme\b", 3.0, 8.0, 0.5, None, "deposit rate"),
    (r"\binterest\b|\brate of interest\b|\bloan rate\b|\bemi rate\b|\blending rate\b|\breturns?\b|\byield\b", 6.0, 24.0, 0.5, None, "annual interest"),
    (r"\bpenalty\b|\blate fee\b|\blate charge\b", 1.0, 5.0, 0.5, None, "penalty rate"),
    (r"\btax\b|\bcess\b|\bduty\b", 1.0, 30.0, 1.0, None, "tax"),
    (r"\bmoisture\b", 8.0, 22.0, 0.5, None, "moisture"),
    (r"\bmarks?\b|\bscore\b|\bpass(?:ing)? percentage\b|\bcut-?off\b|\bpercentile\b|\bresult\b|\bgrade\b", 33.0, 98.0, 1.0, None, "marks"),
    (r"\battendance\b", 50.0, 98.0, 1.0, None, "attendance"),
    (r"\bbattery\b|\bcharged?\b", 5.0, 95.0, 5.0, None, "battery"),
    (r"\bhike\b|\bincrement\b|\braise\b|\bappraisal\b|\binflation\b|\bprice rise\b|\bincrease\b|\brise\b|\bgrowth\b", 2.0, 30.0, 1.0, None, "rise"),
    (r"\bturnout\b|\boccupancy\b|\bvote share\b|\bfill(?:ed)?\b", 20.0, 95.0, 1.0, None, "share filled"),
)


def percent_kind(hint: str):
    """(low, high, step, discrete values, label) for what the percentage is, or None when no keyword names it."""
    for pat, lo, hi, step, values, label in PCT_KINDS:
        if _s(pat, hint):
            return lo, hi, step, values, label
    return None


def percent_draw(hint: str, rng: random.Random, qual: tuple[float, float] | None, rel: tuple[float, float] | None) -> float | None:
    """A percentage for this description (None: no kind keyword, keep the old path). `qual` is the qualifier range ('a small percent'),
    `rel` an already computed relation range (lo, hi) to the previous percentage. The kind range wins over a qualifier that contradicts it."""
    k = percent_kind(hint)
    if k is None:
        return None
    lo, hi, step, values, _ = k
    bounds = [b for b in (rel, qual) if b]
    if values:
        pool = list(values)
        for b in bounds:
            sub = [v for v in pool if b[0] <= v <= b[1]]
            pool = sub or pool
        return float(rng.choice(pool))
    a, z = lo, hi
    for b in bounds:
        na, nz = max(a, b[0]), min(z, b[1])
        if na <= nz:
            a, z = na, nz
    import math

    a = lo + math.ceil((a - lo) / step - 1e-9) * step  # back on the kind's grid (5, 10, 15 for a discount)
    if a > z:
        a = min(hi, max(lo, lo + round((z - lo) / step) * step))
        return a
    n = int((z - a) / step + 1e-9)
    return a + step * rng.randint(0, max(0, n))


def percent_ok(hint: str, value: float) -> bool:
    k = percent_kind(hint)
    if k is None:
        return True
    lo, hi, step, values, _ = k
    if values:
        return value in values
    return lo <= value <= hi and abs((value - lo) / step - round((value - lo) / step)) < 1e-9


# ============================================================================ (c) relations between amounts of one card
PART = (r"\b(?:(?:convenience|late|processing|service|booking|handling|delivery|platform|cancellation|transaction|extra|additional|agent'?s?|gateway|surge|small|hidden|valve|diesel)\s+(?:fees?|charges?)|commission|deductions?|deducted|cut|penalty|penalties|fines?|interest|tax|gst|tds|tip|surcharge|brokerage|stamp duty|cashback|discount|on top of)\b")
BASE = r"\b(?:price|cost|bill|total|amount|fare|tickets?|rent|salary|claim|loan|value|mrp|invoice|order|purchases?|payments?|sale|sum|balance|budget|estimate|quote|quoted|premium|emi|fees?|charges?)\b"
CEILING = r"\b(?:cover|coverage|limit|sum insured|cap|ceiling|sanctioned|credit line|entitlement)\b"
COVERED = r"\b(?:purchases?|bought|shopping|items|spent|expenses?|spend)\b"  # what a cover / limit is over (narrow: a shortfall story keeps its gap)
PER_UNIT = r"\bper\b|\bhourly\b|\bdaily\b|\ba day\b|\brate\b|\beach\b"
SMALL = r"\b(?:small|tiny|nominal|token|minor|little|modest|few tens)\b"
REL_WORDS = re.compile(r"\b(?:double|twice|half|a little|slightly|just (?:above|over|below|under|short)|a small share|a fraction|most of|higher|more than|above|over the|bigger|larger|extra|lower|less than|below|smaller|short of|fewer|on top of)\b")


def amount_role(desc: str) -> str:
    """'part' (a fee, charge, cut ... on something), 'ceiling' (a cover or limit over purchases), or 'base'.
    The earliest keyword in the description decides ('the commission on the sale value' is a part, 'the bill after the discount' a base).
    A plain fee ('the annual bus fee') is a base; only a fee ON something ('the convenience fee', 'the late fee') is a part."""
    d = desc.lower()
    hits = []
    for role, pat in (("part", PART), ("base", BASE), ("ceiling", CEILING)):
        m = _s(pat, d)
        if m:
            hits.append((m.start(), -len(m.group(0)), role))
    return min(hits)[2] if hits else "base"


def has_relation(desc: str) -> bool:
    return REL_WORDS.search(desc.lower()) is not None


def amount_order(card, indexes: list[int]) -> list[int]:
    """Iteration order for ValuePicker.world: amounts are re-ordered among their own positions so bases come first, then ceilings, then
    parts; inside a role, an amount described relative to another ('a little above the quoted total') after those without one.
    Other entities keep their places."""
    from sdg.models import SlotType  # local: keep the module importable without sdg for the rule tests

    amt = [i for i in indexes if card.entities[i].type is SlotType.AMOUNT_INR]
    rank = {"base": 0, "ceiling": 1, "part": 2}
    srt = sorted(amt, key=lambda i: (rank[amount_role(card.entities[i].description)], has_relation(card.entities[i].description), i))
    it = iter(srt)
    return [next(it) if i in amt else i for i in indexes]


def reference(desc: str, drawn: list[tuple[str, float, str]], roles=("base",)) -> tuple[str, float, str] | None:
    """The earlier amount this description is about: the one sharing most content words. With no shared word: the only candidate that is
    not a per-unit rate ('the price per bundle', 'the hourly rate'), if there is exactly one; else None (no evidence they are related)."""
    cands = [d for d in drawn if d[2] in roles and d[0] != desc]
    if not cands:
        return None
    mine = words(desc)
    best = max(range(len(cands)), key=lambda k: (len(words(cands[k][0]) & mine), k))
    if words(cands[best][0]) & mine:
        return cands[best]
    whole = [c for c in cands if not _s(PER_UNIT, c[0].lower())]
    return whole[0] if len(whole) == 1 else None


def amount_bounds(desc: str, lo: int, hi: int, drawn: list[tuple[str, float, str]]) -> tuple[int, int, str | None]:
    """(lo, hi, note) after the card's relations: a part below its base ('small' well below), a cover above the purchases it covers."""
    role = amount_role(desc)
    d = desc.lower()
    if role == "part" and not has_relation(desc):
        ref = reference(desc, drawn, ("base",))
        if ref is None:
            return lo, hi, None
        frac = 0.15 if _s(SMALL, d) else 0.35
        cap = max(10, int(ref[1] * frac))
        if lo > cap:
            lo = max(10, int(cap * 0.25))
        hi = min(hi, cap)
        if lo > hi:
            lo = max(1, hi // 2)
        return lo, hi, f"below {int(ref[1])}"
    if role == "ceiling" and not has_relation(desc):
        covered = [x for x in drawn if x[2] == "base" and _s(COVERED, x[0].lower())]
        if not covered:
            return lo, hi, None
        top = max(b[1] for b in covered)
        lo = max(lo, int(top * 1.2))
        hi = max(hi, lo * 3)
        return lo, hi, f"above {int(top)}"
    return lo, hi, None


def amount_violations(card_amounts: list[tuple[str, float]]) -> list[str]:
    """Rule checks on the drawn amounts of one card [(description, rupees)] (card order). Amounts whose description states a relation
    ('a little above the price') are left to that relation and not counted here."""
    out = []
    drawn = [(d, v, amount_role(d)) for d, v in card_amounts]
    for d, v, role in drawn:
        if has_relation(d):
            continue
        if role == "part":
            ref = reference(d, drawn, ("base",))
            if ref and v >= ref[1]:
                out.append("part_not_below_base")
            elif ref and _s(SMALL, d.lower()) and v > 0.25 * ref[1]:
                out.append("small_part_not_well_below")
        if role == "ceiling":
            covered = [x for x in drawn if x[2] == "base" and _s(COVERED, x[0].lower())]
            if covered and v < max(b[1] for b in covered):
                out.append("ceiling_below_purchases")
    return out


# ============================================================================ (d) dates that honour the description
_NEAR_PAST = r"\b(?:a few days (?:ago|back|earlier)|few days (?:ago|back)|a couple of days (?:ago|back|earlier)|couple of days (?:ago|back)|recent(?:ly)?|the other day|days ago|days back|a day or two ago|earlier this week|just (?:last|this) week|lately)\b"
_NEAR_FUTURE = r"\b(?:(?:a )?few days (?:ahead|away|from now|later|before)|in a few days|in (?:a couple of|two|three) days|a couple of days (?:ahead|away|from now|later|before)|couple of days (?:ahead|away|before)|coming days|days ahead|days away|within days|soon|shortly|coming up|this week|later this week|within (?:the|a) (?:coming )?week|within a week|in a week|by the end of the week|end of the week)\b"
_WEEKS_FUTURE = r"\b(?:(?:a few|several|two|three|some) weeks (?:away|ahead|from now|later)|in (?:a few|two|three) weeks|still weeks away|weeks away|weeks ahead)\b"
_WEEKS_PAST = r"\b(?:(?:a few|several|two|three|some) weeks (?:ago|back|earlier)|weeks ago|weeks back)\b"
WEEKDAYS_HI = ("सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार")
CODES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def date_class(hint: str) -> str | None:
    """The time window a date description names, or None. Order matters: exact words before vague ones."""
    h = hint
    if _s(r"\bday after tomorrow\b", h):
        return "plus2"
    if _s(r"\bday before yesterday\b", h):
        return "minus2"
    if _s(r"\btoday\b|\btonight\b|\bthis (?:morning|evening|afternoon)\b|\bsame day\b|\bthe current (?:journey )?day\b", h):
        return "today"
    if _s(r"\btomorrow\b|\bthe next day\b|\bnext morning\b|\bthe following day\b", h):
        return "plus1"
    if _s(r"\byesterday\b|\bthe night before\b|\blast night\b|\bprevious day\b", h):
        return "minus1"
    if _s(r"\bafter the week-?end\b|\bafter (?:the )?sunday\b|\bstart of (?:the )?(?:next )?week\b|\bcoming monday\b|\bmonday\b", h):
        return "after_weekend"
    if _s(r"\bbefore the week-?end\b", h):
        return "before_weekend"
    if _s(r"\bweek-?end\b", h):
        return "weekend"
    if _s(r"\bnext week\b|\bcoming week\b|\bthe week after\b", h) and not _s(_NEAR_FUTURE, h):
        return "next_week"
    if _s(r"\blast week\b|\bprevious week\b", h):
        return "last_week"
    if _s(_NEAR_PAST, h):
        return "near_past"
    if _s(_NEAR_FUTURE, h):
        return "near_future"
    if _s(_WEEKS_FUTURE, h):
        return "weeks_future"
    if _s(_WEEKS_PAST, h):
        return "weeks_past"
    if _s(r"\bthis month\b|\blater this month\b|\bend of (?:the|this) month\b|\bmonth-?end\b", h):
        return "this_month"
    return None


def date_window(hint: str, rng: random.Random) -> tuple[str, str, str | None] | None:
    """(catalog value, catalog kind, surface override or None) for a date whose description names a window; None: keep the old draw.
    Near windows never get a calendar date; 'after the weekend' is Monday; 'a few days ahead' is परसों or this/next weekday."""
    c = date_class(hint)
    wd = lambda codes: rng.choice(codes)  # noqa: E731
    if c == "plus2":
        return "+2d", "relative", None
    if c == "minus2":
        return "-2d", "relative", None
    if c == "today":
        return "0d", "relative", None
    if c == "plus1":
        return "+1d", "relative", None
    if c == "minus1":
        return "-1d", "relative", None
    if c == "after_weekend":
        return rng.choice(("on:mon", "on:mon", "next:mon")), "weekday", None  # सोमवार / अगले सोमवार
    if c == "before_weekend":
        return "on:fri", "weekday", rng.choice(("शुक्रवार", "इस शुक्रवार"))
    if c == "weekend":
        d = wd(("sat", "sun"))
        return f"on:{d}", "weekday", rng.choice(("इस ", "")) + WEEKDAYS_HI[CODES.index(d)]
    if c == "next_week":
        if rng.random() < 0.5:
            return "next:week", "relative_period", "अगले हफ़्ते"
        d = wd(CODES[:5])
        return f"next:{d}", "weekday", None
    if c == "last_week":
        return "last:week", "relative_period", "पिछले हफ़्ते"
    if c == "near_future":
        r = rng.random()
        if r < 0.35:
            return "+2d", "relative", None
        d = wd(CODES)
        return f"on:{d}", "weekday", ("इस " if r < 0.75 else "") + WEEKDAYS_HI[CODES.index(d)]
    if c == "near_past":
        r = rng.random()
        if r < 0.4:
            return "-2d", "relative", None
        d = wd(CODES)
        return f"on:{d}", "weekday", None  # सोमवार (को): the verb carries the past
    if c == "weeks_future":
        return f"next:{rng.randint(1, 28)}", "dom_month", None
    if c == "weeks_past":
        return f"last:{rng.randint(1, 28)}", "dom_month", None
    if c == "this_month":
        late = _s(r"\bend of\b|\bmonth-?end\b", hint)
        return f"this:{rng.randint(25, 28) if late else rng.randint(1, 28)}", "dom_month", None
    return None


def date_violation(hint: str, meaning: str, surface: str) -> str | None:
    """Check a drawn date (meaning string from ValuePicker.draw) against the description's window. None = fine."""
    c = date_class(hint)
    if c is None:
        return None
    m = meaning.lower()
    far = bool(_s(r"\bday \d+ of (?:next|this|last) month\b|^\d{4}-\d\d-\d\d|^-?-?\d\d-\d\d$|\bday \d+ of the month\b", m)) or bool(
        re.fullmatch(r"\d{2}-\d{2}", m))
    future = bool(_s(r"\bnext\b|tomorrow|future", m)) or "अगले" in surface
    past = bool(_s(r"\blast\b|yesterday|past", m)) or "पिछले" in surface
    if c in ("near_future", "near_past", "next_week", "last_week", "weekend", "after_weekend", "before_weekend", "plus1", "plus2",
             "minus1", "minus2", "today") and far:
        return f"{c}: far date"
    if c in ("near_past", "last_week", "minus1", "minus2", "weeks_past") and future:
        return f"{c}: future date"
    if c in ("near_future", "next_week", "plus1", "plus2", "weeks_future", "after_weekend") and past:
        return f"{c}: past date"
    if c == "after_weekend" and "mon" not in m:
        return "after_weekend: not Monday"
    if c == "weekend" and not _s(r"\b(?:sat|sun)\b", m):
        return "weekend: not Saturday/Sunday"
    if c == "weeks_future" and not _s(r"next month|this month", m) and not far:
        return "weeks_future: too near"
    return None


# ============================================================================ (e) counts of the right kind
_CAL_YEAR = re.compile(r"\bpassing year\b|\byear of\b|\bwhich year\b|\bthe year (?:it|he|she|they|of|when|in)\b|\bbatch\b|\bcalendar year\b|\bmodel year\b|\bsince the year\b|\bborn in\b|\bmanufacturing year\b|\bthe year\b")
_COUNT_UNITS = (("year", r"\byears\b|\bcount of years\b|\bnumber of years\b|\byear(?:s)? (?:warranty|guarantee|old)\b|\b(?:warranty|guarantee|tenure|lease|term|experience|service|validity|age)\b[^,.;]*\byears?\b|\byears?\b[^,.;]*\b(?:warranty|guarantee|tenure|lease|term|experience|service|validity)\b"),
                ("month", r"\bmonths\b|\bnumber of months\b"), ("week", r"\bweeks\b"), ("day", r"\bdays\b"),
                ("people", r"\bpeople\b|\bpersons\b|\bmembers\b|\bguests\b|\bchildren\b|\bpassengers\b|\bworkers\b|\bstudents\b|\bvoters\b"),
                ("point", r"\bpoints\b|\bmarks\b|\bruns\b|\bvotes\b"))


def count_kind(hint: str) -> str | None:
    """What a count counts, when the description says it: 'year' (a count of years, never a calendar year), 'month', 'day', ..."""
    for kind, pat in _COUNT_UNITS:
        if _s(pat, hint):
            if kind == "year" and _CAL_YEAR.search(hint) and not _s(r"\byears\b|\bcount of years\b|\bnumber of years\b", hint):
                return None
            return kind
    return None


COUNT_DEFAULT = {"year": (1, 10), "month": (1, 12), "week": (1, 8), "day": (1, 30)}


def count_violation(hint: str, form: str | None, value: float | int | None) -> str | None:
    k = count_kind(hint)
    if k is None:
        return None
    if form in ("year", "ordinal") and k in ("year", "month", "week", "day", "people", "point"):
        return f"count of {k}s drawn as a{'n ordinal' if form == 'ordinal' else ' calendar year'}"
    if k == "year" and value is not None and value >= 100 and not _s(r"\bhundreds?\b", hint):
        return "count of years >= 100"
    return None


# ============================================================================ (f) facts per word target
def fact_budget(word_target: int) -> int:
    """At most 1 fact under 25 words, 2 under 45, 3 under 80, else about one per 20 words (the v10 entity cap still bounds the total)."""
    if word_target < 25:
        return 1
    if word_target < 45:
        return 2
    if word_target < 80:
        return 3
    return max(3, round(word_target / 20))
