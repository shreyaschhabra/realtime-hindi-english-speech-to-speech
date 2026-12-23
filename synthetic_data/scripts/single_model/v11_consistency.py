"""v11 consistency layer (offline, deterministic): cheap checks that the clip's words agree with its facts and with themselves.
Run after the format gates. Switch: SDG_CONSISTENCY=0 turns the layer off. Each check is a FLAG unless its name is in GATES
(rejecting); a check is in GATES only if its replay over the accepted clips of prompt_tune8 / 9 / 11 showed few false positives
(scripts/single_model/v11_consistency_replay.py; numbers in SP/v11_changes.md).

Checks (each returns a list of short English issue strings, written so the writer can fix them on a retry):
    time_period    a clock time and a different part-of-day word right next to it ('सुबह ... शाम को सात बजे')
    time_vs_desc   the time's own period word contradicts the description's part of day (an evening thing at सुबह)
    amount_repeat  an amount said outside the tagged facts that differs from the tagged amount (two different sums for one thing)
    unit_fit       a quantity's unit is not the unit the description names (a generator in टन when it says kilowatts); a count of
                   years / days ... followed by a different unit word (वारंटी चार दिन for 'warranty years')
    tense          a past-only date (कल = yesterday, पिछले ...) in a sentence with only future verbs, or a future-only date in a sentence
                   with only past verbs
No network, no model.
"""
from __future__ import annotations

import os
import re

import v11_values as V

# From the replay over 75 accepted clips (tune8 muse_v8 19, tune9 opus_v9 18, tune11 scratch_v10 19 + scratch_v10_med 19):
# unit_fit 3 hits, all true (the 'तीन टन' generator); tense 2 hits, both true (home_utilities_housing-022-07, a next-month shutdown told
# in the past); 0 false positives each -> rejecting gates. amount_repeat: 10 hits, all false (self-corrections) before the fix, 0 after;
# time_period / time_vs_desc: 0 hits -> flags until a replay shows their precision.
GATES: frozenset[str] = frozenset({"unit_fit", "tense"})
PERIOD_WORDS = ("सुबह", "दोपहर", "शाम", "रात")
_TOK = re.compile(r"[ऀ-ॣ०-ॿ‌‍]+")
UNIT_WORDS = {
    "kw": ("किलोवाट", "केवी", "केवीए"), "kg": ("किलो", "केजी", "किलोग्राम"), "quintal": ("क्विंटल",), "tonne": ("टन",),
    "litre": ("लीटर", "लिटर"), "inch": ("इंच",), "acre": ("एकड़",), "hectare": ("हेक्टेयर",), "km": ("किलोमीटर", "केएम"),
    "metre": ("मीटर",), "gb": ("जीबी",), "mbps": ("एमबीपीएस",), "watt": ("वाट",), "hp": ("एचपी", "हॉर्सपावर"),
    "sqft": ("स्क्वायर", "वर्ग"), "bigha": ("बीघा",), "gram": ("ग्राम",), "dozen": ("दर्जन",),
}
COUNT_UNIT_WORDS = {"year": ("साल", "वर्ष", "बरस", "ईयर"), "month": ("महीने", "महीना", "मंथ"), "week": ("हफ़्ते", "हफ्ते", "हफ़्ता", "सप्ताह", "वीक"),
                    "day": ("दिन", "डेज़", "डे")}
_ALL_TIME_UNITS = {w: k for k, ws in COUNT_UNIT_WORDS.items() for w in ws} | {"घंटे": "hour", "घंटा": "hour", "मिनट": "minute"}
FUTURE_EXCLUDE = frozenset("लगा लगी लगे आगे भागे जागे माँगे माँगी माँगा मांगा मांगी मांगे अगले अगली अगला भागा भागी धागा सगी सगे रागी "
                           "जगा जगी जगे दागी ठगा ठगी ठगे".split())
PAST_WORDS = frozenset("था थी थे थीं गया गई गए गयी हुआ हुई हुए किया दिया लिया आया आई आए आये पहुँचा पहुँची पहुँचे बताया कहा".split())
RUPEE = ("रुपये", "रुपए", "रुपया", "रुपीज़", "रुपीस")


def on() -> bool:
    return os.environ.get("SDG_V9", "1").strip() != "0" and os.environ.get("SDG_CONSISTENCY", "1").strip() not in ("0", "false", "off", "no")


def _tokens_with_pos(text: str):
    return [(m.group(0), m.start(), m.end()) for m in _TOK.finditer(text)]


def _spans(text: str, ents: list[dict]) -> list[dict]:
    """Every occurrence of every entity surface in the text (ents need slot_id, type, surface)."""
    out = []
    for e in ents:
        s = e.get("surface") or ""
        if not s:
            continue
        for m in re.finditer(re.escape(s), text):
            out.append({**e, "start": m.start(), "end": m.end()})
    return sorted(out, key=lambda x: x["start"])


def time_period(text: str, ents: list[dict]) -> list[str]:
    out = []
    toks = _tokens_with_pos(text)
    for sp in _spans(text, [e for e in ents if e["type"] == "time"]):
        own = next((w for w in sp["surface"].split() if w in PERIOD_WORDS), None)
        if own is None:
            continue
        before = [t for t, a, b in toks if b <= sp["start"]][-3:]
        after = [t for t, a, b in toks if a >= sp["end"]][:1]
        other = [w for w in before + after if w in PERIOD_WORDS and w != own]
        if other:
            out.append(f"'{other[0]}' next to the time '{sp['surface']}' (which is {own}): one part of the day only")
    return out


def time_vs_desc(text: str, ents: list[dict]) -> list[str]:
    out = []
    for e in ents:
        if e["type"] != "time" or not e.get("what"):
            continue
        pod = V.part_of_day(e["what"].lower())
        own = next((w for w in (e.get("surface") or "").split() if w in PERIOD_WORDS), None)
        if pod and own and own != pod[1] and not (pod[1] == "रात" and own == "शाम" and "tonight" in e["what"].lower()):
            out.append(f"the time '{e['surface']}' is {own}, but it is '{e['what']}'")
    return out


def _number_words():
    from sdg.spoken_numbers import number_words  # local import: sdg is only needed when this check runs
    return number_words()


def amount_repeat(text: str, ents: list[dict]) -> list[str]:
    amounts = [e for e in ents if e["type"] == "amount_inr" and e.get("surface")]
    if not amounts:
        return []
    masked = text
    for sp in sorted(_spans(text, amounts), key=lambda x: -x["start"]):
        masked = masked[: sp["start"]] + " ॐ " * 1 + masked[sp["end"]:]
    nums = _number_words()
    toks = _TOK.findall(masked)
    out = []
    for i, t in enumerate(toks):
        if t in RUPEE and i > 0 and toks[i - 1] in nums:
            j = i - 1
            while j > 0 and toks[j - 1] in nums:
                j -= 1
            phrase = " ".join(toks[j:i + 1])
            if "ॐ" in toks[i + 1:i + 5]:
                continue  # a self-correction: the wrong amount right before the fact ('चार सौ नहीं पाँच सौ रुपये') is meant to differ
            if not any(phrase == a["surface"] or a["surface"].endswith(phrase) for a in amounts):
                out.append(f"'{phrase}' is a second amount not given as a fact (the fact is '{amounts[0]['surface']}'); say only the fact")
    return out


def unit_fit(text: str, ents: list[dict]) -> list[str]:
    out = []
    toks = _tokens_with_pos(text)
    for e in ents:
        what = (e.get("what") or "").lower()
        if e["type"] == "quantity_unit" and what:
            want = _explicit_unit(what)
            if want and want in UNIT_WORDS and not any(u in (e.get("surface") or "") for u in UNIT_WORDS[want]):
                out.append(f"the quantity '{e['surface']}' is not in {want} as '{e['what']}' says")
    for sp in _spans(text, [e for e in ents if e["type"] == "count_or_ordinal" and e.get("what")]):
        kind = V.count_kind(sp["what"].lower())
        if kind not in COUNT_UNIT_WORDS:
            continue
        nxt = [t for t, a, b in toks if a >= sp["end"]][:1]
        if nxt and nxt[0] in _ALL_TIME_UNITS and _ALL_TIME_UNITS[nxt[0]] != kind:
            out.append(f"'{sp['surface']} {nxt[0]}' but '{sp['what']}' counts {kind}s")
    return out


def _explicit_unit(hint: str):
    import v9_features as F  # local: v9_features imports v11_values, not this module
    return F.explicit_unit(hint)


def _direction(e: dict) -> str | None:
    """'past' / 'future' for a date fact whose meaning fixes it, else None."""
    m = (e.get("means") or "").lower()
    s = e.get("surface") or ""
    if "past" in m or "yesterday" in m or s.startswith("पिछले"):
        return "past"
    if "future" in m or "tomorrow" in m or s.startswith("अगले"):
        return "future"
    return None


def _sentences(text: str):
    start = 0
    for m in re.finditer(r"[।?!…]+", text):
        yield start, m.end()
        start = m.end()
    if start < len(text):
        yield start, len(text)


def tense(text: str, ents: list[dict]) -> list[str]:
    out = []
    dates = [e for e in ents if e["type"] == "date" and _direction(e)]
    for sp in _spans(text, dates):
        a, b = next(((a, b) for a, b in _sentences(text) if a <= sp["start"] < b), (0, len(text)))
        toks = [t for t in _TOK.findall(text[a:b]) if t not in sp["surface"].split()]
        if {"अगर", "यदि", "अगरचे"} & set(toks):
            continue  # a condition may join a past fact to a future result ('अगर कल वाला पैसा आ गया तो कल ले लेंगे')
        fut = [t for t in toks if len(t) > 2 and re.search(r"(?:गा|गी|गे|गीं)$", t) and t not in FUTURE_EXCLUDE]
        past = [t for t in toks if t in PAST_WORDS]
        d = _direction(sp)
        if d == "past" and fut and not past:
            out.append(f"'{sp['surface']}' is in the past, but the sentence says '{fut[0]}' (future)")
        if d == "future" and past and not fut:
            out.append(f"'{sp['surface']}' is still to come, but the sentence says '{past[0]}' (past)")
    return out


CHECKS = {"time_period": time_period, "time_vs_desc": time_vs_desc, "amount_repeat": amount_repeat, "unit_fit": unit_fit, "tense": tense}


def run(text: str, ents: list[dict]) -> list[dict]:
    """[{name, status (fail|flag), detail}] for every check that found something. ents: slot_id, type, surface, what, means."""
    if not on():
        return []
    out = []
    for name, fn in CHECKS.items():
        issues = fn(text, ents)
        if issues:
            out.append({"name": "consistency_" + name, "status": "fail" if name in GATES else "flag", "detail": "; ".join(issues)})
    return out
