"""v10 (3 Nov 2026): the writer gets a short natural-language brief of ONE moment instead of the card dumped as JSON.

Switch: SDG_V10 (default on in this copy; SDG_V10=0 restores the v9 behaviour and the v8 template). Pieces:
    focus(card, plan, roles)      the clip's point: one tension of the card, seeded, preferring one that names the speaker or listener
    fact_preference(card, focus)  entity index -> word overlap with the focus, so ValuePicker.pick chooses facts that serve the point
    entity_cap(word_target)       at most about one entity per 14 words (a 12-word clip carries one value, not two)
    brief(...)                    the text block the v10 template puts after @@CACHE@@
No network, no model.
"""
from __future__ import annotations

import os
import random
import re

from sdg.models import LIST_SLOT_TYPES, SlotType

WORDS_PER_ENTITY = 14  # tune8/9: clips with one value every 6-11 words read as wedged (automotive-012-08, home_utilities_housing-027-01)

_STOP = set("""a an the of to in on at by for from with and or but if is are was were be been being has have had do does did not no
this that these those it its his her their them they he she him who whom which what when where while as than then so only also very
more most less some any each every one two few several after before into out over under about against up down off just still
already yet can could will would should may might must shall says say said gets get got give gives given wants want""".split())


def on() -> bool:
    return os.environ.get("SDG_V10", "1").strip() not in ("0", "false", "off", "no")


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z]+", (text or "").lower()) if w not in _STOP and len(w) > 2}


def _role_words(role: str) -> set[str]:
    return content_words(role.replace("_", " "))


def focus(card, plan, roles) -> str | None:
    """One tension of the card: what this clip is about. Seeded by the pair group (both halves of a pair share it) or the slot."""
    tensions = [t for t in (getattr(card, "tensions", None) or ()) if t and t.strip()]
    if not tensions:
        return None
    speaker, listener = roles[0], roles[1]
    who = _role_words(speaker) | _role_words(listener)
    rng = random.Random(f"{plan.variant_group_id or plan.seed}|v10-focus")
    weights = [3 if content_words(t) & who else 1 for t in tensions]
    return rng.choices(tensions, weights=weights, k=1)[0]


CODE_TYPES = frozenset({SlotType.PHONE_NUMBER, SlotType.OTP_CODE, SlotType.PIN_CODE, SlotType.REFERENCE_ID})
SHORT_CLIP_WORDS = 30  # below this a dictated code (6-10 digit words) would fill half the clip (home_utilities_housing-027-01, v9)


def fact_preference(card, focus_text: str | None, word_target: int = 999) -> dict[int, int]:
    """entity index -> overlap of its description with the focus (0 = unrelated); a dictated code in a short clip goes last.
    Used to order the code's fact choice."""
    want = content_words(focus_text) if focus_text else set()
    out = {i: len(content_words(e.description) & want) for i, e in enumerate(card.entities)}
    if word_target < SHORT_CLIP_WORDS:
        out = {i: (-5 if card.entities[i].type in CODE_TYPES else v) for i, v in out.items()}
    return out


def entity_cap(word_target: int) -> int:
    return max(1, round(word_target / WORDS_PER_ENTITY))


def capped_range(rng_pair: tuple[int, int], word_target: int) -> tuple[int, int]:
    lo, hi = rng_pair
    cap = entity_cap(word_target)
    new_hi = min(hi, max(cap, 1))
    new_lo = min(lo, new_hi)
    return new_lo, new_hi


def gate_window(word_target: int, tol: float, tol_over: float, max_words: int | None = None) -> tuple[int, int]:
    """The word_count gate's window (bplus_checks.run_checks), so the prompt can state it."""
    slack = max(tol * word_target, 4.0)
    low = word_target - slack
    high = word_target + max(tol_over * word_target, 4.0 if word_target < 40 else 0.0)
    if max_words is not None:
        high = min(high, float(max_words))
    return max(1, int(low + 0.999)), int(high)


REGISTER = {
    "formal": ("polite and respectful: आप with polite verbs (बताइए, कर दीजिए, रही हैं), जी where it fits; plain everyday words, "
               "never bookish ones"),
    "casual": ("relaxed and everyday. With family, friends or someone younger: तुम or तू as the relationship allows, one of them all "
               "through. With a customer, a stranger or an official: still आप, only simpler and warmer"),
}
AGE_TONE = {
    "age_18_30": "English words come easily to you",
    "age_31_50": "you mix in common English words where people usually do",
    "age_51_plus": "you use fewer English words and more plain Hindi ones",
}
LISTENER = {
    "female": "a woman", "male": "a man", "group": "a group of people",
    "unspecified": ("gender not fixed: if the situation says he or she for this person, follow it; otherwise avoid verb or adjective "
                    "endings that show the listener's gender"),
}


def _who(role: str, people) -> str:
    desc = next((p.description for p in people if p.role == role), "")
    name = role.replace("_", " ")
    return f"the {name}" + (f" ({desc})" if desc else "")


def brief(card, plan, roles, focus_text, *, age_band_text: str, mode_instruction: str) -> str:
    speaker, listener, lg = roles
    others = [p for p in card.people if p.role not in (speaker, listener)]
    me = "a woman" if plan.profile.gender.value == "female" else "a man"
    lines = [
        f"Situation (the whole story; your clip is one moment of it): {card.scenario}",
        f"You are {_who(speaker, card.people)}: {me}, {age_band_text}; {AGE_TONE.get(plan.profile.age_band.value, '')}.",
        f"You are talking to {_who(listener, card.people)}: {LISTENER.get(lg, lg)}.",
    ]
    if others:
        lines.append("Others in the story (mention them only if it helps): " + "; ".join(_who(p.role, card.people) for p in others) + ".")
    if focus_text:
        lines.append(f"This clip is about: {focus_text}. Your goal comes from this point: what you want this listener to know or do now.")
    else:
        lines.append("This clip is about: one concrete point of the situation that matters to this listener now.")
    lines.append(f"How you speak: {REGISTER[plan.profile.speech_register.value]}.")
    lines.append(f"How the clip starts ({plan.mode.value}): {mode_instruction}")
    return "\n".join(lines)


def choosable_entities(card, facts, options=None) -> str:
    """With code facts only list-type entities are left to choose; without facts every entity is listed (old path)."""
    rows = []
    for i, e in enumerate(card.entities, 1):
        if facts and e.type not in LIST_SLOT_TYPES:
            continue
        row = f"E{i} [{e.type.value}] {e.description}"
        if options and options.get(i):
            row += "  | starting points: " + " / ".join(options[i])  # v11 VALUE_OPTIONS
        rows.append(row)
    return "\n".join(rows)


VALUE_RULES = """How to write values you create (no facts were given for them). Where an entity shows "starting points", they are only examples from the right range: use one if it fits the story, or write another sensible value of your own; the unit and size must make sense for the thing described and fit the other values in the clip.
The spoken words go in created_surface, the same value in English words in created_value.
- amount: number + रुपये (दो सौ बीस रुपये, डेढ़ लाख रुपये); Indian scale (हज़ार, लाख, करोड़), never मिलियन.
- date: बाईस मार्च, पहली नवंबर, अगले शुक्रवार, कल. time: शाम छह बजे, साढ़े दस बजे, पौने ग्यारह बजे (no day in front of it).
- quantity: one number + one unit (दो किलो, पाँच सौ एमएल). percentage: number + प्रतिशत or परसेंट. count: the number only (तीसरी, बयालीस).
- phone, OTP, PIN, reference: the digits one by one in the clip's digit style; never a pattern like 9876543210.
"""


def draft_ratio(draft: str, spoken: str) -> float | None:
    """How far plan.draft and the segmented text agree (word sequence ratio), for the attempts log only."""
    if not isinstance(draft, str) or not draft.strip():
        return None
    import difflib

    tok = lambda s: re.findall(r"[ऀ-ॣ०-ॿ‌‍]+", s)  # noqa: E731
    return round(difflib.SequenceMatcher(None, tok(draft), tok(spoken)).ratio(), 3)
