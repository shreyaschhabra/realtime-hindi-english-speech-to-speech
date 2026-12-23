"""The single-model pipeline runner: ONE writer call per clip, plan first, then tagged sentences; code gates around it.
No brief call, no judge call. Uses the planner, people tagger, entity catalog, BriefChecker (sdg.plan_check), build_slots and the provider.

Usage (from a Synthetic-Data-Generation clone, its venv, PYTHONPATH=src):
    SDG_BENCH_LOG=calls.jsonl OPENROUTER_API_KEY=... \
    python bplus_run.py --config-dir CFG --run-dir RUN [--max-reattempts 2] [--workers 6]

The key is read from the environment by the provider only. Nothing here writes it anywhere.
Writes RUN/handoff.jsonl (accepted clips), rejects.jsonl, attempts.jsonl (one row per call), slots.jsonl (the plan),
viewer_context.json (the real prompt sent for each accepted clip, scenario card, entities) and run_report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bplus_checks as B
import hard_case_nlp as H
import hindi_punct as P  # noqa: E402
import md_reply as MD  # noqa: E402  (v13: markdown reply, code derives the segments)
import grammar_nlp as GN  # noqa: E402  (UD feature checks; no lexical grammar patterns)
import v9_features as F  # noqa: E402  (3 Nov 2026 audit: switches SDG_<NAME>=0 turn each feature off)
import v10_brief as T  # noqa: E402  (v10: natural brief, clip focus, entity cap; SDG_V10=0 turns it off)
import v11_prompt as P11  # noqa: E402  (v11: per-clip hesitation suggestion; SDG_FILLER_SAMPLING=0 turns it off)
import v11_consistency as C11  # noqa: E402  (v11: consistency checks after the gates; SDG_CONSISTENCY=0 turns them off)

from sdg.cards import ScenarioBank, ScenarioChecker  # noqa: E402
from sdg.config import ConfigManager  # noqa: E402
from sdg.entities import APPROXIMATE_SLOT_TYPES, DigitReader, EntityCatalog, EntityRequestError, _MONEY_WORDS, _hindi_words, _parse_hindi_number  # noqa: E402
from sdg import spoken_numbers as SN  # noqa: E402
from sdg.loanwords import LoanwordLexicon  # noqa: E402
from sdg.models import (  # noqa: E402
    COMPARATORS_BY_TYPE, LIST_SLOT_ORDER, LIST_SLOT_TYPES, REPAIRABLE_SLOT_TYPES, AnnotatedTranscript, Brief, BriefEntity, EntityContext, LLMRequest,
    ConditionSegment, NegationSegment, ScenarioEntity, SlotPlan, SlotType,
)
from sdg.people import PeopleTagger  # noqa: E402
from sdg.planner import Planner  # noqa: E402
from sdg.plan_check import GROUP_LISTENERS, BriefChecker  # noqa: E402
from sdg.prompts import AGE_BAND_TEXT, MODE_INSTRUCTIONS, PromptRenderer, json_object, loanword_block  # noqa: E402
from sdg.providers import load_provider_factory  # noqa: E402
from sdg import views as V  # noqa: E402
from sdg.validation import _norm as _spoken_key  # noqa: E402
from sdg.views import verbatim_text  # noqa: E402
import code_mix as CM  # noqa: E402  (issue #121: code-mix level per slot)

# Number words for values follow the clip's digit style (1 Nov 2026): the 30% of clips that read digits in English also say their numbers in English.
NUMBER_LANGUAGE = {
    "hindi_names": "Hindi words (पाँच हज़ार रुपये, दो किलो, साढ़े दस बजे, पंद्रह अगस्त, तीसरी)",
    "grouped": "Hindi words (पाँच हज़ार रुपये, दो किलो, साढ़े दस बजे, पंद्रह अगस्त, तीसरी)",
    "english_names": "English words in Devanagari (फाइव थाउज़ेंड रुपीज़, टू केजी, टेन थर्टी, फिफ्टीन्थ ऑगस्ट, थर्ड); लाख and करोड़ stay as they are",
    "english_grouped": "English words in Devanagari (फाइव थाउज़ेंड रुपीज़, टू केजी, टेन थर्टी, फिफ्टीन्थ ऑगस्ट, थर्ड); लाख and करोड़ stay as they are",
}

DIGIT_STYLE_RULE = {
    "hindi_names": "one Hindi digit word each (तीन सात दो)",
    "grouped": "Hindi two-digit groups (सैंतीस उनतीस)",
    "english_names": "one English digit word each (थ्री सेवन टू)",
    "english_grouped": "English two-digit groups (थर्टी सेवन ट्वेंटी नाइन)",
}


# --------------------------------------------------------------------------------------------- prompt
def hard_case_line(plan, polarity: str | None, target_sid: str | None = None, approx_wide: bool = False) -> str:
    line = _hard_case_line(plan, polarity, approx_wide)
    if target_sid and plan.hard_case_type.value in ("self_correction_entity", "condition", "approximate_relative"):
        line += f" Use the fact {target_sid} for it."  # v9: the code chose a fitting value (CODE_VALUES)
    return line


def _hard_case_line(plan, polarity: str | None, approx_wide: bool = False) -> str:
    kind = plan.hard_case_type.value
    if kind == "none":
        return "none. Do not include a repair, a negation, or a condition."
    if kind == "refusal_confirmation":
        if B.act_for(plan.seed) == "refuse":
            return ("refusal. The speaker clearly refuses or declines something the listener proposes or asks, in plain words such as "
                    "नहीं, मना, नहीं चाहिए or रहने दीजिए, and says what they will do instead or why. The refusal is the point of the clip, "
                    "not a side remark. Do not use a negation, repair or condition segment for it.")
        return ("confirmation. The speaker clearly confirms something the listener said or offered, in plain words such as हाँ, ठीक है, "
                "पक्का or बिलकुल, and repeats what is being confirmed with the entity values. The confirmation is the point of the clip. "
                "Do not use a negation, repair or condition segment for it.")
    if kind == "approximate_relative" and approx_wide:  # v9: the card has no amount, time or date (no placeholder entity is added)
        return ("approximate. Choose at least one count or quantity entity and say it approximately: करीब, लगभग or यही कोई right before it "
                "(outside the entity tag; the entity holds the plain number), or के आसपास right after it. Do not use a repair, negation or condition segment.")
    if kind == "approximate_relative":
        return ("approximate or relative. Choose at least one amount, time or date entity and say it approximately or relative to now: "
                "करीब, लगभग or यही कोई right before an amount (outside the entity tag; the entity holds the plain amount), के बाद, से पहले, "
                "के आसपास or तक right after a time (outside the tag), or a date as आज, कल or परसों. Do not use a repair, negation or condition segment.")
    verbs = ("The verb matches the speaker's gender: a woman does not say किए, भेजे, पहुँचाए, or कर दूँगा; "
             "a man does not say की, चाहती, or कर दूँगी.")
    if kind == "negation":
        if polarity == "negated":
            body = ("Put one claim inside one negation segment with polarity negated: the speaker denies it with नहीं or मत "
                    "inside the segment. Do not put a second नहीं on it.")
        else:
            body = ("Put one claim inside one negation segment with polarity affirmed: the speaker states it positively. "
                    "Do not use नहीं or मत inside the segment.")
        return (body + " The claim is one this speaker would make to this listener in this moment, not a stock line from "
                "someone else's mouth. It may be about one of your chosen entities (then set object_slot_id to its slot_id) "
                "or about no entity. " + verbs)
    if kind == "condition":
        types = ", ".join(sorted(t.value for t in F.condition_targets()))
        if polarity == "not_met":
            how = ("The condition is NOT met. Say that the fact did not happen and what follows, in the shape "
                   "'<the fact> नहीं हुआ, इसलिए <result>'. The antecedent holds the entity and a नहीं.")
        else:
            how = "The condition is met, in the shape 'अगर <the fact> ... हो तो <result>' (relation if_then)."
        return ("Put one condition segment in the script. " + how + f" target_slot_id is one of your chosen entities of a "
                f"type that can be compared ({types}); it sits inside the antecedent. " + verbs)
    types = ", ".join(sorted(t.value for t in REPAIRABLE_SLOT_TYPES))
    return ("Put one self-correction on one of your chosen entities, as one repair segment. The entity must be of a type that "
            f"can be corrected ({types}). The reparandum holds a WRONG value of the same type, written the same way (a nearby "
            "number, a swapped digit, another scale) as an entity segment with variant wrong and the same slot_id; then "
            + ("optionally one editing word in edit (for example सॉरी or मतलब); then the correct value in repair. The wrong value "
             if os.environ.get("SDG_EDIT_HINT") != "v6" and not T.on() else  # v10: always the varied list (the two-word hint was copied)
             "optionally one editing word in edit, varied from clip to clip (नहीं, अरे, मतलब, या, मेरा मतलब, सॉरी, or none); then the correct value in repair. The wrong value ")
            + "must differ from the correct one. The wrong value appears only in the reparandum; your plan lists the correct value.")


# Alternate spellings the catalog's number reader rejects although it accepts the canonical one. Found by testing ~100 alternates against
# `_parse_hindi_number` (tuning_reasoning/gates.md); the first five were also seen in live runs. Whole words only.
SPELLING_VARIANTS = {
    "उनचालीस": "उनतालीस", "अट्ठारह": "अठारह", "अठ्ठारह": "अठारह", "बाइस": "बाईस", "तेइस": "तेईस", "पचीस": "पच्चीस", "छब्बिस": "छब्बीस",
    "सताईस": "सत्ताईस", "अठाईस": "अट्ठाईस", "उन्तीस": "उनतीस", "तेंतीस": "तैंतीस", "छतीस": "छत्तीस", "उन्तालीस": "उनतालीस",
    "चवालीस": "चौवालीस", "उंचास": "उनचास", "उनंचास": "उनचास", "चौअन": "चौवन", "पंचानवे": "पचानवे", "पन्द्रह": "पंद्रह",
    # English digit words as the pilot spelled them (1 Nov 2026)
    "अठतीस": "अड़तीस", "अठासी": "अठासी", "अड़तालिस": "अड़तालीस",
    "एइट": "एट", "ऐट": "एट", "सेवेन": "सेवन", "नाईन": "नाइन", "थ्रि": "थ्री", "टु": "टू", "फाईव": "फाइव", "फ़ाईव": "फाइव", "सिक्श": "सिक्स",
}


def canon_surface(text: str) -> str:
    """Spell a coded value the way the catalog's number reader expects: no nukta except in ज़ ड़ ढ़, plus the whole-word variants above.
    Used on coded values only, in the plan and in the entity segments, so they stay equal."""
    t = unicodedata.normalize("NFD", text)
    t = re.sub("(?<![जडढ])़", "", t)  # keep ज़ ड़ ढ़: हज़ार, करोड़, साढ़े are in the reader's own word list
    t = unicodedata.normalize("NFC", t).replace("-", " ")  # वर्ग-फुट: the prompt's unit list uses a hyphen for a space (140 h run)
    t = " ".join(t.split())
    return re.sub(r"\S+", lambda m: SPELLING_VARIANTS.get(m.group(0), m.group(0)), t)


_LEAD_FILLERS = {"अ", "अं", "आ", "उं", "उम", "उम्म", "हम", "हम्म"}


def opening_key(text: str) -> str:
    """The first three words the cap counts (taken from the manual-transcripts gates). 1 Nov 2026: punctuation and nukta folded and leading
    fillers skipped, so "अ, जी मैं" and "जी मैं" are one opening."""
    words = H.tokens(text)
    while words and words[0] in _LEAD_FILLERS:
        words = words[1:]
    return " ".join(words[:3])


def make_reader(catalog, digit_style):
    """slot type + surface -> canonical value string, using the catalog's own readers; raises when the surface is not a readable value.
    An amount is read directly: `_created_canonical` also compares an English gloss, which a bare surface does not have, and it reports the
    failed comparison as 'cannot be read as a number', so calling it with a placeholder gloss rejected every amount (found by the 1 h audit)."""
    def reader(slot_type, surface):
        if slot_type is SlotType.AMOUNT_INR:
            n, rest, info = SN.parse_number([w for w in _hindi_words(surface) if w not in _MONEY_WORDS])
            if rest or info["ordinal"] or n != int(n) or n <= 0:
                raise EntityRequestError(f"amount {surface!r} is not a whole positive number")
            return str(int(n))
        return catalog._created_canonical(slot_type, surface, "x", digit_style).value
    return reader


def build_views(tr: AnnotatedTranscript, slot_rows: list, reader=None) -> dict:
    """The derived views arm A's rows carry, built with the repo's own view code: verbatim_l1, clean_for_mt, tts_input (chunks), tts_spoken (with the
    delivery tags the speech engine gets), entity_spans (character offsets with the canonical value), sentence_ends and sim_text.
    `slot_rows` = [{slot_id, type, value, surface}]. The repo builds these from a GenerationSpec; B+ has no spec, so a minimal stand-in is used.
    For a correction the wrong value's canonical form is read back from its surface with `reader` when one is given."""
    from types import SimpleNamespace

    slots = [SimpleNamespace(slot_id=r["slot_id"], value=SimpleNamespace(type=SlotType(r["type"]), value=r.get("value"), surface=r["surface"])) for r in slot_rows]
    wrong = None
    for seg in tr.iter_segments():
        if seg.kind == "repair":
            ent = next((e for e in seg.reparandum if e.kind == "entity"), None)
            if ent is not None:
                slot = next((x for x in slots if x.slot_id == ent.slot_id), None)
                val = None
                if slot is not None and reader is not None:
                    try:
                        val = reader(slot.value.type, ent.t)
                    except Exception:  # noqa: BLE001
                        val = None
                wrong = SimpleNamespace(value=val if val is not None else ent.t, surface=ent.t)
                wrong_slot = ent.slot_id
                break
    spec = SimpleNamespace(slots=slots, hard_case=SimpleNamespace(wrong=wrong, target_slot_id=wrong_slot if wrong else None))
    spoken, cleaned = V._events(tr, clean=False), V._events(tr, clean=True)
    verbatim, spans = V._render(spoken, spec, mask=False)
    clean, _ = V._render(cleaned, spec, mask=False)
    sim, _ = V._render(cleaned, spec, mask=True)
    return {"verbatim_l1": verbatim, "clean_for_mt": clean, "tts_input": [c.model_dump(mode="json") for c in V._chunks(spoken)],
            "entity_spans": [x.model_dump(mode="json") for x in spans], "sim_text": sim, "sentence_ends": list(V._sentence_ends(tr)),
            "tts_spoken": V._spoken(spoken)}


def sentence_stub(tr: AnnotatedTranscript) -> list:
    """The PS record's `sentences` list as far as the text stage can fill it: the Hindi text of each sentence. Times and English come later."""
    return [{"hi_text": V.sentence_text(x).strip(), "hi_start": None, "hi_end": None, "en_text": None, "en_alt": []} for x in tr.sentences]


def usage_of(resp) -> dict:
    """Per-call cost and token use as the gateway reported it (cache reads and writes included)."""
    raw = getattr(resp, "raw", None) or {}
    u = raw.get("usage") or {}
    d = u.get("prompt_tokens_details") or {}
    c = u.get("completion_tokens_details") or {}
    reasoning = c.get("reasoning_tokens")
    if reasoning is None:
        reasoning = raw.get("thinking_tokens")
    return {"cost": u.get("cost"), "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": reasoning, "cached_tokens": d.get("cached_tokens"),
            "cache_write_tokens": d.get("cache_write_tokens"), "provider": raw.get("provider"),
            "latency_ms": raw.get("latency_ms")}


def _call_meta(resp) -> dict:
    """Thinking text and token count from a writer reply, kept with the attempt and the accepted transcript."""
    raw = getattr(resp, "raw", None) or {}
    usage = usage_of(resp)
    sampling_omitted = "temperature_sent" in raw and raw.get("temperature_sent") is None
    return {"model": getattr(resp, "model", "") or "", "thinking": raw.get("thinking") or "",
            "thinking_tokens": raw.get("thinking_tokens") if raw.get("thinking_tokens") is not None else usage.get("reasoning_tokens"),
            "usage": usage, "effort": raw.get("effort"), "temperature_sent": raw.get("temperature_sent"),
            "sampling_omitted": sampling_omitted}


def partner_claim(tr, differs) -> str | None:
    """The words of half a's hard part that half b must say the other way: a negation's claim or a condition's if-part."""
    kind = getattr(differs, "value", differs)
    for seg in tr.iter_segments():
        if kind == "negation" and isinstance(seg, NegationSegment):
            return B._inner(seg.segments).strip() or None
        if kind == "condition" and isinstance(seg, ConditionSegment):
            return B._inner(seg.antecedent).strip() or None
    return None


_EN1 = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_EN10 = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def english_number(n: int) -> str:
    """Indian-scale English words: 250000 -> two lakh fifty thousand."""
    if n < 20:
        return _EN1[n]
    if n < 100:
        return _EN10[n // 10] + ("" if n % 10 == 0 else " " + _EN1[n % 10])
    for size, word in ((10_000_000, "crore"), (100_000, "lakh"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            head, rest = divmod(n, size)
            return f"{english_number(head)} {word}" + ("" if rest == 0 else " " + english_number(rest))
    return str(n)


def digits_to_english(text: str) -> str:
    return re.sub(r"\d+", lambda m: english_number(int(m.group(0))) if len(m.group(0)) <= 9 else " ".join(_EN1[int(c)] for c in m.group(0)), text)


def trim_count(surface: str) -> str:
    """A count written with its noun ("दूसरी जमात", "तीन दिन") keeps only the number words (pilot, 1 Nov 2026: a retry)."""
    words = surface.split()
    if len(words) < 2:
        return surface
    try:
        _, rest, _ = SN.parse_number(words)
    except Exception:  # noqa: BLE001
        return surface
    if not rest or len(rest) == len(words):
        return surface
    for w in rest:
        try:
            SN.parse_number([w])
            return surface  # another number word follows: not a plain count plus noun
        except Exception:  # noqa: BLE001
            pass
    return " ".join(words[: len(words) - len(rest)])


def split_entity_tails(obj, surfaces: dict) -> list:
    """An entity segment whose text is its slot surface plus extra words ("दूसरी जमात" for the count दूसरी) is split: the entity keeps the
    surface and the extra words become the next text segment."""
    events: list = []

    def walk(segs):
        if not isinstance(segs, list):
            return
        i = 0
        while i < len(segs):
            x = segs[i]
            if isinstance(x, dict):
                sid, t = x.get("slot_id"), x.get("t")
                surf = surfaces.get(sid)
                if x.get("kind") == "entity" and isinstance(t, str) and surf and t != surf and t.startswith(surf + " "):
                    x["t"] = surf
                    segs.insert(i + 1, {"kind": "text", "t": t[len(surf):].strip()})
                    events.append(f"entity {sid}: extra words after the value moved to text")
                for k in ("segments", "antecedent", "consequent", "reparandum", "repair"):
                    walk(x.get(k))
            i += 1

    for sentence in obj.get("sentences") or []:
        if isinstance(sentence, dict):
            walk(sentence.get("segments"))
    return events


def canon_entities(obj, coded_ids: set) -> list:
    """Canonicalise the text of entity segments whose slot is a coded value, to match the canonical plan surface."""
    events: list = []

    def walk(x):
        if isinstance(x, dict):
            if x.get("kind") == "entity" and x.get("slot_id") in coded_ids and isinstance(x.get("t"), str):
                new = canon_surface(x["t"])
                if new != x["t"]:
                    events.append(f"spelling {x['t']} -> {new}")
                    x["t"] = new
            for y in x.values():
                walk(y)
        elif isinstance(x, list):
            for y in x:
                walk(y)

    walk(obj)
    return events


_BRACKETS = re.compile(r"[()\[\]{}*_]")


def clean_marks(obj) -> list:
    """Hindi punctuation is kept (1 Nov 2026). Code only fixes layout: spacing, "..." -> …, "." or "|" -> ।, doubled marks,
    and drops brackets, * and _. Digits, Latin letters and other symbols are not touched (the gate rejects them)."""
    events: list = []

    def walk(segs):
        for seg in segs or []:
            if not isinstance(seg, dict):
                continue
            if seg.get("kind") == "text" and isinstance(seg.get("t"), str):
                new = P.tidy(_BRACKETS.sub(" ", seg["t"]))
                if new != seg["t"] and new:
                    events.append(f"punctuation layout: {seg['t'][:40]!r} -> {new[:40]!r}")
                    seg["t"] = new
            for key in ("segments", "antecedent", "consequent", "reparandum", "repair"):
                if isinstance(seg.get(key), list):
                    walk(seg[key])

    merge_filler_sentences(obj, events)
    for sentence in obj.get("sentences") or []:
        if isinstance(sentence, dict):
            walk(sentence.get("segments"))
            move_tags_to_breaks(sentence, events)
            end_sentence(sentence, events)
    return events


# words that cannot start a phrase: a tag right before one splits a phrase ("अटक <short pause> गया", "तीन <long pause> दिन")
DEPENDENT_WORDS = set("""को से में पर का की के तक ने है हैं था थी थे हो हूँ हूं गया गई गए दिया दी दिए लिया ली लिए दूँ दूं दें दो
कर करना करनी करने करें करूँ रहा रही रहे सकता सकती सकते सके वाला वाली वाले जाएगा जाएगी जाएँगे होगा होगी होंगे चाहिए दिन जी लगेगा
लगेंगे लगी लगा मिलेगा मिलेगी मिला मिली ही भी तो""".split())


def move_tags_to_breaks(sentence: dict, events: list) -> None:
    """A delivery tag followed by a dependent word or a punctuation mark is moved to the next break (comma, semicolon, colon or the end of
    the sentence) in the following text, so a pause or sigh never splits a phrase (pilot, 1 Nov 2026: about a third of tags did)."""
    segs = sentence.get("segments")
    if not isinstance(segs, list):
        return
    k = 0
    while k < len(segs) - 1:
        seg, nxt = segs[k], segs[k + 1]
        if isinstance(seg, dict) and seg.get("kind") == "delivery" and isinstance(nxt, dict) and nxt.get("kind") == "text" \
                and isinstance(nxt.get("t"), str):
            text = nxt["t"].lstrip()
            first = text.split()[0].strip("।?!,;:—…\"'") if text.split() else ""
            if text[:1] in "।?!,;:" or first in DEPENDENT_WORDS:
                m = re.search(r"[,;:।?!]", text)
                if m:
                    head, tail = text[: m.end()], text[m.end():].strip()
                    new = [{"kind": "text", "t": head}, seg] + ([{"kind": "text", "t": tail}] if tail else [])
                else:
                    new = [{"kind": "text", "t": text}, seg]
                segs[k:k + 2] = new
                events.append(f"tag {seg.get('tag')} moved to the next break")
                k += 2
                continue
        k += 1


def merge_filler_sentences(obj, events: list) -> None:
    """A sentence made only of fillers and tags ("अ।") is moved to the start of the next sentence (or the end of the previous one):
    the pilot showed a lone filler written as its own sentence, which the sentence-end repair then turned into "अ।"."""
    sents = obj.get("sentences")
    if not isinstance(sents, list):
        return
    i = 0
    while i < len(sents):
        segs = sents[i].get("segments") if isinstance(sents[i], dict) else None
        if isinstance(segs, list) and segs and len(sents) > 1:
            def spoken_words(x):
                return x.get("kind") == "text" and isinstance(x.get("t"), str) and any(ch.isalpha() for ch in x["t"])
            if all(isinstance(x, dict) and x.get("kind") in ("disfluency", "delivery", "text") and not spoken_words(x) for x in segs):
                keep = [x for x in segs if x.get("kind") != "text"]
                if i + 1 < len(sents) and isinstance(sents[i + 1], dict) and isinstance(sents[i + 1].get("segments"), list):
                    sents[i + 1]["segments"] = keep + sents[i + 1]["segments"]
                elif i > 0 and isinstance(sents[i - 1], dict) and isinstance(sents[i - 1].get("segments"), list):
                    prev = sents[i - 1]["segments"]
                    prev[len(prev):] = keep
                events.append("filler-only sentence merged into its neighbour")
                del sents[i]
                continue
        i += 1


def end_sentence(sentence: dict, events: list) -> None:
    """A sentence whose last spoken words lack an end mark (। ? ! …, before any closing quote) gets ।; a trailing , ; : or — becomes ।."""
    segs = sentence.get("segments")
    if not isinstance(segs, list) or not segs:
        return
    last = next((x for x in reversed(segs) if isinstance(x, dict) and x.get("kind") != "delivery"), None)
    if last is None:
        return
    if last.get("kind") == "text" and isinstance(last.get("t"), str):
        t = last["t"].rstrip()
        body, quotes = t.rstrip(P.CLOSE_QUOTES), t[len(t.rstrip(P.CLOSE_QUOTES)):]
        fixed = re.sub(r"[,;:—\-]+$", "", body).rstrip()
        if not fixed.endswith(P.END_MARKS):
            fixed += "।"
        fixed += quotes
        if fixed != t:
            events.append(f"sentence end: {t[-20:]!r} -> {fixed[-20:]!r}")
            last["t"] = fixed
    elif last.get("kind") in ("entity", "disfluency"):
        segs.insert(segs.index(last) + 1, {"kind": "text", "t": "।"})
        events.append("sentence end: added । after the last segment")


def _fold_script_punct(obj) -> None:
    """Swap punctuation Luna uses for the marks the spoken-text gate already allows. No words are added."""
    def walk(node) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            if isinstance(node.get("t"), str):
                text = node["t"]
                text = text.replace(";", ",").replace("؛", ",").replace("۔", "।").replace("؟", "?").replace("。", "।")
                text = text.replace("【", "").replace("】", "")
                node["t"] = text
            for value in node.values():
                if isinstance(value, (list, dict)):
                    walk(value)
    walk(obj.get("sentences") or [])


def _unwrap_refusal(obj) -> None:
    """A refusal or confirmation is plain speech. Keep the words inside a repair, negation, or condition."""
    def flatten(node):
        if isinstance(node, list):
            out = []
            for item in node:
                out.extend(flatten(item))
            return out
        if not isinstance(node, dict):
            return []
        kind = node.get("kind")
        if kind == "repair":
            parts = list(node.get("reparandum") or [])
            edit = node.get("edit")
            if isinstance(edit, str) and edit.strip() and edit.strip() != "-":
                parts.append({"kind": "text", "t": edit.strip()})
            parts += list(node.get("repair") or [])
            return [piece for seg in parts for piece in flatten(seg)]
        if kind == "negation":
            return [piece for seg in (node.get("segments") or []) for piece in flatten(seg)]
        if kind == "condition":
            parts = list(node.get("antecedent") or []) + list(node.get("consequent") or [])
            return [piece for seg in parts for piece in flatten(seg)]
        return [node]

    for sentence in obj.get("sentences") or []:
        segs = sentence.get("segments") if isinstance(sentence, dict) else None
        if isinstance(segs, list):
            sentence["segments"] = [piece for seg in segs for piece in flatten(seg)]


def _affirm_plain_negation(obj) -> None:
    """The plan's affirmed half was tagged negated, and the claim has no negator. The words decide."""
    def leaves(segs) -> str:
        bits = []
        for seg in segs or []:
            if not isinstance(seg, dict):
                continue
            if seg.get("t"):
                bits.append(str(seg["t"]))
            for key in ("segments", "antecedent", "consequent", "reparandum", "repair"):
                if isinstance(seg.get(key), list):
                    bits.append(leaves(seg[key]))
        return " ".join(bits)

    def walk(segs) -> None:
        for seg in segs or []:
            if not isinstance(seg, dict):
                continue
            if seg.get("kind") == "negation" and seg.get("polarity") == "negated":
                if not re.search(r"नहीं|नही|मत", leaves(seg.get("segments"))):
                    seg["polarity"] = "affirmed"
            for key in ("segments", "antecedent", "consequent"):
                if isinstance(seg.get(key), list):
                    walk(seg[key])

    for sentence in obj.get("sentences") or []:
        if isinstance(sentence, dict):
            walk(sentence.get("segments"))


def _tag_spoken_surfaces(obj, slots) -> None:
    """If the required words are already in the sentence, mark that span and drop a shorter tag of the same slot."""
    for sentence in obj.get("sentences") or []:
        segs = sentence.get("segments") if isinstance(sentence, dict) else None
        if not isinstance(segs, list):
            continue
        for slot in slots:
            surface = slot.value.surface
            key = _spoken_key(surface)
            if not key:
                continue
            already = False
            for seg in segs:
                if seg.get("kind") == "entity" and seg.get("slot_id") == slot.slot_id and seg.get("variant", "correct") == "correct":
                    if _spoken_key(seg.get("t") or "") == key:
                        already = True
                        break
            if already:
                continue
            placed = False
            for index, seg in enumerate(list(segs)):
                if seg.get("kind") != "text" or surface not in (seg.get("t") or ""):
                    continue
                raw = seg["t"]
                at = raw.find(surface)
                before, after = raw[:at], raw[at + len(surface):]
                replacement = []
                if before.strip():
                    replacement.append({"kind": "text", "t": before})
                replacement.append({"kind": "entity", "slot_id": slot.slot_id, "t": surface, "variant": "correct"})
                if after.strip():
                    replacement.append({"kind": "text", "t": after})
                segs[index:index + 1] = replacement
                placed = True
                break
            if placed:
                segs[:] = [seg for seg in segs if not (
                    seg.get("kind") == "entity" and seg.get("slot_id") == slot.slot_id
                    and seg.get("variant", "correct") == "correct" and _spoken_key(seg.get("t") or "") != key)]
                continue
            for index, seg in enumerate(segs):
                if seg.get("kind") != "entity" or seg.get("slot_id") != slot.slot_id or seg.get("variant", "correct") != "correct":
                    continue
                prev = segs[index - 1].get("t") or "" if index and segs[index - 1].get("kind") == "text" else ""
                nxt = segs[index + 1].get("t") or "" if index + 1 < len(segs) and segs[index + 1].get("kind") == "text" else ""
                window = _spoken_key(f"{prev} {seg.get('t') or ''} {nxt}")
                if key not in window:
                    continue
                at = window.find(key)
                before, after = window[:at].strip(), window[at + len(key):].strip()
                replacement = []
                if before:
                    replacement.append({"kind": "text", "t": before})
                replacement.append({"kind": "entity", "slot_id": slot.slot_id, "t": surface, "variant": "correct"})
                if after:
                    replacement.append({"kind": "text", "t": after})
                start = index - 1 if prev else index
                end = index + 2 if nxt else index + 1
                segs[start:end] = replacement
                break


def fix_negation_targets(obj) -> list:
    """A negation whose object_slot_id is not an entity inside its claim gets object_slot_id null (pilot: a schema retry)."""
    events: list = []

    def ids(segs):
        out = set()
        for x in segs or []:
            if isinstance(x, dict):
                if x.get("kind") == "entity" and x.get("slot_id"):
                    out.add(x["slot_id"])
                for k in ("segments", "antecedent", "consequent", "reparandum", "repair"):
                    if isinstance(x.get(k), list):
                        out |= ids(x[k])
        return out

    def walk(segs):
        for x in segs or []:
            if not isinstance(x, dict):
                continue
            if x.get("kind") == "negation" and x.get("object_slot_id") and x["object_slot_id"] not in ids(x.get("segments")):
                events.append(f"negation object_slot_id {x['object_slot_id']} not in its claim: set to null")
                x["object_slot_id"] = None
            for k in ("segments", "antecedent", "consequent"):
                if isinstance(x.get(k), list):
                    walk(x[k])

    for sentence in obj.get("sentences") or []:
        if isinstance(sentence, dict):
            walk(sentence.get("segments"))
    return events


def drop_empty_text(obj) -> list:
    """A text segment with an empty string fails the schema (min length 1); dropping it loses nothing."""
    events: list = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in list(x.items()):
                if isinstance(v, list):
                    kept = [i for i in v if not (isinstance(i, dict) and i.get("kind") == "text" and not str(i.get("t", "")).strip())]
                    if len(kept) != len(v):
                        events.append("empty text segment dropped")
                        x[k] = kept
                walk(x[k])
        elif isinstance(x, list):
            for y in x:
                walk(y)

    walk(obj)
    return events


def normalize(obj, known_ids: set) -> list:
    """Repair two formatting slips in code instead of spending a retry: a negation segment written with a flat "t", and a slot id
    shortened from its full type name (count_1 for count_or_ordinal_1) when exactly one known id fits. Every repair is logged."""
    events: list = []

    def walk(x):
        if isinstance(x, dict):
            if x.get("kind") == "negation" and "segments" not in x and isinstance(x.get("t"), str):
                x["segments"] = [{"kind": "text", "t": x.pop("t")}]
                if x.get("object_slot_id"):
                    x["object_slot_id"] = None
                events.append("negation: flat t wrapped into segments")
            for k in ("slot_id", "object_slot_id", "target_slot_id"):
                v = x.get(k)
                if isinstance(v, str) and v not in known_ids and v.strip().lower() != v:  # PIN_1 (pilot 3)
                    x[k] = v = v.strip().lower()
                    events.append(f"slot id lower-cased: {v}")
                if isinstance(v, str) and v not in known_ids:
                    m = re.fullmatch(r"(.+)_(\d+)", v)
                    if m:
                        cands = [i for i in known_ids if i.endswith("_" + m.group(2)) and i[: -len(m.group(2)) - 1].startswith(m.group(1))]
                        if len(cands) == 1:
                            x[k] = cands[0]
                            events.append(f"slot id {v} -> {cands[0]}")
            for y in list(x.values()):
                walk(y)
        elif isinstance(x, list):
            for y in x:
                walk(y)

    walk(obj)
    return events


# --------------------------------------------------------------------------------------------- run
class Run:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.loaded = ConfigManager(a.config_dir).load()
        self.bank = ScenarioBank(a.bank, self.loaded.pipeline.scenario_set_version,
                                 ScenarioChecker([d.name for d in self.loaded.domains.domains]))
        self.bank.load()
        self.tagger = PeopleTagger.from_directory(a.resources)
        self.catalog = EntityCatalog.from_directory(a.resources)
        self.lexicon = LoanwordLexicon.from_directory(a.resources)
        self.checker = BriefChecker(self.tagger, self.catalog.supports, self.catalog)
        self.providers = load_provider_factory(a.provider)(self.loaded)
        self.llm = self.providers.llm
        self.prompts = Path(a.config_dir) / "prompts"
        self.renderer = PromptRenderer(self.prompts)
        self.template = self.loaded.pipeline.prompts["writer"]
        if not T.on() and self.template.startswith(("writer_single_v10", "writer_single_v11", "writer_single_v12")) and (self.prompts / "writer_single_v8.md").is_file():
            self.template = "writer_single_v8.md"  # SDG_V10=0: the v9 behaviour with its own template, for an A/B on the same config
        self.legacy_md = self.template.startswith(("writer_single_v13", "writer_single_v14"))
        self.code_mix = self.template in {"writer_single_v15.md", "writer_single_v17.md"}
        self.md = self.legacy_md or self.code_mix
        self.grammar_analyzer = GN.GrammarAnalyzer(Path(os.environ.get("SDG_GRAMMAR_MODEL_DIR",
            str(Path(__file__).resolve().parents[3] / "nlp_models/stanza_hi")))) if self.template == "writer_single_v17.md" else None
        self.entity_selection = {}
        self.entity_selection_sha = None
        if selection_path := getattr(a, "entity_selection", None):
            if self.template not in {"writer_single_v12.md", "writer_single_v15.md", "writer_single_v17.md"} or not (
                F.on("CODE_VALUES") and F.on("NO_PLACEHOLDER") and T.on()
            ):
                raise SystemExit("--entity-selection requires writer v12, v15, or v17 with the v9/v10 code-value and hard-case defaults")
            raw = selection_path.read_bytes()
            self.entity_selection = self.load_entity_selection(raw, self.bank.cards)
            self.entity_selection_sha = hashlib.sha256(raw).hexdigest()
        self.reattempts = a.max_reattempts if a.max_reattempts is not None else self.loaded.pipeline.validation.max_attempts - 1
        self.template_sha = self.renderer.hash_of(self.template)
        self.run_dir = Path(a.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.openings: Counter = Counter()
        self.stop = threading.Event()
        self.hours = 0.0  # accepted target hours, this run and earlier ones (resume)
        self.export = Path(a.export_dir).expanduser() if getattr(a, "export_dir", None) else None
        if self.export:
            for sub in ("prompts", "responses", "transcripts"):
                (self.export / sub).mkdir(parents=True, exist_ok=True)
        self.menu_maps: dict[str, dict] = {}
        self.similarity = None
        if a.similarity == "granite":
            from similarity_record import SimilarityRecorder
            self.similarity = SimilarityRecorder(self.loaded.pipeline.similarity.model)
            print(f"similarity: Granite, mode {self.loaded.pipeline.similarity.mode}, cosine >= {self.loaded.pipeline.similarity.threshold_script} "
                  f"and >= {self.loaded.pipeline.similarity.min_shared_4grams} shared masked 4-word runs", flush=True)  # first three words of accepted clips in this run (cap: --opening-cap)
        self.menu = self.catalog.menu()
        self.loan = loanword_block(self.lexicon)
        self.wps = self.loaded.pipeline.budget.words_per_second
        self.tol = self.loaded.pipeline.validation.word_count_tolerance
        self.tol_over = self.loaded.pipeline.validation.word_count_tolerance_over
        self.max_words = int(B.MAX_PLANNED_SECONDS * self.wps)  # 58 s of speech: 150 words at 2.6 words per second
        self.s = self.loaded.pipeline.llm["writer"]
        self.temp = a.temperature if a.temperature is not None else self.s.temperature
        # v9 (3 Nov 2026 audit)
        self.vocab = F.person_vocabulary(self.bank.cards, self.tagger)
        self.picker = F.ValuePicker(self.catalog)
        self.notes: dict[str, list] = defaultdict(list)  # slot_id -> v9 decisions (downgrades, genders, dropped entities), written with the row
        print("v9 switches: " + ", ".join(f"{k}={'on' if v else 'off'}" for k, v in F.switch_state().items()), flush=True)
        print(f"v10: {'on' if T.on() else 'off'} (SDG_V10), writer template {self.template}", flush=True)

    def note(self, slot_id: str, text: str) -> None:
        with self.lock:
            if text not in self.notes[slot_id]:
                self.notes[slot_id].append(text)

    # -- files
    def append(self, name: str, row: dict) -> None:
        with self.lock, open(self.run_dir / name, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    # -- context builder (S1): no model decision in here
    def roles(self, card, plan, used: Counter, rng: random.Random):
        speakers = list(self.tagger.roles_for(card, plan.profile.gender, plan.profile.age_band))
        g = plan.profile.gender.value
        # pilot, 1 Nov 2026: a male voice was given "schoolteacher ... so she could see the box" and spoke to her husband.
        # Prefer roles whose description does not use the other gender's pronouns; avoid a spouse listener that implies the other gender.
        wrong = {"female": {"he", "him", "his", "himself"}, "male": {"she", "her", "hers", "herself"}}.get(g, set())
        desc = {p.role: set(re.findall(r"[a-z]+", (p.description or "").lower())) for p in card.people}
        prose = {}
        if F.on("PROSE_GENDER"):  # v9: a neutral role whose gender the scenario prose states (narrow rules, see v9_features.prose_gender)
            prose = {t.role: F.prose_gender(card, t.role, self.vocab) for t in self.tagger.tag(card) if t.gender.value == "neutral"}
            prose = {r: v for r, v in prose.items() if v}
        fitting = [r for r in speakers if not (desc.get(r, set()) & wrong) and not (r in prose and prose[r][0] != g)]
        speakers = fitting or speakers
        speaker = min(speakers, key=lambda r: (used["s:" + r], speakers.index(r)))
        spouse_clash = {"male": ("husband",), "female": ("wife",)}.get(g, ())
        others = [p.role for p in card.people if p.role != speaker]
        others = [r for r in others if not r.lower().endswith(spouse_clash)] or others or ["public"]
        listener = min(others, key=lambda r: (used["l:" + r], others.index(r)))
        tag = next((t.gender.value for t in self.tagger.tag(card) if t.role == listener), None)
        if listener in GROUP_LISTENERS:
            lg = "group"
        elif tag in ("female", "male"):
            lg = tag
        elif listener in prose:
            lg = prose[listener][0]
            self.note(plan.slot_id, f"listener gender {lg} from the scenario prose ({prose[listener][2]}): {prose[listener][1][:160]}")
        elif F.on("LISTENER_UNSPECIFIED"):
            lg = "unspecified"  # v9: no random gender the card may contradict (food_dining-030-17 was sent a woman for a 'he')
            self.note(plan.slot_id, f"listener {listener}: gender not fixed by the card")
        else:
            lg = rng.choice(["female", "male"])
        if speaker in prose:
            self.note(plan.slot_id, f"speaker {speaker}: prose gender {prose[speaker][0]}"
                      + ("" if prose[speaker][0] == g else " CONFLICTS with the slot (no other role fits)"))
        used["s:" + speaker] += 1
        used["l:" + listener] += 1
        return speaker, listener, lg

    CODE_TYPES = {SlotType.PHONE_NUMBER, SlotType.OTP_CODE, SlotType.PIN_CODE, SlotType.REFERENCE_ID}

    def fresh_digits(self, card, plan) -> str:
        """Random digits for this slot (seeded), offered for any phone, OTP, PIN or reference number. The pilot (1 Nov 2026) showed the
        model's own codes repeat (9876543210, 1234567890, 372519 in several clips)."""
        if not {e.type for e in card.entities} & self.CODE_TYPES:
            return ""
        rng = random.Random(f"{plan.seed}|digits")
        d = lambda n: "".join(str(rng.randrange(10)) for _ in range(n))  # noqa: E731
        need = {e.type for e in card.entities} & self.CODE_TYPES
        codes = []
        if SlotType.PHONE_NUMBER in need:  # two, for stories with two numbers (140 h run: the model invented a second one)
            codes.append(("phone", str(rng.choice((6, 7, 8, 9))) + d(9)))
            codes.append(("second phone", str(rng.choice((6, 7, 8, 9))) + d(9)))
        if need & {SlotType.OTP_CODE, SlotType.REFERENCE_ID}:
            codes.append(("six digits", d(6)))
        if SlotType.PIN_CODE in need or SlotType.OTP_CODE in need:
            codes.append(("four digits", d(4)))
        if SlotType.REFERENCE_ID in need:
            codes.append(("ten digits", d(10)))
        # spelled by code in this clip's digit style, so the model copies the words instead of converting (pilot: grouped retries)
        spoken = "; ".join(f"{name}: {DigitReader.read(digits, plan.digit_style)}" for name, digits in codes)
        return f"Ready codes in this clip's digit style (copy one exactly for any phone, OTP, PIN or reference): {spoken}.\n"

    MENU_PER_TYPE = 10  # catalog entries shown per list type and clip (1 Nov 2026: was every entry, about 17,700 characters a prompt)

    def menu_for(self, card, plan=None) -> str:  # noqa: C901
        """A small rotating sample of the catalog for the list types this card describes, with short ids (C1, C2, ...).
        The sample is fixed by the slot's seed (a retry sees the same menu) and differs from slot to slot, so the whole catalog gets used.
        Person names are balanced female/male. The ids are mapped back to catalog entries in check_plan."""
        if F.on("NO_MENU"):  # v9: 5 of 70 entities came from the menu (prompt_tune8); list entities are created by the model
            return ""
        if not self.a.trim_menu or plan is None:
            return self.menu
        want = {e.type for e in card.entities}
        lines, mapping, n = [], {}, 0
        for slot_type in LIST_SLOT_ORDER:
            if slot_type not in want:
                continue
            entries = list(self.catalog.entries(slot_type))
            rng = random.Random(f"{plan.seed}|menu|{slot_type.value}")
            if slot_type is SlotType.PERSON_NAME:
                fem = [e for e in entries if getattr(e, "gender", None) == "female"]
                mal = [e for e in entries if getattr(e, "gender", None) == "male"]
                k = self.MENU_PER_TYPE // 2
                pick = rng.sample(fem, min(k, len(fem))) + rng.sample(mal, min(k, len(mal)))
            else:
                pick = rng.sample(entries, min(self.MENU_PER_TYPE, len(entries)))
            lines.append(slot_type.value)
            for e in pick:
                n += 1
                mapping[f"C{n}"] = (slot_type, e.roman)
                lines.append(f"C{n} | {e.dev}")
        with self.lock:
            self.menu_maps[plan.slot_id] = mapping
        return "\n".join(lines)

    def entity_list(self, card) -> str:
        rows = []
        for i, e in enumerate(card.entities, 1):
            line = f"E{i} [{e.type.value}] {e.description}"
            res = self.catalog.supports(e.type, e.description)
            if not getattr(res, "supported", True):
                line += (f"  (catalog_note: cannot be produced as a whole - {getattr(res, 'reason', 'not supported')}; use it only "
                         "with a value_label naming one value the catalog can make, otherwise skip it)")
            rows.append(line)
        return "\n".join(rows)

    def fields(self, card, plan, roles, fixed, anchor, siblings, avoid, facts=None, focus=None) -> dict[str, str]:
        speaker, listener, lg = roles
        band = self.loaded.pipeline.disfluency_per_band[plan.duration_band]
        pol = B.polarity_for(plan.hard_case_type.value, plan.pair_half)
        lo, hi = plan.entity_count_range
        if fixed is not None:
            need = "Entities: already chosen for this clip (see below). Put only goal and moment in the plan and set entities to []."
            fixed_block = ("Entities for this clip (already chosen; use each surface exactly, tag each occurrence with its slot_id):\n"
                           + json.dumps(fixed["rows"], ensure_ascii=False) + "\n")
        elif facts:  # v9 CODE_VALUES: the values were chosen by code
            a, b = facts["list_range"]
            fixed_block = ('Facts for this clip, chosen in advance (say every one, with exactly the words in "say", as an entity segment with its '
                           'slot_id; "means" is only for you):\n' + json.dumps(facts["rows"], ensure_ascii=False) + "\n")
            if b == 0:
                need = ("Entities: the facts below are all the entities of this clip; set plan.entities to [] and add no other number, amount, "
                        "date, time, code or named thing.")
            else:
                need = (f"Entities: the facts below are already chosen; do not list them in plan.entities. Also choose {a} to {b} of the other "
                        "entities (names, places, organisations, things ...) from the numbered list, each in plan.entities with its ref, created_surface "
                        "and created_value. Add no other number, amount, date, time or code.")
        else:
            need = (f"Entities needed: {lo} to {hi} distinct entities, each listed in plan.entities with its ref "
                    f"(a reply without plan.entities is rejected).")
            fixed_block = ""
        anchor_block = ""
        if anchor:
            anchor_block = ("The other half of this pair follows. Keep its sentences and its entities; change only what the "
                            "hard-case line asks for.\n" + anchor + "\n")
        return {
            "scenario": card.scenario,
            "people": json.dumps([{"role": p.role, "description": p.description} for p in card.people], ensure_ascii=False),
            "entity_list": self.entity_list(card), "catalog": self.menu_for(card, plan),
            "catalog_block": ("" if F.on("NO_MENU") else "Menu (id | words):\n" + self.menu_for(card, plan) + "\n"),
            "speaker_role": speaker, "listener_role": listener,
            "listener_gender": {"female": "a woman", "male": "a man", "group": "a group",
                                "unspecified": "gender not fixed: if the scenario says he or she for this person, follow it; otherwise use no "
                                               "verb or adjective ending that shows the listener's gender"}[lg],
            "mode": plan.mode.value, "mode_instruction": self.mode_instruction(plan.mode.value),
            "gender": plan.profile.gender.value, "age_band": AGE_BAND_TEXT[plan.profile.age_band],
            "speech_register": plan.profile.speech_register.value,
            "word_target": str(max(1, round(plan.target_s * self.wps * 0.95))),  # 5% under: the pilot ran about 5% long
            "entity_need": need, "fresh_digits": "" if facts else self.fresh_digits(card, plan), "digit_style": plan.digit_style.value,
            "digit_style_rule": DIGIT_STYLE_RULE[plan.digit_style.value],
            "number_language": NUMBER_LANGUAGE["hindi_names" if (F.on("AGE_NUMBER_LANG") and plan.profile.age_band.value == "age_51_plus") else plan.digit_style.value],
            "hard_case": hard_case_line(plan, pol, (facts or {}).get("target_sid"),
                                        plan.hard_case_type.value == "approximate_relative" and F.on("NO_PLACEHOLDER")
                                        and not ({e.type for e in card.entities} & APPROXIMATE_SLOT_TYPES)), "fixed_block": fixed_block, "anchor_block": anchor_block,
            "position": plan.position.value if plan.position else "unspecified",
            "delivery_line": "Delivery tags and pauses: use between %d and %d \"delivery\" or \"pause\" segments in this clip." % B.delivery_budget(max(1, round(plan.target_s * self.wps))),
            "disfluency_min": str(band.min_count), "disfluency_count": str(band.max_count),
            "disfluency_types": ", ".join(t.value for t in band.allowed),
            "siblings_block": siblings, "avoid_block": avoid, "loanword_block": self.loan,
            "code_mix_level": CM.label_for(CM.level_for(plan.slot_id, plan.profile.speech_register.value)),
            **self.v10_fields(card, plan, roles, fixed, facts, focus),
        }

    def mode_instruction(self, mode: str) -> str:
        """v17 permits natural conversational openers without changing earlier prompts."""
        if self.template != "writer_single_v17.md":
            return MODE_INSTRUCTIONS[mode]
        return {
            "straight": "Speak directly about the matter; a natural conversational opener is allowed.",
            "already_talking": "Start as if the conversation is already going, with wording natural to this exchange.",
            "question": "Open with a question about this situation; a natural address or opener may precede it.",
            "complaint": "Speak about what went wrong, with an opening natural to this person and listener.",
            "short_hello": "A short hello is allowed, then go to the matter.",
            "announcement": "Address the group in a way natural to this situation.",
            "voice_note": "Speak as a voice note, with an opening natural to this person and listener.",
        }[mode]

    def value_options(self, card, plan, n: int = 3) -> dict[int, list[str]]:
        """v11 VALUE_OPTIONS: up to n example spoken values per value-type entity (not dictated codes), drawn by the same picker from n seeds.
        They are only starting points; the writer's own value is read back by the catalog exactly like any created value."""
        if not F.on("VALUE_OPTIONS") or F.on("CODE_VALUES"):
            return {}
        out: dict[int, list[str]] = {}
        for j in range(n):
            try:
                world = self.picker.world(card, plan.model_copy(update={"seed": f"{plan.seed}|opt{j}"}))
            except Exception:  # noqa: BLE001 - examples are optional
                continue
            for i, (ent, _m) in world.items():
                if card.entities[i].type in self.picker.CODE_TYPES:
                    continue
                lst = out.setdefault(i + 1, [])
                # v11: with its English gloss where the gloss names the number (created_value must; 'a date' does not)
                gl = ent.created_value or ""
                shown = f"{ent.created_surface} = {gl}" if gl and not gl.startswith(("a ", "the ")) else ent.created_surface
                if ent.created_surface and shown not in lst:
                    lst.append(shown)
        return out

    def v10_fields(self, card, plan, roles, fixed, facts, focus) -> dict[str, str]:
        """Fields of the v10 template (computed always, so the template renders with SDG_V10=0 too; only the behaviour switches)."""
        wt = max(1, round(plan.target_s * self.wps * 0.95))
        lo_w, hi_w = T.gate_window(max(1, round(plan.target_s * self.wps)), self.tol, self.tol_over, self.max_words)
        n_sent = max(1, round(wt / 10))
        lo, hi = plan.entity_count_range
        entity_list = "under ## Entities" if self.md else "in plan.entities"
        empty_entities = "write none under ## Entities" if self.md else "set plan.entities to []"
        fact_mark = "an entity mark {slot_id|words}" if self.md else "an entity segment with this slot_id"
        if self.legacy_md:
            ents = self._md_entities(card, plan, fixed, facts)
        elif fixed is not None:
            ents = ("Entities: already chosen for this clip (listed below with the other half); " + empty_entities + ".")
        elif facts:
            a, b = facts["list_range"]
            if facts["rows"]:
                ents = (f"Facts (chosen in advance; say each with exactly these words, as {fact_mark}; "
                        "add no other number, amount, date, time or code):\n"
                        + "\n".join(f'- {r["slot_id"]}: "{r["say"]}" ({r["what"]}; means {r["means"]})' for r in facts["rows"]))
            else:
                ents = "Facts: none are needed for this clip. Add no number, amount, date, time or code."
            if b == 0:
                ents += "\n" + empty_entities[0].upper() + empty_entities[1:] + "."
            elif a == 0:
                ents += (f"\nIf they fit what this person is saying, you may name up to {b} of these. "
                         f"List each {entity_list} with its ref, created_surface and created_value "
                         "(person_name also person_gender). "
                         + (f"If none fit, {empty_entities}." if self.md else "If none fit, use [].")
                         + "\n" + T.choosable_entities(card, facts))
            else:
                ents += (f"\nAlso name {a} to {b} of these, each {entity_list} with its ref, created_surface and created_value"
                         " (person_name also person_gender):\n" + T.choosable_entities(card, facts))
        else:
            ents = (f"Choose {lo} to {hi} entities from this list, each {entity_list} with its ref, created_surface and created_value"
                    " (person_name also person_gender); one value per entity:\n"
                    + T.choosable_entities(card, None, self.value_options(card, plan)) + "\n" + T.VALUE_RULES
                    + self.fresh_digits(card, plan))
        kind = plan.hard_case_type.value
        pos = ""
        if kind != "none" and plan.position:
            pos = {"early": "Put the hard part in the first third of the clip.\n", "mid": "Put the hard part in the middle of the clip.\n",
                   "late": "Put the hard part in the last third of the clip.\n"}.get(plan.position.value, "")
        tags = "%d to %d" % B.delivery_budget(max(1, round(plan.target_s * self.wps)))
        return {
            "brief": T.brief(card, plan, roles, focus, age_band_text=AGE_BAND_TEXT[plan.profile.age_band],
                             mode_instruction=self.mode_instruction(plan.mode.value)),
            "word_window": f"{lo_w} to {hi_w}", "sentence_hint": f"{n_sent} sentence" + ("" if n_sent == 1 else "s"),
            "v10_entities": ents, "v10_position": pos, "v10_tags": tags,
            "v11_fillers": P11.filler_line(plan.seed, [t.value for t in self.loaded.pipeline.disfluency_per_band[plan.duration_band].allowed],
                                           self.loaded.pipeline.disfluency_per_band[plan.duration_band].max_count, plan.profile.speech_register.value),
            "v10_fixed": ("Entities for this clip (already chosen; use each surface exactly, tag each occurrence with its slot_id):\n"
                          + json.dumps(fixed["rows"], ensure_ascii=False) + "\n") if fixed is not None else "",
        }

    def _md_entities(self, card, plan, fixed, facts) -> str:
        """v13 wording of the entity block: no counts, and the markdown reply's own names for where things go."""
        if fixed is not None:
            return "Entities: already chosen for this clip (listed below with the other half); write none under ## Entities."
        if facts:
            ents = ("Facts (chosen in advance; use the ones the story needs, each with exactly these words, as an entity mark {slot_id|words}; "
                    "add no other number, amount, date, time or code):\n"
                    + "\n".join(f'- {r["slot_id"]}: "{r["say"]}" ({r["what"]}; means {r["means"]})' for r in facts["rows"]))
            if facts["list_range"][1] == 0:
                return ents + "\nUnder ## Entities write none (the facts are all the entities of this clip)."
            return (ents + "\nYou may also pick or create some of these if the story needs them (none is required), each under ## Entities"
                    " (person_name also its gender):\n" + T.choosable_entities(card, facts))
        return ("Pick the entities the story needs from this list (at least one), each under ## Entities (person_name also its gender); "
                "one value per entity:\n" + T.choosable_entities(card, None, self.value_options(card, plan)) + "\n" + T.VALUE_RULES
                + self.fresh_digits(card, plan))

    @staticmethod
    def consistency_entities(card, rows, facts, plan_json) -> list[dict]:
        """v11: slot rows with the card description ('what') and meaning of each value, for v11_consistency.run.
        Facts carry their own; the model's own entities are matched to their ref in plan.entities by type order."""
        by_sid = {r["slot_id"]: r for r in (facts or {}).get("rows", [])}
        own: dict = {}
        for item in (plan_json or {}).get("entities") or []:
            m = re.fullmatch(r"E(\d+)", str(item.get("ref", "")).strip()) if isinstance(item, dict) else None
            if m and 1 <= int(m.group(1)) <= len(card.entities):
                e = card.entities[int(m.group(1)) - 1]
                own.setdefault(e.type.value, []).append(e.description)
        out = []
        counters: dict = {}
        for r in rows:
            f = by_sid.get(r["slot_id"])
            if f:
                out.append({**r, "what": f.get("what", ""), "means": f.get("means", "")})
                continue
            k = counters[r["type"]] = counters.get(r["type"], 0) + 1
            descs = own.get(r["type"], [])
            out.append({**r, "what": descs[k - 1] if k <= len(descs) else "", "means": ""})
        return out

    # -- plan check (S3)
    def check_plan(self, card, plan, roles, plan_json, fixed, facts=None):
        """Returns (issues, slots, entities, brief). slots = catalog slots with ids."""
        issues: list[str] = []
        if fixed is not None:
            return [], fixed["slots"], fixed["entities"], fixed["brief"]
        items = plan_json.get("entities")
        if facts:  # v9 CODE_VALUES: the model lists only list-type entities; a value entity it adds is dropped (the facts are the values)
            if plan.entity_count_range[0] == 0 and not isinstance(items, list):
                return ["plan.entities must be a list (use [] when there are no chosen entities)"], None, None, None
            items = items if isinstance(items, list) else []
            keep = []
            for item in items:
                m = re.fullmatch(r"E(\d+)", str(item.get("ref", "")).strip()) if isinstance(item, dict) else None
                if m and 1 <= int(m.group(1)) <= len(card.entities) and card.entities[int(m.group(1)) - 1].type not in LIST_SLOT_TYPES:
                    self.note(plan.slot_id, f"plan entity {m.group(0)} ({card.entities[int(m.group(1)) - 1].type.value}) dropped: values are code facts")
                    continue
                keep.append(item)
            items = keep
        elif not isinstance(items, list) or not items:
            if self.md:
                return ["## Entities must list every entity you speak, e.g. E2 | C3 or E5 | spoken words | English gloss"], None, None, None
            return ['plan.entities is missing: the plan must list every entity you speak, e.g. "entities": [{"ref": "E2", "catalog_id": "C3"}, '
                    '{"ref": "E5", "created_surface": "...", "created_value": "..."}]'], None, None, None
        entities: list[BriefEntity] = list(facts["entities"]) if facts else []
        for i, item in enumerate(items):
            m = re.fullmatch(r"E(\d+)", str(item.get("ref", "")).strip()) if isinstance(item, dict) else None
            if not m or not 1 <= int(m.group(1)) <= len(card.entities):
                issues.append(f"entity {i + 1}: ref must be one of E1..E{len(card.entities)}")
                continue
            ref = card.entities[int(m.group(1)) - 1]
            clean = lambda k: (str(item[k]).strip() or None) if item.get(k) not in (None, "") else None  # noqa: E731
            given = str(item.get("catalog_id") or "").strip()
            menu = self.menu_maps.get(plan.slot_id, {})
            if given.upper() in menu:  # a short menu id (C7) -> the catalog entry it stands for
                item["catalog_id"] = menu[given.upper()][1]
            elif given:  # the entry's English name instead of its id (pilot: 'bus stand' matched two places): use the one on this menu
                hit = [roman for _, roman in menu.values() if roman.lower() == given.lower()]
                if len(hit) == 1:
                    item["catalog_id"] = hit[0]
            if isinstance(item.get("created_value"), str) and re.search(r"\d", item["created_value"]):
                item["created_value"] = digits_to_english(item["created_value"])  # "15 August" -> "fifteen August" (140 h run)
            if isinstance(item.get("created_value"), str):
                gloss = " ".join(re.sub(r"[^A-Za-z '\-]", " ", item["created_value"]).split())[:80].strip(" '-")
                if gloss:
                    item["created_value"] = gloss
            if isinstance(item.get("created_surface"), str):
                surface = re.sub(r"[०-९।]", "", item["created_surface"])
                surface = " ".join(re.sub(r"[^\u0900-\u097F \-]", "", surface).split())
                if surface:
                    item["created_surface"] = surface
            if ref.type not in LIST_SLOT_TYPES and item.get("created_surface"):
                item["created_surface"] = canon_surface(str(item["created_surface"]))
                if ref.type is SlotType.COUNT_OR_ORDINAL:
                    item["created_surface"] = trim_count(item["created_surface"])
            try:
                entities.append(BriefEntity(type=ref.type, source=ref.description, value_label=clean("value_label"),
                                            person_gender=clean("person_gender"), catalog_id=clean("catalog_id"),
                                            created_surface=clean("created_surface"), created_value=clean("created_value")))
            except ValueError as exc:
                issues.append(f"entity {i + 1} ({m.group(0)}): {str(exc).splitlines()[0][:160]}")
        if issues:
            return issues, None, None, None
        kind = plan.hard_case_type.value
        target = None
        if kind == "self_correction_entity":
            target = next((e.type for e in entities if e.type in REPAIRABLE_SLOT_TYPES), None)
        elif kind == "condition":
            target = next((e.type for e in entities if e.type in F.condition_targets()), None)
        elif kind == "approximate_relative":
            source = facts["entities"] if facts and plan.entity_count_range[0] == 0 else card.entities
            allowed = F.approx_targets({e.type for e in source}) if F.on("NO_PLACEHOLDER") else APPROXIMATE_SLOT_TYPES
            target = next((e.type for e in entities if e.type in allowed), None)
            if target is None:
                issues.append("hard_case: choose at least one " + ", ".join(sorted(t.value for t in allowed)) + " entity to say approximately")
                return issues, None, None, None
        speaker, listener, lg = roles
        brief = Brief(speaker_role=speaker, listener_role=listener, moment="x", goal="x", entities=tuple(entities),
                      hard_case_target=target, listener_gender=lg if lg in ("female", "male", "group") else None)
        for issue in self.checker.check(brief, plan, card):
            if self.legacy_md and issue.code == "entity_count":
                continue  # v13: the writer is not held to an entity count; which values it voices is a separate question
            if issue.code == "hard_case_target":
                allowed = REPAIRABLE_SLOT_TYPES if kind == "self_correction_entity" else set(F.condition_targets())
                issues.append("hard_case: choose at least one entity of a type that can take this hard case: "
                              + ", ".join(sorted(t.value for t in allowed)))
            elif issue.code in ("speaker_role", "speaker_gender", "speaker_age", "listener_role", "listener_gender", "no_values"):
                continue  # roles are set by code; value_label is read by nothing downstream, so a weekday in it is not a defect
            else:
                issues.append(f"{issue.code}: {issue.detail}")
        if issues:
            return issues, None, None, None
        try:
            slots = self.catalog.build_slots(tuple(entities), plan.digit_style, plan.seed, EntityContext(domain=plan.domain))
        except Exception as exc:  # noqa: BLE001 - EntityError and friends are plan problems
            return [f"entity_build: {str(exc)[:240]}"], None, None, None
        return [], slots, entities, brief

    # -- one slot, with reattempts
    @staticmethod
    def card_for_slot(card, plan):
        """An approximate_relative slot on a card with no amount, time or date gets one extra entity the writer fills itself (1 Nov 2026, owner decision).
        The new entity is a value type, so the writer writes its spoken words and code reads them back like any created value."""
        if plan.hard_case_type.value != "approximate_relative" or {e.type for e in card.entities} & APPROXIMATE_SLOT_TYPES:
            return card
        if F.on("NO_PLACEHOLDER"):  # v9: no made-up entity; fit_plan widened the target to a count/quantity or changed the hard case
            return card
        note = "added for this clip because the card names no amount, time or date; use at least one of these three, with a value that fits the story"
        extra = (ScenarioEntity(type=SlotType.AMOUNT_INR, description=f"an amount of money that belongs in this story ({note})"),
                 ScenarioEntity(type=SlotType.TIME, description=f"a time of day that matters in this story ({note})"),
                 ScenarioEntity(type=SlotType.DATE, description=f"a day that matters in this story, such as today, tomorrow or a date ({note})"))
        return card.model_copy(update={"entities": (*card.entities, *extra)})

    @staticmethod
    def load_entity_selection(raw, cards):
        """Read per-focus lists of eligible numeric card refs, retaining their original indices."""
        def invalid(detail):
            return SystemExit(f"invalid --entity-selection: {detail}")

        try:
            profiles = json.loads(raw)
        except (UnicodeError, ValueError) as exc:
            raise invalid(str(exc)) from exc
        if not isinstance(profiles, dict) or not profiles:
            raise invalid("expected a nonempty object of scenario IDs")
        by_id = {card.scenario_id: card for card in cards}
        for scenario_id, focuses in profiles.items():
            card = by_id.get(scenario_id)
            if card is None or not isinstance(focuses, dict) or "" not in focuses:
                raise invalid(f"{scenario_id}: expected a known scenario and a default (empty-string) focus")
            for focus, refs in focuses.items():
                if focus and focus not in card.tensions:
                    raise invalid(f"{scenario_id}: unknown focus {focus!r}")
                if not isinstance(refs, list) or any(
                    type(ref) is not int or not 1 <= ref <= len(card.entities)
                    or card.entities[ref - 1].type not in F.ValuePicker.VALUE_TYPES for ref in refs
                ):
                    raise invalid(f"{scenario_id}: {focus!r} must list one-based numeric entity refs")
                focuses[focus] = frozenset(ref - 1 for ref in refs)
        return profiles

    def facts_for(self, card, plan, prefer=None, eligible=None):
        """v9 CODE_VALUES: the code-chosen value facts of this slot (None when off, for a pair's half b, or when the card has no value).
        v10: `prefer` ranks values that belong to the clip's focus first."""
        if not F.on("CODE_VALUES"):
            return None
        facts = self.picker.pick(card, plan, prefer or None, word_target=max(1, round(plan.target_s * self.wps * 0.95)),
                                 eligible=eligible)
        if not facts["entities"] and eligible is None:
            return None
        self.note(plan.slot_id, "facts: " + ("; ".join(f"{r['slot_id']}={r['say']}" for r in facts["rows"]) or "none"))
        return facts

    def fit_plan(self, card, plan, eligible=None):
        """v9 NO_PLACEHOLDER / COND_NO_CODE: a single slot whose hard case has no fitting entity on the card gets another hard case.
        v10: the entity count range is capped at about one entity per 14 words of the clip."""
        plan = self._fit_hard(card, plan, eligible)
        band = self.loaded.pipeline.entities_per_band.get(plan.duration_band)
        if band and plan.entity_count_range[0] > band[0]:
            # A slot planned before the floor was lowered keeps the old minimum. The current config is the floor.
            plan = plan.model_copy(update={"entity_count_range": (band[0], plan.entity_count_range[1])})
        if T.on():
            wt = max(1, round(plan.target_s * self.wps * 0.95))
            new = T.capped_range(tuple(plan.entity_count_range), wt)
            if eligible is not None:
                new = (0, new[1])
            if new != tuple(plan.entity_count_range):
                self.note(plan.slot_id, f"v10 entity cap: {tuple(plan.entity_count_range)} -> {new} for {wt} words")
                plan = plan.model_copy(update={"entity_count_range": new})
        return plan

    def _fit_hard(self, card, plan, eligible=None):
        if not F.on("NO_PLACEHOLDER"):
            return plan
        if eligible is None:
            types = {e.type for e in card.entities if getattr(self.catalog.supports(e.type, e.description), "supported", True)}
        else:
            if F.target_types(plan.hard_case_type.value, set()) is None:
                return plan
            # A supported type can still fail to produce a usable value for this seed.
            available = self.picker.world(card, plan, eligible) if eligible else {}
            types = {card.entities[i].type for i in available}
        new, note = F.fit_hard_case(card, plan, types)
        if note:
            self.note(plan.slot_id, "hard case: " + note)
            self.append("v9_downgrades.jsonl", {"slot_id": plan.slot_id, "from": plan.hard_case_type.value, "to": new.hard_case_type.value, "note": note})
        return new

    def _parse_reply(self, text: str):
        """Read a writer reply. A Check-section mismatch is not a rejection: the clip still goes through the other gates."""
        if not self.md:
            return json_object(text)
        strict = self.template == "writer_single_v17.md"
        try:
            return MD.md_object(text, strict_contract=strict)
        except Exception:
            if not strict:
                raise
            return MD.md_object(text, strict_contract=False, recover_marks=True)

    def _entity_refs(self, card, facts, plan_json, entities):
        """E-numbers lined up with the brief entities that were built into slots. None when the lists do not match."""
        if not entities:
            return None
        fact_n = len((facts or {}).get("entities") or [])
        refs: list = [None] * fact_n
        for item in (plan_json or {}).get("entities") or []:
            if not isinstance(item, dict):
                continue
            matched = re.fullmatch(r"E(\d+)", str(item.get("ref", "")).strip())
            if not matched or not 1 <= int(matched.group(1)) <= len(card.entities):
                continue
            described = card.entities[int(matched.group(1)) - 1]
            if facts and described.type not in LIST_SLOT_TYPES:
                continue
            refs.append(f"E{int(matched.group(1))}")
        return refs if len(refs) == len(entities) else None

    def _bind_slot_marks(self, card, facts, plan_json, entities, slots, obj) -> None:
        """Point clip marks at the slot id the catalog assigned. E6, a bare type name, or the matching spoken words."""
        known = {slot.slot_id: slot for slot in slots}
        aliases: dict[str, str] = {}
        refs = self._entity_refs(card, facts, plan_json, entities)
        if refs is not None:
            seen: dict = {}
            counters: dict = {}

            def fold(text) -> str:
                return " ".join((text or "").lower().split())

            for ent, ref in zip(entities, refs):
                key = (ent.type, fold(ent.source), fold(ent.value_label), fold(ent.catalog_id), fold(ent.created_surface))
                if key in seen:
                    sid = seen[key]
                else:
                    counters[ent.type] = counters.get(ent.type, 0) + 1
                    sid = f"{ent.type.value}_{counters[ent.type]}"
                    seen[key] = sid
                if ref and sid in known:
                    aliases[ref] = sid
                    aliases[ref.lower()] = sid
        by_type: dict[str, list[str]] = {}
        by_surface: dict[str, list[str]] = {}
        for slot in slots:
            by_type.setdefault(slot.value.type.value, []).append(slot.slot_id)
            by_surface.setdefault(_spoken_key(slot.value.surface), []).append(slot.slot_id)

        def resolve(slot_id: str, spoken: str) -> str:
            if not slot_id or slot_id in known or slot_id == "-":
                return slot_id
            hit = aliases.get(slot_id) or aliases.get(slot_id.upper()) or aliases.get(slot_id.lower())
            if hit in known:
                return hit
            surfaces = by_surface.get(_spoken_key(spoken), [])
            if spoken and len(surfaces) == 1:
                return surfaces[0]
            stem = re.sub(r"_\d+$", "", slot_id)
            typed = []
            for typ, ids in by_type.items():
                if len(ids) != 1:
                    continue
                if typ == stem or typ.startswith(stem + "_") or (len(stem) >= 4 and stem.startswith(typ)):
                    typed.append(ids[0])
            if len(set(typed)) == 1:
                return typed[0]
            return slot_id

        def walk(node) -> None:
            if isinstance(node, list):
                for item in node:
                    walk(item)
            elif isinstance(node, dict):
                kind = node.get("kind")
                if kind == "entity" and isinstance(node.get("slot_id"), str):
                    node["slot_id"] = resolve(node["slot_id"], str(node.get("t") or ""))
                elif kind == "negation" and isinstance(node.get("object_slot_id"), str):
                    node["object_slot_id"] = resolve(node["object_slot_id"], "")
                elif kind == "condition" and isinstance(node.get("target_slot_id"), str):
                    node["target_slot_id"] = resolve(node["target_slot_id"], "")
                for value in node.values():
                    if isinstance(value, (list, dict)):
                        walk(value)

        walk(obj.get("sentences") or [])

    def _tidy_marks(self, obj) -> None:
        """Keep every spoken word. Move a hesitation off the front of an entity, separate two sounds, and close a sentence."""
        end = "।?!…"
        for sentence in obj.get("sentences") or []:
            segs = sentence.get("segments")
            if not isinstance(segs, list):
                continue
            i = 0
            while i < len(segs) - 1:
                left, right = segs[i], segs[i + 1]
                if not isinstance(left, dict) or not isinstance(right, dict):
                    i += 1
                    continue
                if left.get("kind") == "disfluency" and right.get("kind") == "entity":
                    segs[i], segs[i + 1] = right, left
                    i += 2
                    continue
                if left.get("kind") == "delivery" and right.get("kind") == "delivery":
                    split = next((j for j in range(i + 2, len(segs)) if isinstance(segs[j], dict) and segs[j].get("kind") == "text"), None)
                    if split is not None:
                        segs.insert(i + 1, segs.pop(split))
                        i += 2
                        continue
                i += 1
            last = ""

            def leaves(nodes) -> None:
                nonlocal last
                for node in nodes or []:
                    if not isinstance(node, dict):
                        continue
                    if node.get("kind") in ("text", "entity", "disfluency") and str(node.get("t") or "").strip():
                        last = str(node["t"])
                    for key in ("segments", "antecedent", "consequent", "reparandum", "repair"):
                        if isinstance(node.get(key), list):
                            leaves(node[key])

            leaves(segs)
            if last and not last.rstrip("\"'“”‘’").endswith(tuple(end)):
                segs.append({"kind": "text", "t": "।"})

    def grade_reply(self, card, plan, roles, fixed, facts, text: str) -> dict:
        """Parse one stored or live reply and run every gate except the markdown Check contract."""
        issues: list[str] = []
        slots = entities = brief = tr = plan_json = None
        norm_events: list = []
        checks: list[dict] = []
        try:
            obj = self._parse_reply(text)
        except Exception as exc:  # noqa: BLE001
            obj = None
            kind = "markdown reply" if self.md else "JSON object"
            issues.append(f"parse: the reply was not a valid {kind} ({str(exc)[:120]})")
        if obj is not None:
            if plan.hard_case_type.value == "refusal_confirmation":
                _unwrap_refusal(obj)
            if plan.hard_case_type.value == "negation" and plan.pair_half == "b":
                _affirm_plain_negation(obj)
            _fold_script_punct(obj)
            plan_json = obj.pop("plan", None) or {}
            i3, slots, entities, brief = self.check_plan(card, plan, roles, plan_json, fixed, facts)
            issues += i3
            if self.a.normalize:
                norm_events = drop_empty_text(obj)
                if self.template != "writer_single_v17.md":
                    norm_events += clean_marks(obj)
            if slots is not None and self.legacy_md:
                norm_events += MD.demote_unknown_entities(obj, {sl.slot_id for sl in slots})
            if slots is not None and self.a.normalize and self.template != "writer_single_v17.md":
                norm_events += normalize(obj, {sl.slot_id for sl in slots})
                norm_events += canon_entities(obj, {sl.slot_id for sl in slots if sl.value.type not in LIST_SLOT_TYPES})
                norm_events += split_entity_tails(obj, {sl.slot_id: sl.value.surface for sl in slots})
            obj["speaker_gender_used"] = plan.profile.gender.value
            obj["mode_used"] = plan.mode.value
            for extra in [k for k in obj if k not in ("sentences", "speaker_gender_used", "mode_used")]:
                obj.pop(extra, None)
            if slots is not None:
                self._bind_slot_marks(card, facts, plan_json, entities, slots, obj)
                if self.template == "writer_single_v17.md":
                    norm_events += MD.demote_unknown_entities(obj, {sl.slot_id for sl in slots})
                _tag_spoken_surfaces(obj, slots)
                self._tidy_marks(obj)
            norm_events += fix_negation_targets(obj)
            try:
                tr = AnnotatedTranscript.model_validate(obj)
            except Exception as exc:  # noqa: BLE001
                issues.append("schema: " + " | ".join(l.strip() for l in str(exc).splitlines() if l.strip())[:700])
            if tr is not None and slots is None and (self.legacy_md or self.template == "writer_single_v17.md"):
                wc = B.word_count_issue(verbatim_text(tr), max(1, round(plan.target_s * self.wps)), self.tol, self.tol_over, self.max_words)
                if wc:
                    issues.append("word_count: " + wc)
            if tr is not None and slots is not None:
                rows = [{"slot_id": s.slot_id, "type": s.value.type.value, "surface": s.value.surface} for s in slots]
                unused: list[str] = []
                if self.legacy_md and fixed is None:
                    said = " ".join(verbatim_text(tr).split())
                    tagged = {g.slot_id for g in tr.iter_segments() if getattr(g, "kind", "") == "entity"}
                    used_rows = [r for r in rows if r["slot_id"] in tagged or " ".join(r["surface"].split()) in said]
                    unused = [r["slot_id"] for r in rows if r not in used_rows]
                    if not used_rows:
                        issues.append("no_values: the clip uses none of the given facts or entities; use at least one, exactly as given")
                    rows = used_rows
                    slots = [x for x in slots if x.slot_id in {r["slot_id"] for r in used_rows}] or slots
                band = self.loaded.pipeline.disfluency_per_band[plan.duration_band]
                checks = B.run_checks(tr, rows, max(1, round(plan.target_s * self.wps)), self.tol,
                                      plan.hard_case_type.value, plan.pair_half,
                                      band={"min_count": band.min_count, "max_count": band.max_count, "allowed": [t.value for t in band.allowed],
                                            "strict_count": self.template == "writer_single_v17.md"},
                                      speaker_gender=plan.profile.gender.value, reader=make_reader(self.catalog, plan.digit_style),
                                      act=B.act_for(plan.seed) if plan.hard_case_type.value == "refusal_confirmation" else None, tolerance_over=self.tol_over,
                                      max_words=self.max_words,
                                      listener_gender=roles[2], general_contract=self.template == "writer_single_v17.md",
                                      grammar_analyzer=self.grammar_analyzer)
                if self.legacy_md:
                    for c in checks:
                        if c["name"] == "disfluency_budget" and c["status"] == "fail" and "not in the budget" not in c["detail"]:
                            c["status"] = "flag"
                    if unused:
                        checks.append({"name": "optional_fact_unused", "status": "flag", "detail": "given facts not used: " + ", ".join(unused)})
                cons = self.consistency_checks(tr, card, rows, facts, plan_json)
                checks += cons
                if self.code_mix:
                    lvl = CM.level_for(plan.slot_id, plan.profile.speech_register.value)
                    checks.append({"name": "code_mix", "status": "flag" if self.template == "writer_single_v17.md" else "pass", "detail": f"{CM.CODE_MIX_VERSION} level={lvl} "
                                   f"english_share={CM.english_share(verbatim_text(tr), self.lexicon):.3f}"})
                issues += [f"{c['name']}: {c['detail'] or 'failed'}" for c in checks if c["status"] == "fail"]
                claim = (fixed or {}).get("partner_claim")
                if self.template != "writer_single_v17.md" and claim and H.norm(claim) in H.norm(verbatim_text(tr)):
                    issues.append(f'hard_case: this half still says the other half\'s claim "{claim}"; say that claim the other way instead')
        sim_info = None
        if not issues and tr is not None and slots is not None:
            issues, sim_info, near_text = self.sameness(plan, tr, slots, fixed)
            if near_text and sim_info is not None:
                sim_info = {**sim_info, "_near_text": near_text}
        return {
            "issues": issues, "slots": slots, "entities": entities, "brief": brief, "tr": tr,
            "plan_json": plan_json, "checks": checks, "norm_events": norm_events, "sim_info": sim_info,
        }

    def write_slot(self, card, plan, roles, fixed, anchor, siblings, eligible=None, focus=None):
        card = self.card_for_slot(card, plan)
        if eligible is None:
            focus = T.focus(card, plan, roles) if T.on() else None
        if focus:
            self.note(plan.slot_id, f"v10 focus: {focus}")
        prefer = T.fact_preference(card, focus, max(1, round(plan.target_s * self.wps * 0.95))) if T.on() else None
        facts = self.facts_for(card, plan, prefer, eligible) if fixed is None else None
        attempts, avoid, last = [], "", ""
        for n in range(1, self.reattempts + 2):
            f = self.fields(card, plan, roles, fixed, anchor, siblings, avoid, facts, focus)
            prompt, _ = self.renderer.render(self.template, **f)
            t0 = time.time()
            resp = self.llm.complete(LLMRequest(role="writer", prompt=prompt, temperature=self.temp,
                                                max_output_tokens=self.s.max_output_tokens, seed=f"{plan.seed}:attempt-{n}"))
            dt = time.time() - t0
            call_meta = _call_meta(resp)
            if self.export:
                (self.export / "prompts" / f"{plan.slot_id}__attempt{n}.txt").write_text(prompt, encoding="utf-8")
                (self.export / "responses" / f"{plan.slot_id}__attempt{n}.txt").write_text(resp.text or "", encoding="utf-8")
                if call_meta["thinking"]:
                    (self.export / "responses" / f"{plan.slot_id}__attempt{n}.thinking.txt").write_text(call_meta["thinking"], encoding="utf-8")
            graded = self.grade_reply(card, plan, roles, fixed, facts, resp.text or "")
            issues = graded["issues"]
            slots, entities, brief = graded["slots"], graded["entities"], graded["brief"]
            tr, plan_json = graded["tr"], graded["plan_json"]
            norm_events, checks, sim_info = graded["norm_events"], graded["checks"], graded["sim_info"]
            self.append("attempts.jsonl", {"slot_id": plan.slot_id, "attempt": n, "ok": not issues, "issues": issues,
                                          "latency_s": round(dt, 1), "reply_chars": len(resp.text), "reply": resp.text,
                                          "normalized": norm_events, "temperature": self.temp, "usage": usage_of(resp),
                                          "model": call_meta["model"], "thinking": call_meta["thinking"],
                                          "thinking_tokens": call_meta["thinking_tokens"],
                                          **({"self_score": (plan_json or {}).get("self_score")} if self.code_mix else {}),
                                          "flags": [c["detail"] for c in checks if c["status"] == "flag"],
                                          "v10": {"draft_ratio": T.draft_ratio((plan_json or {}).get("draft"), verbatim_text(tr)) if tr is not None else None}})
            last = resp.text
            if issues and sim_info and sim_info.get("_near_text"):
                last = last + "\n\nThe accepted transcript yours was too close to (entities masked); do not reuse its sentences or opening:\n" + sim_info["_near_text"][:800]
            if sim_info:
                sim_info.pop("_near_text", None)
            # v9 fix (3 Nov 2026 audit): this returned ok whenever sim_info was set, so a Granite-blocked attempt was accepted, and with
            # --similarity off (sim_info None) nothing was ever accepted. Accept exactly when no gate, opening or similarity issue is left.
            if not issues and tr is not None and slots is not None:
                return {"ok": True, "attempt": n, "tr": tr, "slots": slots, "entities": entities, "brief": brief,
                        "plan_json": plan_json, "checks": checks, "prompt": prompt, "observed_issues": [], "similarity": sim_info,
                        **call_meta}
            if self.a.observe and tr is not None and slots is not None:  # gate audit: keep it, record what the gates would have said
                return {"ok": True, "attempt": n, "tr": tr, "slots": slots, "entities": entities, "brief": brief,
                        "plan_json": plan_json, "checks": checks, "prompt": prompt, "observed_issues": issues,
                        **call_meta}
            avoid = ("Your previous attempt was rejected. Fix every reason below; keep every entity surface exact:\n"
                     + "\n".join(f"- {i}" for i in issues) + "\nYour previous reply (rewrite it, do not repeat its mistakes):\n" + last[:6000])
        return {"ok": False, "attempt": self.reattempts + 1, "reasons": issues}

    def consistency_checks(self, tr, card, rows, facts, plan_json):
        if self.template == "writer_single_v17.md":
            return []  # covered by explicit manual_review; no sample-specific tense/unit regex gates
        return C11.run(verbatim_text(tr), self.consistency_entities(card, rows, facts, plan_json))

    # -- sameness: opening cap, then Granite similarity (enforce: cosine >= threshold AND >= k shared masked 4-word runs)
    def sameness(self, plan, tr, slots, fixed):
        issues, info, near = [], None, ""
        key = opening_key(verbatim_text(tr))
        check_opening = self.template != "writer_single_v17.md" and fixed is None and self.a.opening_cap
        with self.lock:
            if check_opening and self.openings[key] >= self.a.opening_cap:
                return [f"opening: '{key}' already starts {self.openings[key]} clips of this run; begin with different words"], None, ""
        if self.similarity is not None:
            rows = [{"slot_id": x.slot_id, "type": x.value.type.value, "surface": x.value.surface, "value": x.value.value} for x in slots]
            text = build_views(tr, rows, make_reader(self.catalog, plan.digit_style))["sim_text"]
            s = self.loaded.pipeline.similarity
            blocked, info, near = self.similarity.check_and_add(plan.slot_id, plan.domain, plan.variant_group_id, text,
                                                                 s.threshold_script, s.min_shared_4grams, s.mode == "enforce")
            if blocked:
                return [f"similarity: too close to accepted transcript {info['blocked_by']} (Granite cosine {info['blocked_cos']}, "
                        f"{info['blocked_shared_4grams']} shared 4-word runs); write it with different sentences, a different opening and a different angle on the story"], info, near
        if check_opening:
            with self.lock:
                self.openings[key] += 1
        return issues, info, ""

    def guarded_card(self, card, plans):
        """A scenario that raises (a call that failed after all network retries) is logged and left for --resume; nothing of it is marked
        rejected. A 402 (out of credit) stops the whole run."""
        if self.stop.is_set():
            return
        try:
            self.run_card(card, plans)
        except Exception as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {str(exc)[:300]}"
            self.append("errors.jsonl", {"scenario_id": card.scenario_id, "error": msg, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
            print(f"error in {card.scenario_id}: {msg}", flush=True)
            if "402" in msg or "credit" in msg.lower() or "Insufficient" in msg:
                self.stop.set()
                print("stop: out of credit; add credit and run again with --resume", flush=True)

    def selection_focus(self, card, plan, roles, profiles):
        focus = T.focus(card, plan, roles)
        eligible = profiles.get(focus, profiles[""])
        kind = plan.hard_case_type.value
        if F.target_types(kind, set()) is None:
            return focus, eligible

        # Preserve a value-dependent hard case on another real angle of the same story if possible.
        options = [angle for angle in card.tensions if angle != focus and profiles.get(angle)]
        random.Random(f"{plan.seed}|selection-focus").shuffle(options)
        for angle in (focus, *options):
            candidates = profiles.get(angle, profiles[""])
            if candidates:
                types = {card.entities[i].type for i in self.picker.world(card, plan, candidates)}
                if types & F.target_types(kind, types):
                    return angle, candidates
        return focus, eligible

    # -- one scenario: slots in pipeline order, pairs kept whole
    def run_card(self, card, plans):
        rng = random.Random(card.scenario_id)
        used: Counter = Counter()
        plain = [p for p in plans if not (p.pair_differs_in == "self_correction" and p.pair_half == "a")]
        twisted = [p for p in plans if p.pair_differs_in == "self_correction" and p.pair_half == "a"]
        first: dict[str, dict] = {}
        pending: set = set()
        outcomes: list[tuple] = []
        sib: list[str] = []
        for plan in plain + twisted:
            if plan.slot_id in self.done:  # resume: written by an earlier run, do not pay for it again
                continue
            profiles = self.entity_selection.get(card.scenario_id) if plan.pair_half is None else None
            if profiles is None:
                plan = self.fit_plan(card, plan)
            partner = first.get(plan.variant_group_id) if plan.variant_group_id else None
            if self.stop.is_set() and partner is None:  # --stop-after-hours reached: start no new clip (a pair's second half still runs)
                break
            if partner is not None and not partner["res"]["ok"]:
                self.finish_slot(card, partner["plan"], partner["res"], partner["roles"])
                self.finish_slot(card, plan, {"ok": False, "attempt": 0, "reasons": ["its minimal-pair partner was lost"]}, None)
                pending.discard(plan.variant_group_id)
                continue
            roles = partner["roles"] if partner else self.roles(card, plan, used, rng)
            eligible = None
            focus = None
            if profiles is not None:
                focus, eligible = self.selection_focus(card, plan, roles, profiles)
                plan = self.fit_plan(card, plan, eligible)
                self.note(plan.slot_id, f"entity selection: eligible numeric refs {sorted(i + 1 for i in eligible)}")
            fixed = None
            anchor = None
            if partner:
                r = partner["res"]
                fixed = {"slots": r["slots"], "entities": r["entities"], "brief": r["brief"],
                         "rows": [{"slot_id": x.slot_id, "type": x.value.type.value, "surface": x.value.surface} for x in r["slots"]]}
                anchor = verbatim_text(r["tr"])
                claim = partner_claim(r["tr"], plan.pair_differs_in)
                if claim:
                    fixed["partner_claim"] = claim
                    how = {"negation": "stated positively (no नहीं / मत on it)", "condition": "as a condition that is NOT met"}.get(
                        getattr(plan.pair_differs_in, "value", plan.pair_differs_in), "the other way")
                    anchor += (f'\nIts hard part is: "{claim}". In this clip say that same claim {how}, in the same place; '
                               "do not keep the other half's wording of it.")
            siblings = ""
            if sib:
                siblings = ("Earlier clips from this same scenario (do not repeat their situation, goal or opening):\n"
                            + "\n".join(f"- {x}" for x in sib[-6:]) + "\n")
            res = self.write_slot(card, plan, roles, fixed, anchor, siblings, eligible, focus)
            if plan.variant_group_id and partner is None:
                first[plan.variant_group_id] = {"res": res, "roles": roles, "plan": plan}
            if res["ok"]:
                pj = res["plan_json"]
                sib.append(f"goal: {pj.get('goal', '')} | moment: {pj.get('moment', '')} | opening: "
                           + " ".join(verbatim_text(res["tr"]).split()[:7]))
            # written as soon as possible (1 Nov 2026): a single clip at once, a pair when its second half is done (pairs are kept whole).
            # A half whose partner was already saved or rejected is written on its own, so resume does not pay for the saved half again and then drop this one.
            if not plan.variant_group_id or (partner is None and self._pair_partner_written(plan, plans)):
                self.finish_slot(card, plan, res, roles)
            elif partner is not None:
                both_ok = res["ok"] and partner["res"]["ok"]
                lost = {"ok": False, "attempt": 0, "reasons": ["its minimal-pair partner was lost"]}
                self.finish_slot(card, partner["plan"], partner["res"] if both_ok else (partner["res"] if not partner["res"]["ok"] else lost), partner["roles"])
                self.finish_slot(card, plan, res if both_ok else (res if not res["ok"] else lost), roles)
                pending.discard(plan.variant_group_id)
            else:
                pending.add(plan.variant_group_id)
        for gid in pending:  # a first half whose second half never ran (stopped): leave both for --resume, write nothing
            pass

    def _pair_partner_written(self, plan, plans) -> bool:
        if not plan.variant_group_id:
            return False
        others = [
            other for other in plans
            if other.slot_id != plan.slot_id and other.variant_group_id == plan.variant_group_id
        ]
        if any(other.slot_id in self.done for other in others):
            return True
        # The other half is not in this run, so write this half on its own.
        return not others

    def _slots_from_transcript(self, tr):
        """Entity marks already in a paid reply. Used when that reply is kept without a new call."""
        from types import SimpleNamespace

        slots, seen = [], set()
        for seg in tr.iter_segments():
            if getattr(seg, "kind", "") != "entity" or not getattr(seg, "slot_id", None):
                continue
            if seg.slot_id in seen:
                continue
            seen.add(seg.slot_id)
            type_name = re.sub(r"_\d+$", "", seg.slot_id)
            try:
                slot_type = SlotType(type_name)
            except ValueError:
                continue
            slots.append(SimpleNamespace(
                slot_id=seg.slot_id,
                value=SimpleNamespace(type=slot_type, surface=seg.t, value=seg.t, attributes={}),
            ))
        return slots

    def _res_from_logged(self, plan, row):
        """Turn a reply we already paid for into the structure finish_slot writes. No model call."""
        text = row.get("reply") or ""
        try:
            obj = MD.md_object(text, strict_contract=self.template == "writer_single_v17.md") if self.md else json_object(text)
        except Exception:
            return None
        plan_json = obj.pop("plan", None) or {}
        obj["speaker_gender_used"] = plan.profile.gender.value
        obj["mode_used"] = plan.mode.value
        for extra in [k for k in list(obj) if k not in ("sentences", "speaker_gender_used", "mode_used")]:
            obj.pop(extra, None)
        try:
            tr = AnnotatedTranscript.model_validate(obj)
        except Exception:
            return None
        prompt = ""
        if self.export:
            saved = self.export / "prompts" / f"{plan.slot_id}__attempt{row.get('attempt', 1)}.txt"
            if saved.is_file():
                prompt = saved.read_text(encoding="utf-8")
        return {
            "ok": True, "attempt": row.get("attempt", 1), "tr": tr, "slots": self._slots_from_transcript(tr),
            "plan_json": plan_json, "checks": [{"name": "logged_attempt", "status": "pass",
                                                "detail": "kept the reply already paid for; no new call"}],
            "prompt": prompt, "observed_issues": [], "similarity": None, "model": row.get("model"),
            "thinking": row.get("thinking") or "", "thinking_tokens": row.get("thinking_tokens"),
            "usage": row.get("usage") or {}, "effort": row.get("effort") or os.environ.get("SDG_EFFORT"),
            "sampling_omitted": True, "temperature_sent": None,
        }

    def settle_logged(self, plans, by_id) -> None:
        """On resume, close slots whose call already finished. A new request would spend the same tokens again."""
        path = self.run_dir / "attempts.jsonl"
        if not path.is_file():
            return
        last: dict[str, dict] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            prev = last.get(row["slot_id"])
            if prev is None or int(row.get("attempt") or 0) >= int(prev.get("attempt") or 0):
                last[row["slot_id"]] = row
        by_slot = {p.slot_id: p for p in plans}
        kept = rejected = unparsed = 0
        for slot_id, row in last.items():
            if slot_id in self.done or slot_id not in by_slot:
                continue
            plan = by_slot[slot_id]
            card = by_id[plan.scenario_id]
            if not row.get("ok"):
                # A failed call still has its remaining attempts. Rejecting it here would skip those retries.
                continue
            res = self._res_from_logged(plan, row)
            if res is None:
                self.finish_slot(card, plan, {"ok": False, "attempt": row.get("attempt", 1),
                                              "reasons": ["logged reply could not be saved; not called again"]}, None)
                self.done.add(slot_id)
                unparsed += 1
                continue
            self.finish_slot(card, plan, res, (None, None, plan.profile.gender.value))
            self.done.add(slot_id)
            kept += 1
        if kept or rejected or unparsed:
            print(f"settled logged calls without a new request: {kept} accepted, {rejected} rejected, {unparsed} unparsed", flush=True)

    def finish_slot(self, card, plan, res, roles):
        if plan.slot_id in self.done:  # resume: already written by the earlier run
            return
        if res["ok"]:
            with self.lock:
                self.hours += plan.target_s / 3600
                if getattr(self.a, "stop_after_hours", 0) and self.hours >= getattr(self.a, "stop_after_hours", 0) and not self.stop.is_set():
                    self.stop.set()
                    print(f"stop: {self.hours:.2f} h accepted, reached --stop-after-hours {getattr(self.a, 'stop_after_hours', 0)}; finishing clips in flight", flush=True)
        if not res["ok"]:
            self.append("rejects.jsonl", {"slot_id": plan.slot_id, "scenario_id": plan.scenario_id, "domain": plan.domain,
                                          "attempts": res["attempt"], "reasons": res.get("reasons", [])})
            return
        tr, slots, pj = res["tr"], res["slots"], res["plan_json"]
        slot_rows = [{"slot_id": x.slot_id, "type": x.value.type.value, "surface": x.value.surface, "value": x.value.value} for x in slots]
        views = build_views(tr, slot_rows, make_reader(self.catalog, plan.digit_style))
        spoken = views["verbatim_l1"]
        row = {
            "script_id": plan.slot_id, "synthetic": True, "status": "accept", "arm": "bplus", "domain": plan.domain,
            "scenario_id": plan.scenario_id, "scenario_set_version": self.loaded.pipeline.scenario_set_version,
            "variant_group_id": plan.variant_group_id, "slot": plan.model_dump(mode="json"),
            "spec": {"word_target": max(1, round(plan.target_s * self.wps)),
                     "slots": [{"slot_id": s.slot_id, "value": {"type": s.value.type.value, "surface": s.value.surface,
                                                                 "value": s.value.value}} for s in slots]},
            "script": tr.model_dump(mode="json"), "views": views,
            "provenance": {"writer_model": res.get("model") or "meta/muse-spark-1.3-contributor",
                           "temperature": None if res.get("sampling_omitted") else (res.get("temperature_sent") if res.get("temperature_sent") is not None else self.temp),
                           "temperature_config": self.temp, "effort": res.get("effort"),
                           "prompt_template_sha256": self.template_sha,
                           "attempt": res["attempt"], "config_version": self.loaded.pipeline.config_version,
                           "config_fingerprint": self.loaded.fingerprint, "single_call": True},
            "thinking": res.get("thinking") or "", "thinking_tokens": res.get("thinking_tokens"),
            "usage": res.get("usage") or {},
            "ps_record_stub": {"id": plan.slot_id, "speaker_id": None, "duration": None,
                               "source": {"corpus": "synthetic: single-LLM writer over frozen scenario bank " + self.loaded.pipeline.scenario_set_version,
                                          "source_file": None, "start": None, "end": None, "synthetic": True, "model": None, "voice": None},
                               "sentences": sentence_stub(tr), "hi_words": None, "translation_method": None,
                               "filled_by_later_stages": ["audio", "duration", "source.source_file", "source.start", "source.end", "source.model", "source.voice",
                                                          "sentences[].hi_start/hi_end", "hi_words", "sentences[].en_text", "translation_method"]},
            "tts": {"expected_words": max(1, round(plan.target_s * self.wps))},
            "checks": {"checks": res["checks"]}, "decision": {"status": "accept", "attempt": res["attempt"]},
            "observed_issues": res.get("observed_issues", []),
            "plan": pj,
            "v9": {"switches": F.switch_state(), "notes": self.notes.get(plan.slot_id, []),
                   "roles": {"speaker": roles[0], "listener": roles[1], "listener_gender": roles[2]} if roles else None},
        }
        if res.get("similarity") is not None:
            row["similarity"] = res["similarity"]
        self.append("handoff.jsonl", row)
        if self.export:
            (self.export / "transcripts" / f"{plan.slot_id}.json").write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")
            (self.export / "transcripts" / f"{plan.slot_id}.txt").write_text(spoken + "\n", encoding="utf-8")
            if row.get("thinking"):
                (self.export / "transcripts" / f"{plan.slot_id}.thinking.txt").write_text(row["thinking"] + "\n", encoding="utf-8")
        self.append("viewer_context.jsonl", {
            "id": plan.slot_id,
            "ctx": {"prompt": res["prompt"], "prompt_note": f"the actual prompt sent (attempt {res['attempt']}); template sha {self.template_sha[:12]}",
                    "template_sha256_now": self.template_sha, "template_sha256_in_run": self.template_sha,
                    "scenario": {k: getattr(card, k, None) if k != "source" else None for k in ("scenario_id", "domain", "title", "setting", "scenario")}
                    | {"people": [{"role": p.role, "description": p.description} for p in card.people],
                       "entities": [{"type": e.type.value, "description": e.description} for e in card.entities],
                       "tensions": list(getattr(card, "tensions", ()) or ())},
                    "brief": {"speaker_role": roles[0], "listener_role": roles[1], "moment": pj.get("moment"), "goal": pj.get("goal")},
                    "entity_values": [{"slot": s.slot_id, "type": s.value.type.value, "surface": s.value.surface,
                                       "value": s.value.value, "attributes": dict(s.value.attributes)} for s in slots],
                    "hard_case": {"type": plan.hard_case_type.value, "polarity": B.polarity_for(plan.hard_case_type.value, plan.pair_half)},
                    "digit_style": plan.digit_style.value}})

    def _jsonl(self, name: str) -> list[dict]:
        path = self.run_dir / name
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _role_named(self, card, who: str):
        name = who.split(" (")[0].strip()
        if name.startswith("the "):
            name = name[4:]
        for person in card.people:
            if person.role.replace("_", " ") == name:
                return person.role
        return None

    def _roles_from_prompt(self, card, text: str):
        tail = (text or "").split("@@CACHE@@", 1)[-1]
        speaker = listener = lg = None
        found = re.search(r"^You are the (.+?)(?: \(|:)", tail, re.M)
        if found:
            speaker = self._role_named(card, found.group(1))
        found = re.search(r"^You are talking to .+$", tail, re.M)
        if found:
            line = found.group(0)
            who = re.search(r"^You are talking to the (.+?)(?: \(|:)", line)
            if who:
                listener = self._role_named(card, who.group(1))
            if "gender not fixed" in line:
                lg = "unspecified"
            elif "a group of people" in line:
                lg = "group"
            elif ": a woman" in line:
                lg = "female"
            elif ": a man" in line:
                lg = "male"
        if speaker and listener and lg:
            return speaker, listener, lg
        return None

    def _slots_from_spec(self, row: dict):
        from types import SimpleNamespace
        slots = []
        for spec in row.get("spec", {}).get("slots", []):
            value = spec["value"]
            slots.append(SimpleNamespace(
                slot_id=spec["slot_id"],
                value=SimpleNamespace(type=SlotType(value["type"]), surface=value["surface"], value=value["value"], attributes={}),
            ))
        return slots

    def _saved_prompt(self, slot_id: str, attempt) -> str:
        if not self.export:
            return ""
        path = self.export / "prompts" / f"{slot_id}__attempt{attempt}.txt"
        if path.is_file():
            return path.read_text(encoding="utf-8")
        matches = sorted(
            path for path in (self.export / "prompts").glob(f"{slot_id}__attempt*.txt")
            if not path.name.endswith(".thinking.txt"))
        return matches[-1].read_text(encoding="utf-8") if matches else ""

    def regrade_parse_rejects(self) -> None:
        """Accept stored replies that failed only because the Check section did not match. Other gates still apply. No model call."""
        partner_lost = "its minimal-pair partner was lost"
        by_card: dict[str, list] = defaultdict(list)
        cards = {card.scenario_id: card for card in self.bank.cards}
        accepted = {row["script_id"]: row for row in self._jsonl("handoff.jsonl")}
        rejects = self._jsonl("rejects.jsonl")
        reject_by = {row["slot_id"]: row for row in rejects}
        if getattr(self.a, "regrade_stored", False):
            recoverable = set(reject_by)
        else:
            recoverable = {
                slot_id for slot_id, row in reject_by.items()
                if row.get("reasons") == [partner_lost]
                or (len(row.get("reasons") or []) == 1 and str(row["reasons"][0]).startswith("parse:"))
            }
        plans = [SlotPlan.model_validate(row) for row in self._jsonl("slots.jsonl")]
        want = set(self.a.only.split(",")) if self.a.only else None
        if want:
            plans = [plan for plan in plans if plan.slot_id in want]
        covered = {plan.slot_id for plan in plans}
        if recoverable - covered:
            print(f"planning slots missing from slots.jsonl: {len(recoverable - covered)}", flush=True)
            bank_cards = tuple(self.bank.cards)
            planned = Planner(self.loaded, self.tagger).plan(
                bank_cards, bank_counts=self.bank.manifest().domain_counts, only=None)
            if want:
                planned = [plan for plan in planned if plan.slot_id in want]
            plans.extend(plan for plan in planned if plan.slot_id not in covered)
            print(f"plans available for regrade: {len(plans)}", flush=True)
        for plan in plans:
            by_card[plan.scenario_id].append(plan)
        last: dict[str, dict] = {}
        attempts_path = self.run_dir / "attempts.jsonl"
        if attempts_path.is_file():
            with attempts_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("slot_id") not in recoverable:
                        continue
                    prev = last.get(row["slot_id"])
                    # An empty later attempt (timeout, no text) must not hide an earlier reply that can be graded.
                    row_has = bool((row.get("reply") or "").strip())
                    prev_has = bool(((prev or {}).get("reply") or "").strip()) if prev else False
                    if prev is None or (row_has and not prev_has) or (
                        row_has == prev_has and int(row.get("attempt") or 0) >= int((prev or {}).get("attempt") or 0)
                    ):
                        last[row["slot_id"]] = row
        backup = self.run_dir / "rejects_before_parse_regrade.jsonl"
        if not backup.exists() and rejects:
            backup.write_text((self.run_dir / "rejects.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
        self.done = set(accepted)
        drop: set[str] = set()
        replace: dict[str, dict] = {}
        other_reasons: Counter = Counter()
        self._regrade_summary = Counter()

        def grade_stored(card, plan, roles, fixed, row):
            card = self.card_for_slot(card, plan)
            focus = T.focus(card, plan, roles) if T.on() and fixed is None else None
            prefer = T.fact_preference(card, focus, max(1, round(plan.target_s * self.wps * 0.95))) if T.on() and fixed is None else None
            facts = self.facts_for(card, plan, prefer, None) if fixed is None else None
            self.menu_for(card, plan)
            text = row.get("reply") or ""
            graded = self.grade_reply(card, plan, roles, fixed, facts, text)
            prompt = self._saved_prompt(plan.slot_id, row.get("attempt", 1))
            sim = graded["sim_info"]
            if sim:
                sim = {k: v for k, v in sim.items() if k != "_near_text"}
            passed = not graded["issues"] and graded["tr"] is not None and graded["slots"] is not None
            return {
                "ok": passed, "attempt": row.get("attempt", 1), "tr": graded["tr"], "slots": graded["slots"],
                "entities": graded["entities"], "brief": graded["brief"], "plan_json": graded["plan_json"] or {},
                "checks": graded["checks"], "prompt": prompt, "observed_issues": [], "similarity": sim or None,
                "model": row.get("model"), "thinking": row.get("thinking") or "", "thinking_tokens": row.get("thinking_tokens"),
                "usage": row.get("usage") or {}, "effort": os.environ.get("SDG_EFFORT"),
                "temperature_sent": row.get("temperature"), "reasons": graded["issues"],
            }

        for scenario_id, group in by_card.items():
            card = cards[scenario_id]
            rng = random.Random(scenario_id)
            used: Counter = Counter()
            plain = [p for p in group if not (p.pair_differs_in == "self_correction" and p.pair_half == "a")]
            twisted = [p for p in group if p.pair_differs_in == "self_correction" and p.pair_half == "a"]
            first: dict[str, dict] = {}
            graded_here: dict[str, tuple] = {}
            for plan in plain + twisted:
                plan = self.fit_plan(card, plan)
                gid = plan.variant_group_id
                partner = first.get(gid) if gid else None
                row = last.get(plan.slot_id)
                prompt = self._saved_prompt(plan.slot_id, (row or {}).get("attempt", 1)) if plan.slot_id in recoverable or plan.slot_id in accepted else ""
                if partner:
                    roles = partner["roles"]
                else:
                    roles = self._roles_from_prompt(card, prompt) or self._roles_from_handoff(accepted.get(plan.slot_id))
                    if roles is None:
                        roles = self.roles(card, plan, used, rng)
                    else:
                        used["s:" + roles[0]] += 1
                        used["l:" + roles[1]] += 1
                if gid and partner is None:
                    holder = {"roles": roles, "plan": plan, "res": None}
                    if plan.slot_id in accepted:
                        holder["res"] = {"ok": True, "slots": self._slots_from_spec(accepted[plan.slot_id])}
                    first[gid] = holder
                if plan.slot_id not in recoverable or plan.slot_id in accepted:
                    continue
                fixed = None
                if partner and partner.get("res") and partner["res"].get("slots"):
                    partner_slots = partner["res"]["slots"]
                    fixed = {
                        "slots": partner_slots, "entities": partner["res"].get("entities"), "brief": partner["res"].get("brief"),
                        "rows": [{"slot_id": slot.slot_id, "type": slot.value.type.value, "surface": slot.value.surface} for slot in partner_slots],
                    }
                if not (row and (row.get("reply") or "").strip()):
                    graded_here[plan.slot_id] = (plan, roles, {"ok": False, "reasons": ["no stored reply"], "empty": True})
                    continue
                res = grade_stored(card, plan, roles, fixed, row)
                graded_here[plan.slot_id] = (plan, roles, res)
                if gid and partner is None:
                    first[gid]["res"] = res
                    first[gid]["plan"] = plan
                    first[gid]["roles"] = roles
            seen = set()
            for plan in plain + twisted:
                gid = plan.variant_group_id
                if plan.slot_id not in graded_here:
                    continue
                if not gid:
                    self._keep_or_accept(graded_here[plan.slot_id], card, drop, replace, other_reasons)
                    continue
                if gid in seen:
                    continue
                seen.add(gid)
                members = [item for item in plain + twisted if item.variant_group_id == gid]
                self._settle_pair(members, graded_here, accepted, reject_by, card, drop, replace, other_reasons, partner_lost)

        kept = []
        for row in rejects:
            slot_id = row["slot_id"]
            if slot_id in accepted or slot_id in drop:
                continue
            kept.append(replace.get(slot_id, row))
        path = self.run_dir / "rejects.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), encoding="utf-8")
        summary = getattr(self, "_regrade_summary", {})
        print(json.dumps({"run": str(self.run_dir), "recoverable": len(recoverable), **summary,
                          "other_gate_reasons": dict(other_reasons.most_common(12)),
                          "rejects_left": len(kept), "accepted_now": len(self._jsonl("handoff.jsonl"))}, ensure_ascii=False), flush=True)

    def _roles_from_handoff(self, row):
        roles = ((row or {}).get("v9") or {}).get("roles") or {}
        if roles.get("speaker") and roles.get("listener") and roles.get("listener_gender"):
            return roles["speaker"], roles["listener"], roles["listener_gender"]
        return None

    def _keep_or_accept(self, packed, card, drop, replace, other_reasons) -> None:
        plan, roles, res = packed
        summary = self._regrade_summary = getattr(self, "_regrade_summary", Counter())
        if res.get("empty"):
            summary["no_reply"] += 1
            return
        if res.get("ok"):
            self.note(plan.slot_id, "kept the stored reply after a pipeline correction; no new call")
            self.finish_slot(card, plan, res, roles)
            self.done.add(plan.slot_id)
            drop.add(plan.slot_id)
            summary["accepted"] += 1
            return
        reasons = res.get("reasons") or ["parse: the clip could not be read"]
        if len(reasons) == 1 and str(reasons[0]).startswith("parse:"):
            summary["unparsed"] += 1
        else:
            summary["other_gates"] += 1
            other_reasons[reasons[0].split(":", 1)[0]] += 1
        replace[plan.slot_id] = {
            "slot_id": plan.slot_id, "scenario_id": plan.scenario_id, "domain": plan.domain,
            "attempts": res.get("attempt", 0), "reasons": reasons,
        }
        summary["rejected"] += 1

    def _settle_pair(self, members, graded_here, accepted, reject_by, card, drop, replace, other_reasons, partner_lost) -> None:
        """A pair is kept whole. A half with no stored reply is unfinished once its partner passes the other gates."""
        summary = self._regrade_summary = getattr(self, "_regrade_summary", Counter())
        states = []
        for plan in members:
            if plan.slot_id in accepted and plan.slot_id not in graded_here:
                states.append((plan, None, "accepted"))
            elif plan.slot_id in graded_here:
                packed = graded_here[plan.slot_id]
                res = packed[2]
                if res.get("empty"):
                    states.append((plan, packed, "empty"))
                elif res.get("ok"):
                    states.append((plan, packed, "pass"))
                else:
                    states.append((plan, packed, "fail"))
            else:
                states.append((plan, None, "other"))
        interesting = [state for state in states if state[2] in ("pass", "fail", "empty")]
        partner_still_rejected = any(state[2] == "other" and plan.slot_id in reject_by for plan, _, state in states)
        if any(state[2] == "fail" for state in states) or partner_still_rejected:
            for plan, packed, state in interesting:
                if state == "fail":
                    self._keep_or_accept(packed, card, drop, replace, other_reasons)
                elif state == "pass":
                    summary["partner_held"] += 1
                    replace[plan.slot_id] = {
                        "slot_id": plan.slot_id, "scenario_id": plan.scenario_id, "domain": plan.domain,
                        "attempts": packed[2].get("attempt", 0), "reasons": [partner_lost],
                    }
                elif state == "empty":
                    summary["partner_held"] += 1
                    replace[plan.slot_id] = {
                        "slot_id": plan.slot_id, "scenario_id": plan.scenario_id, "domain": plan.domain,
                        "attempts": 0, "reasons": [partner_lost],
                    }
            return
        for plan, packed, state in interesting:
            if state == "pass":
                self._keep_or_accept(packed, card, drop, replace, other_reasons)
            elif state == "empty":
                summary["reopened"] += 1
                drop.add(plan.slot_id)

    def go(self) -> None:
        cards = tuple(self.bank.cards)
        only = set(self.a.scenarios.split(",")) if self.a.scenarios else None
        plans = Planner(self.loaded, self.tagger).plan(cards, bank_counts=self.bank.manifest().domain_counts, only=only)
        by_card: dict[str, list] = defaultdict(list)
        for p in plans:
            by_card[p.scenario_id].append(p)
        by_id = {c.scenario_id: c for c in cards}
        if self.a.only:
            want = set(self.a.only.split(","))
            plans = [p for p in plans if p.slot_id in want]
            by_card = {k: v for k, v in by_card.items() if any(p.slot_id in want for p in v)}
            by_card = {k: [p for p in v if p.slot_id in want] for k, v in by_card.items()}
        if self.a.limit:
            keep = list(by_card)[: self.a.limit]
            by_card = {k: by_card[k] for k in keep}
            plans = [p for p in plans if p.scenario_id in by_card]
        # resume (added 31 Oct 2026): results are written per scenario, so a scenario whose slots are all in handoff or rejects is skipped
        self.done = set()
        settings = {"config_version": self.loaded.pipeline.config_version, "config_fingerprint": self.loaded.fingerprint,
                    "template_sha256": self.template_sha, "bank": str(self.a.bank),
                    "bank_fingerprint": self.bank.manifest().content_fingerprint, "resources_fingerprint": self.catalog.fingerprint, "scenarios": self.a.scenarios, "only": self.a.only, "limit": self.a.limit}
        if self.entity_selection_sha is not None:
            settings["entity_selection_sha256"] = self.entity_selection_sha
        settings_path = self.run_dir / "run_settings.json"
        if settings_path.exists():
            if not self.a.resume:
                raise SystemExit(f"{self.run_dir} already holds a run; pass --resume to continue it, or use a new --run-dir")
            old = json.loads(settings_path.read_text(encoding="utf-8"))
            changed = sorted(k for k in settings.keys() | {"entity_selection_sha256"} if old.get(k) != settings.get(k))
            allowed = {k.strip() for k in (getattr(self.a, "allow_changed", "") or "").split(",") if k.strip()}
            if set(changed) - allowed:
                raise SystemExit(f"cannot resume: {', '.join(sorted(set(changed) - allowed))} changed since the run started "
                                 f"(pass --allow-changed to accept a deliberate change) ({old} vs {settings})")
            if changed:  # a deliberate change (e.g. a prompt fix for the rest of the run): recorded; each row keeps its own prompt hash
                hist = old.get("changes", []) + [{"time": time.strftime("%Y-%m-%d %H:%M:%S"), "keys": changed,
                                                   "from": {k: old.get(k) for k in changed}, "to": {k: settings.get(k) for k in changed}}]
                settings_path.write_text(json.dumps({**settings, "changes": hist}, indent=1), encoding="utf-8")
                print(f"resume with accepted changes: {', '.join(changed)}", flush=True)
            rej = self.run_dir / "rejects.jsonl"
            if getattr(self.a, "retry_rejects", False) and rej.exists():  # rejected slots are written again (readers fixed since)
                kept = rej.with_name(f"rejects_superseded_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
                rej.rename(kept)
                print(f"retry-rejects: earlier rejects moved to {kept.name}; they will be written again", flush=True)
            for name in ("handoff.jsonl", "rejects.jsonl"):
                path = self.run_dir / name
                if path.exists():
                    for line in path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            row = json.loads(line)
                            self.done.add(row.get("script_id") or row.get("slot_id"))
                            if name == "handoff.jsonl":
                                self.hours += float(row["slot"]["target_s"]) / 3600
                            if name == "handoff.jsonl" and not row.get("variant_group_id"):
                                self.openings[opening_key(row["views"]["verbatim_l1"])] += 1
                            if name == "handoff.jsonl" and self.similarity is not None:
                                self.similarity.add(row["script_id"], row["domain"], row.get("variant_group_id"), row["views"]["sim_text"])
            self.settle_logged(plans, by_id)
            before = len(by_card)
            by_card = {k: v for k, v in by_card.items() if not all(p.slot_id in self.done for p in v)}
            print(f"resume: {len(self.done)} slots already written; {before - len(by_card)} scenarios complete, {len(by_card)} to go", flush=True)
        else:
            settings_path.write_text(json.dumps(settings, indent=1), encoding="utf-8")
            for p in plans:
                self.append("slots.jsonl", p.model_dump(mode="json"))
        print(f"{len(plans)} slots in {len(by_card)} scenarios; reattempts capped at {self.reattempts}; template sha {self.template_sha[:12]}", flush=True)
        t0 = time.time()
        # domains interleaved (round robin), so a run stopped early covers every domain (1 Nov 2026)
        by_dom: dict[str, list] = defaultdict(list)
        for sid in by_card:
            by_dom[by_id[sid].domain].append(sid)
        order = [sid for group in zip_longest(*by_dom.values()) for sid in group if sid]
        if getattr(self.a, "stop_after_hours", 0) and self.hours >= getattr(self.a, "stop_after_hours", 0):
            self.stop.set()
        print(f"accepted so far: {self.hours:.2f} h; stop after: {getattr(self.a, 'stop_after_hours', 0) or 'none'}", flush=True)
        with ThreadPoolExecutor(max_workers=self.a.workers) as pool:
            futs = {pool.submit(self.guarded_card, by_id[sid], by_card[sid]): sid for sid in order}
            for f in futs:
                f.result()
        acc = sum(1 for _ in open(self.run_dir / "handoff.jsonl", encoding="utf-8")) if (self.run_dir / "handoff.jsonl").exists() else 0
        rej = sum(1 for _ in open(self.run_dir / "rejects.jsonl", encoding="utf-8")) if (self.run_dir / "rejects.jsonl").exists() else 0
        rep = {"planned": len(plans), "accepted": acc, "rejected": rej, "wall_s": round(time.time() - t0),
               "max_reattempts": self.reattempts, "template_sha256": self.template_sha}
        (self.run_dir / "run_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(json.dumps(rep), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--bank", type=Path, default=Path("data/scenarios/v3"))
    ap.add_argument("--resources", type=Path, default=Path("data/resources"))
    ap.add_argument("--provider", default="scripts/llm_provider.py:build")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-reattempts", type=int, default=None, help="reattempts after the first call; default is validation.max_attempts - 1 from the config")
    ap.add_argument("--trim-menu", action="store_true", default=True, help="(default) a sampled menu of 10 entries per card type with C-ids; prompt v4 needs it")
    ap.add_argument("--full-menu", dest="trim_menu", action="store_false", help="show the whole catalog with roman ids (old prompts only)")
    ap.add_argument("--temperature", type=float, default=None, help="override the writer temperature from the config")
    ap.add_argument("--no-normalize", dest="normalize", action="store_false", help="turn the tolerant repairs off")
    ap.add_argument("--observe", action="store_true", help="gate audit: keep every transcript that parses, record gate failures instead of rejecting")
    ap.add_argument("--scenarios", default="", help="comma list of scenario ids: plan only these (their slot counts follow the config's hours_total)")
    ap.add_argument("--only", default="", help="comma list of slot ids to run")
    ap.add_argument("--only-file", type=Path, default=None, help="slot ids to run, one per line; combined with --only")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N scenarios")
    ap.add_argument("--similarity", choices=("granite", "off"), default="granite",
                    help="Granite similarity to earlier accepted transcripts of the same domain; follows similarity.mode in the config (enforce or record_only); off skips it")
    ap.add_argument("--opening-cap", type=int, default=15, help="at most this many accepted clips of one run may share their first three words (0 = off)")
    ap.add_argument("--stop-after-hours", type=float, default=0, help="pause once accepted clips reach this many target hours (counted across resumes); 0 = run to the end")
    ap.add_argument("--export-dir", default="", help="also write prompts/, responses/ (every attempt) and transcripts/ (accepted) as files here")
    ap.add_argument("--retry-rejects", action="store_true", help="on --resume, write the slots that were rejected again")
    ap.add_argument("--allow-changed", default="", help="on --resume, accept these changed settings, e.g. template_sha256,config_fingerprint,config_version")
    ap.add_argument("--resume", action="store_true", help="continue a run in --run-dir that stopped; the config, prompt and selection must be unchanged")
    ap.add_argument("--regrade-parse", action="store_true",
                    help="re-judge stored replies rejected for a markdown parse error; other gates still apply; no model call")
    ap.add_argument("--regrade-stored", action="store_true",
                    help="re-judge every stored reject with the current gates; no model call")
    ap.add_argument("--v9-off", action="store_true", help="turn every v9 feature off (same as SDG_V9=0); single features: SDG_<NAME>=0, see v9_features.py")
    ap.add_argument("--entity-selection", type=Path, help="v12/v15: JSON mapping of scenario and focus to eligible one-based numeric card refs")
    args = ap.parse_args()
    if args.only_file:
        listed = [line.strip() for line in args.only_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        extra = [part.strip() for part in args.only.split(",") if part.strip()]
        args.only = ",".join(listed + extra)
    if args.v9_off:
        os.environ["SDG_V9"] = "0"
    run = Run(args)
    if args.regrade_parse or args.regrade_stored:
        run.regrade_parse_rejects()
    else:
        run.go()
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
