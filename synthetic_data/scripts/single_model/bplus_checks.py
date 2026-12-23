"""Transcript checks used by BOTH arms of the single-LLM-vs-current test (gate set v2).

The validator on `final_v1` runs four checks (schema, slot references, entity presence, word count). This module adds the checks the B+
design needs and runs all of them the same way on an `AnnotatedTranscript`, so arm A's transcripts can be scored by the rules arm B+ is
gated on. Every addition is justified by a measurement in docs/research/single_model/tuning_reasoning/gates.md.
No network. Import with PYTHONPATH=src of a Synthetic-Data-Generation clone (needs `sdg`).

Gates (a failure rejects the attempt):
    slot_references, entity_presence, word_count      existing on final_v1
    level1_format      no digit, no Latin letter; Hindi punctuation only and correctly placed (hindi_punct.py, 1 Nov 2026)
    entity_tagging     every required entity is tagged as an entity segment (not just present in the text)           (new)
    disfluency_budget  count inside [min,max] of the band and only allowed types                                    (restored from main)
    delivery_tags      count inside the clip's budget; no forbidden tag                                             (new)
    hard_case          repair / negation / condition tags match the slot type, polarity and a readable wrong value  (new)
Flags (reported, never reject): gender_agreement, address_style (when its gate is off), unintended_repeat.
v9 gates (3 Nov 2026 audit; each off with SDG_<NAME>=0, see v9_features.py):
    pronoun_split      'मैं ने' / 'मैं को' ...: a repetition that broke मैंने (GATE_PRONOUN_SPLIT)
    address_style      आप with a तुम imperative, or आप and तुम/तू for the same listener (GATE_ADDRESS; was a flag whose regex never matched)
    listener_gender    a feminine verb right after आप for a male listener (GATE_LISTENER_GENDER)
    hard_case          a condition on an OTP or PIN is rejected (COND_NO_CODE)
"""
from __future__ import annotations

import hashlib
import re
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gemini_tags as G  # noqa: E402
import hard_case_nlp as H  # noqa: E402
import hindi_punct as P  # noqa: E402
import v9_features as F  # noqa: E402
import v12_gates as V12  # noqa: E402

G.widen_delivery_tags()  # the repo schema only knows the older square-bracket tags

from sdg import validation as V
from sdg.models import (
    COMPARATORS_BY_TYPE, REPAIRABLE_SLOT_TYPES, AnnotatedTranscript, ConditionSegment, DeliverySegment, DisfluencySegment, EntitySegment,
    NegationSegment, PauseSegment, RepairSegment, SlotType,
)
from sdg.views import sentence_text, verbatim_text

NEGATORS = {"नहीं", "नही", "नहिं", "मत", "न", "ना"}
FORBIDDEN_TAGS = set(G.FORBIDDEN)


def delivery_budget(word_target: int) -> tuple[int, int]:
    """About one delivery tag or pause per 25 words, at least one, with a band of three. Arm A averaged 4.2 per clip at ~65 words."""
    base = max(1, round(word_target / 25))
    return max(1, base - 1), base + 4  # 1 Nov 2026: one fewer and one more than before, so a near-miss is not a retry


# Added 31 Oct 2026 for the refusal_confirmation and approximate_relative hard parts.
REFUSE_WORDS = {"नहीं", "नही", "मना", "रहने", "नहीं चाहिए", "नो", "नॉट", "कैंसल"}
CONFIRM_WORDS = {"हाँ", "हां", "ठीक", "पक्का", "बिलकुल", "बिल्कुल", "जी", "यस", "ओके", "श्योर", "डन", "कन्फ़र्म", "कन्फर्म"}
APPROX_BEFORE = ("करीब", "क़रीब", "लगभग", "यही कोई", "अराउंड", "तकरीबन", "आसपास")
TIME_AFTER = ("के बाद", "से पहले", "के आसपास", "तक")
RELATIVE_DATE_WORDS = {"आज", "कल", "परसों", "अगले", "पिछले", "इस", "टुडे", "टुमॉरो", "येस्टरडे", "नेक्स्ट", "लास्ट"}


def act_for(seed: str) -> str:
    """refuse or confirm, fixed by the slot's seed so a rerun asks for the same act."""
    return "refuse" if int(hashlib.sha256(seed.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "confirm"


def _words(text: str) -> list[str]:
    return P.words(text)


def polarity_for(hard_case_type: str, pair_half: str | None) -> str | None:
    """The planner's facts: a pair's half b is the affirmed / not-met side. Singles are negated / met."""
    if hard_case_type == "negation":
        return "affirmed" if pair_half == "b" else "negated"
    if hard_case_type == "condition":
        return "not_met" if pair_half == "b" else "met"
    return None


def _inner(segments) -> str:
    return " ".join(getattr(s, "t", "") for s in segments if getattr(s, "t", None))


def _has_negator(text: str) -> bool:
    return any(tok.strip("।?,.!") in NEGATORS for tok in text.split())


def level1(transcript: AnnotatedTranscript, spoken: str) -> tuple[bool, str]:
    """No ASCII digit, Latin letter or Devanagari digit; Hindi punctuation used correctly (see hindi_punct.issues)."""
    if re.search(r"[0-9A-Za-z०-९]", spoken):
        return False, "digit or Latin letter in the spoken text"
    found = P.issues([sentence_text(s) for s in transcript.sentences])  # Hindi punctuation, 1 Nov 2026
    return (False, "; ".join(found)) if found else (True, "")


def entity_tagging(transcript: AnnotatedTranscript, slots: list[dict]) -> list[str]:
    tagged = {s.slot_id for s in transcript.iter_segments() if isinstance(s, EntitySegment) and s.variant == "correct"}
    return [f"{s['slot_id']} is in the text but not tagged as an entity segment" for s in slots if s["slot_id"] not in tagged]


def disfluency_issues(transcript: AnnotatedTranscript, band: dict | None) -> list[str]:
    if not band:
        return []
    dis = [s for s in transcript.iter_segments() if isinstance(s, DisfluencySegment)]
    out = []
    if len(dis) < band["min_count"]:
        out.append(f"{len(dis)} disfluencies, at least {band['min_count']}")
    allowance = 0 if band.get("strict_count") else 1
    if len(dis) > band["max_count"] + allowance:  # v17 enforces the stated range; earlier versions tolerate one extra
        out.append(f"{len(dis)} disfluencies, at most {band['max_count']}")
    foreign = sorted({d.type.value for d in dis if d.type.value not in band["allowed"]})
    if foreign:
        out.append("disfluency type not in the budget: " + ", ".join(foreign))
    return out


def delivery_issues(transcript: AnnotatedTranscript, word_target: int, strict: bool = True) -> list[str]:
    """`strict` = Gemini 3.8 syntax: official angle-bracket tags only and no pause segment (views would render it as a square-bracket tag)."""
    segs = list(transcript.iter_segments())
    tags = [s.tag for s in segs if isinstance(s, DeliverySegment)]
    pauses = [s for s in segs if isinstance(s, PauseSegment)]
    n = len(tags) + len(pauses)
    lo, hi = delivery_budget(word_target)
    out = []
    if n < lo:
        out.append(f"{n} delivery tags or pauses, at least {lo} (sounds such as [sigh] and pauses such as [short pause])")
    if n > hi:
        out.append(f"{n} delivery tags or pauses, at most {hi}")
    bad = sorted({t for t in tags if t in FORBIDDEN_TAGS})
    if bad:
        out.append("forbidden delivery tag " + ", ".join(bad) + " (a filler is a disfluency segment, and the speech engine would say a tag as a sound or word)")
    if strict:
        odd = sorted({t for t in tags if not G.is_official(t) and t not in FORBIDDEN_TAGS})
        if odd:
            out.append("not Gemini 3.8 TTS tags: " + ", ".join(odd) + "; use angle brackets, e.g. <sigh>, <breath>, <short pause>, <long pause>")
        if pauses:
            out.append('use a <short pause> or <long pause> delivery tag instead of a "pause" segment')
    return out


def value_of(reader: Callable | None, slot_type: SlotType, surface: str) -> str | None:
    if reader is None:
        return None
    try:
        return reader(slot_type, surface)
    except Exception:  # noqa: BLE001 - unreadable means "not a value"
        return None


def hard_case_issues(transcript: AnnotatedTranscript, types: dict[str, SlotType], hard_case_type: str, polarity: str | None,
                     reader: Callable | None = None, act: str | None = None, *, semantic_checks: bool = True) -> list[str]:
    """Hard case by slot type, read from the tags (the entity inside the tag is the target)."""
    segs = list(transcript.iter_segments())
    reps = [s for s in segs if isinstance(s, RepairSegment)]
    negs = [s for s in segs if isinstance(s, NegationSegment)]
    conds = [s for s in segs if isinstance(s, ConditionSegment)]
    out: list[str] = []
    if hard_case_type == "none":
        if reps or negs or conds:
            out.append("this clip has no hard case but the script carries a repair, negation or condition segment")
        return out
    if hard_case_type == "refusal_confirmation":
        if reps or negs or conds:
            out.append("a refusal or confirmation is said in plain words; do not use a repair, negation or condition segment")
        if semantic_checks and not H.act_cues(verbatim_text(transcript), act or "confirm"):
            out.append("the clip must clearly " + ("refuse (नहीं चाहिए, मना, रहने दीजिए, नो ...)" if act == "refuse" else "confirm (हाँ, ठीक है, पक्का, ओके, यस ...)"))
        return out
    if hard_case_type == "approximate_relative":
        if reps or negs or conds:
            out.append("an approximate or relative value needs no repair, negation or condition segment")
        if not semantic_checks:
            return out  # approximation/relative meaning is assessed by the reviewer
        hits = []
        for i, seg in enumerate(segs):
            if not isinstance(seg, EntitySegment):
                continue
            kind = types.get(seg.slot_id)
            if kind not in (SlotType.AMOUNT_INR, SlotType.TIME, SlotType.DATE, SlotType.QUANTITY_UNIT, SlotType.COUNT_OR_ORDINAL):
                continue
            before = " ".join(getattr(s, "t", "") or "" for s in segs[max(0, i - 3):i])
            after = " ".join(getattr(s, "t", "") or "" for s in segs[i + 1:i + 4])
            cues = H.approximate_around(before, seg.t, after)
            if F.on("APPROX_NO_BARE_TAK"):  # a bare "तक" is a deadline, not an approximation (सुबह पौने नौ बजे तक)
                cues = [c for c in cues if c != H.norm("तक")]
            if cues:
                hits.append(seg.slot_id)
            elif kind is SlotType.DATE:
                value = value_of(reader, kind, seg.t) if reader is not None else None
                relative = value is not None and (value.endswith("d") or ":" in value)  # +1d, next:mon, next:10
                if relative or set(H.tokens(seg.t)) & H.RELATIVE_DATE:
                    hits.append(seg.slot_id)
        if not hits:
            out.append("say one value approximately or relative to now: करीब / लगभग / अराउंड before a number, के आसपास / तक / से ज़्यादा "
                       "after it, के बाद / से पहले around a time, or a relative date (आज, कल, अगले हफ़्ते, नेक्स्ट मंडे)")
        return out
    if hard_case_type == "negation":
        if len(negs) != 1:
            out.append(f"needs exactly one negation segment, found {len(negs)}")
        else:
            neg = negs[0]
            inner = _inner(neg.segments)
            if neg.polarity != polarity:
                out.append(f"negation polarity is {neg.polarity}, the clip needs {polarity}")
            if semantic_checks and polarity == "negated" and not H.negation_cues(inner, lexical=True):
                out.append("a negated claim needs a negation inside the negation segment (नहीं, मत, न, बिना, कभी नहीं, मना, नॉट ...)")
            if semantic_checks and polarity == "affirmed" and H.negation_cues(inner, lexical=False, core_only=True):
                out.append(f"an affirmed claim must not be negated inside the negation segment (found {H.negation_cues(inner, lexical=False, core_only=True)})")
        if reps or conds:
            out.append("a repair or condition segment is not wanted in a negation clip")
    elif hard_case_type == "condition":
        if len(conds) != 1:
            out.append(f"needs exactly one condition segment, found {len(conds)}")
        else:
            cond = conds[0]
            if types.get(cond.target_slot_id) not in COMPARATORS_BY_TYPE:
                out.append(f"the condition target {cond.target_slot_id} is not a comparable value")
            if semantic_checks:
                out += F.condition_target_issue(types.get(cond.target_slot_id))
            elif not any(isinstance(s, EntitySegment) and s.slot_id == cond.target_slot_id for s in cond.antecedent):
                out.append("the condition target must be tagged in its antecedent")
            ante, cons = _inner(cond.antecedent), _inner(cond.consequent)
            if semantic_checks and polarity == "not_met" and not (H.negation_cues(ante, lexical=True) or H.is_counterfactual(ante, cons)):
                out.append("a not-met condition needs a negation in the antecedent (नहीं, बिना, मना ...) or a counterfactual (अगर पैसे आते तो ...)")
        if reps or negs:
            out.append("a repair or negation segment is not wanted in a condition clip")
    elif hard_case_type == "self_correction_entity":
        if len(reps) != 1:
            out.append(f"needs exactly one repair segment, found {len(reps)}")
        else:
            rep = reps[0]
            wrong = [s for s in rep.reparandum if isinstance(s, EntitySegment)]
            right = [s for s in rep.repair if isinstance(s, EntitySegment)]
            if not wrong or not right:
                out.append("a repair needs an entity in the reparandum (the wrong value) and one in the repair")
            else:
                kind = types.get(right[0].slot_id)
                if wrong[0].slot_id != right[0].slot_id:
                    out.append("the wrong and the correct value must be the same slot")
                if kind not in REPAIRABLE_SLOT_TYPES:
                    out.append(f"{right[0].slot_id} cannot be corrected (type not repairable)")
                if V._norm(wrong[0].t) == V._norm(right[0].t):
                    out.append("the wrong value is the same as the correct value")
                elif reader is not None and kind is not None:
                    w, r = value_of(reader, kind, wrong[0].t), value_of(reader, kind, right[0].t)
                    if w is None:
                        out.append(f"the wrong value '{wrong[0].t}' is not a readable {kind.value}; write it the same way as the correct one")
                    elif r is not None and w == r:
                        out.append("the wrong value reads as the same number as the correct value")
        if negs or conds:
            out.append("a negation or condition segment is not wanted in a correction clip")
    return out


def triple_repeat_issues(transcript: AnnotatedTranscript) -> list[str]:
    """Reject the same word three times in a row (आप आप आप). Text and disfluency words count; entity, repair, negation and condition
    segments break the run, because a dictated code repeats digits legitimately. Added 3 Nov 2026 after prompt wording alone did not stop it."""
    out = []
    for sentence in transcript.sentences:
        words: list[str] = []
        for seg in sentence.segments:
            kind = getattr(seg, "kind", "")
            if kind in ("text", "disfluency"):
                words += [P.words(w)[0] if P.words(w) else w for w in seg.t.split()]
            elif kind in ("entity", "repair", "negation", "condition"):
                words.append("\0")
        for a, b, c in zip(words, words[1:], words[2:]):
            if a == b == c and a != "\0":
                out.append(f"'{a}' is said three times in a row; a repetition repeats a word once")
                break
    return out


def flags(transcript: AnnotatedTranscript, speaker_gender: str) -> list[str]:
    """Heuristics that are reported but never reject: precision is unknown."""
    out = []
    text = verbatim_text(transcript)
    odd = sorted({s.tag for s in transcript.iter_segments() if isinstance(s, DeliverySegment) and not G.is_official(s.tag)})
    if odd:
        out.append("tag_syntax: not Gemini 3.8 angle-bracket tags: " + ", ".join(odd))
    end = r"(?=[\s।?]|$)"  #  does not work after a Devanagari mark such as ँ, so the old pattern never matched
    masc = re.search(r"(?:ता|या|ाया)\s*(?:हूँ|हूं)" + end + r"|(?:ूँगा|ऊँगा)" + end, text)
    fem = re.search(r"(?:ती|ई)\s*(?:हूँ|हूं)" + end + r"|(?:ूँगी|ऊँगी)" + end, text)
    if speaker_gender == "female" and masc and not fem:
        out.append("gender_agreement: female speaker with a masculine first-person verb")
    if speaker_gender == "male" and fem and not masc:
        out.append("gender_agreement: male speaker with a feminine first-person verb")
    if not F.on("GATE_ADDRESS"):  # the old pattern ended in \b, which never matches after ो, so this flag never fired
        out += [f"address_style: {x}" for x in F.address_issues(text)]
    # unintended repeats: identical adjacent plain-text words (not entity values, not next to a disfluency or a repair tag)
    for sentence in transcript.sentences:
        words = []
        for seg in sentence.segments:
            kind = getattr(seg, "kind", "")
            if kind == "text":
                words += [(w, False) for w in seg.t.split()]
            elif kind in ("disfluency", "repair", "entity", "negation", "condition"):  # digit strings repeat legitimately; tags break adjacency
                words.append(("", True))
        for (a, ta), (b, tb) in zip(words, words[1:]):
            if a and a == b and not ta and not tb:
                out.append(f"unintended_repeat: '{a} {b}'")
                break
    return out


MAX_PLANNED_SECONDS = 58.0  # a clip may never be planned past this many seconds of speech at the configured words per second (PS limit is 60 s)


def word_count_issue(spoken: str, word_target: int, tolerance: float, tolerance_over: float | None = None, max_words: int | None = None) -> str:
    """"" when the clip is inside the accepted window, else the reason. Target +-tolerance, never tighter than +-4 words on short clips
    (a 20-word target allowed only +-5); 1 Nov 2026. Used by run_checks and, for v13+, also when the plan check already failed."""
    count = len(P.words(spoken))  # punctuation is not a word
    slack = max(tolerance * word_target, 4.0)
    over = tolerance if tolerance_over is None else tolerance_over
    low, high = word_target - slack, word_target + max(over * word_target, 4.0 if word_target < 40 else 0.0)
    if max_words is not None:
        high = min(high, float(max_words))  # a looser over-tolerance must not let the longest clips plan past the 60 s limit
    if low <= count <= high:
        return ""
    return f"{count} words is {'too short' if count < low else 'too long'}; write {max(1, int(low + 0.999))} to {int(high)} words (target {word_target})"


def annotation_structure_issues(transcript: AnnotatedTranscript) -> list[str]:
    """Local annotation relationships stated by v17, independent of particular words."""
    out = []
    for sentence in transcript.sentences:
        segs = list(sentence.segments)
        for i, seg in enumerate(segs):
            nxt = segs[i + 1] if i + 1 < len(segs) else None
            if isinstance(seg, DeliverySegment) and isinstance(nxt, DeliverySegment):
                out.append("delivery tags must not be adjacent")
            if isinstance(seg, DisfluencySegment):
                if isinstance(nxt, DisfluencySegment):
                    out.append("disfluency marks must not be adjacent")
                if isinstance(nxt, EntitySegment):
                    out.append("a disfluency must not sit immediately before an entity value")
                if seg.type.value == "repetition":
                    words = P.words(seg.t)
                    prev = segs[i - 1] if i else None
                    before = P.words(prev.t) if prev is not None and getattr(prev, "kind", "") == "text" else []
                    after = P.words(nxt.t) if nxt is not None and getattr(nxt, "kind", "") == "text" else []
                    if len(words) != 1 or not ((before and before[-1] == words[0]) or (after and after[0] == words[0])):
                        out.append("a repetition mark must hold one extra copy next to its matching spoken word")
    return list(dict.fromkeys(out))


def run_checks(transcript: AnnotatedTranscript, slots: list[dict], word_target: int, tolerance: float,
               hard_case_type: str, pair_half: str | None, *, band: dict | None = None, speaker_gender: str | None = None,
               reader: Callable | None = None, strict_tags: bool = True, act: str | None = None,
               tolerance_over: float | None = None, listener_gender: str | None = None,
               general_contract: bool = False, grammar_analyzer=None, max_words: int | None = None) -> list[dict]:
    """The gate set for one clip. `slots` = [{slot_id, type, surface}] (the entities the clip must carry).
    Returns [{name, status, detail}] with status pass | fail | flag. `band` is the config's disfluency_per_band row for the clip."""
    spec = SimpleNamespace(
        slots=[SimpleNamespace(slot_id=s["slot_id"], value=SimpleNamespace(surface=s["surface"])) for s in slots],
        word_target=word_target)
    spoken = verbatim_text(transcript)
    if general_contract and band:
        band = {**band, "strict_count": True}
    entities = [seg for seg in transcript.iter_segments() if isinstance(seg, EntitySegment)]
    rows = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        rows.append({"name": name, "status": "pass" if ok else "fail", "detail": detail})

    for name, outcome in (("slot_references", V._slot_references(spec, entities)),
                          ("entity_presence", V._entity_presence(spec, spoken))):
        add(name, outcome.status.value == "pass", outcome.detail)
    # word count: target +-tolerance, but never tighter than +-4 words on short clips (a 20-word target allowed only +-5); 1 Nov 2026
    detail = word_count_issue(spoken, word_target, tolerance, tolerance_over, max_words)
    add("word_count", not detail, detail)
    ok, detail = level1(transcript, spoken)
    if general_contract:
        # Character classes and the prompt's punctuation contract, not a vocabulary list.
        allowed = set('।?!,…—"-')
        bad = sorted({c for c in spoken if not c.isspace() and
                      (c.isdecimal() or not ("DEVANAGARI" in unicodedata.name(c, "") or c in allowed))})
        if bad:
            ok, detail = False, "characters outside v17 spoken-text format: " + " ".join(bad)
    add("level1_format", ok, detail)
    issues = entity_tagging(transcript, slots)
    add("entity_tagging", not issues, "; ".join(issues))
    if general_contract:
        normalize = lambda text: unicodedata.normalize("NFC", " ".join(text.split()))
        expected = {s["slot_id"]: normalize(s["surface"]) for s in slots}
        mismatches = sorted({s.slot_id for s in entities if s.variant == "correct" and s.slot_id in expected
                             and normalize(s.t) != expected[s.slot_id]})
        add("entity_surfaces", not mismatches, "correct-value entity words differ from the supplied facts: " + ", ".join(mismatches) if mismatches else "")
    issues = disfluency_issues(transcript, band)
    add("disfluency_budget", not issues, "; ".join(issues))
    issues = delivery_issues(transcript, word_target, strict_tags)
    add("delivery_tags", not issues, "; ".join(issues))
    issues = triple_repeat_issues(transcript)
    add("triple_repeat", not issues, "; ".join(issues))
    types = {s["slot_id"]: SlotType(s["type"]) for s in slots}
    issues = hard_case_issues(transcript, types, hard_case_type, polarity_for(hard_case_type, pair_half), reader, act,
                              semantic_checks=not general_contract)
    add("hard_case_structure" if general_contract else "hard_case", not issues, "; ".join(issues))
    if general_contract:
        structure = annotation_structure_issues(transcript)
        add("annotation_structure", not structure, "; ".join(structure))
        if grammar_analyzer is not None:
            grammar = grammar_analyzer(spoken, speaker_gender)
            rows.append({"name": "grammar_agreement_nlp", "status": "flag",
                         "detail": grammar["detail"], "available": grammar["available"], "findings": grammar["findings"]})
        else:
            rows.append({"name": "grammar_agreement_nlp", "status": "flag", "available": False,
                         "detail": "Hindi dependency parser not configured; grammar not assessed", "findings": []})
        rows.append({"name": "manual_review", "status": "flag", "detail":
                     "Not assessed by code: naturalness, continuity, factual meaning/timeline, gender and address agreement, "
                     "and whether a refusal, confirmation, negation, condition, or approximation makes sense in the scene."})
        return rows  # v17 never executes sample-tuned grammar or vocabulary heuristics
    for switch, name, issues in (("GATE_PRONOUN_SPLIT", "pronoun_split", lambda: F.pronoun_split_issues(spoken)),
                                 ("GATE_ADDRESS", "address_style", lambda: F.address_issues(spoken)),
                                 ("GATE_LISTENER_GENDER", "listener_gender", lambda: F.listener_gender_issues(spoken, listener_gender)),
                                 ("GATE_CASE_AGREEMENT", "case_agreement", lambda: V12.case_agreement_issues(spoken)),
                                 ("GATE_SPEAKER_ROLE", "speaker_role", lambda: V12.speaker_role_issues(spoken, speaker_gender)),
                                 ("GATE_POSSESSIVE", "possessive", lambda: V12.possessive_issues(spoken)),
                                 ("GATE_QTY_UNIT", "qty_unit", lambda: V12.qty_unit_issues(spoken))):
        if F.on(switch):
            found = issues()
            add(name, not found, "; ".join(found))
    if band and not band.get("strict_count") and len([s for s in transcript.iter_segments() if isinstance(s, DisfluencySegment)]) == band["max_count"] + 1:
        rows.append({"name": "disfluency_over_by_one", "status": "flag", "detail": "one disfluency over the band (tolerated)"})
    if speaker_gender:
        for f in flags(transcript, speaker_gender):
            rows.append({"name": f.split(":")[0], "status": "flag", "detail": f})
    return rows
