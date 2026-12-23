"""Mechanical checks on one written transcript against its planned slot. Plain code: no model, no network, no judge.

What is checked (error codes in brackets):
- Level-1 format: Devanagari only, no digits, Latin, hyphens, brackets or symbols; every sentence ends with । ? or ! [format_chars,
  format_marks]; English-origin words only in their canonical spelling [english_spelling]; no number word outside an entity [stray_number].
- Entities: the planned entities are present and annotated exactly, the count and the class coverage rules hold [entity_set, entity_count,
  entity_missing, coverage_*].
- Length: word count inside the slot's range; predicted duration in its band [length_words, length_band].
- Reader-friendliness: sentence and unbroken-stretch limits, number-word runs, tongue-twisters, triple repeats [reader_*].
- Language purity and safety: no word from the other-language marker list, no banned term [other_language, banned_term].
- Speaker gender agreement on first-person verb forms [gender_agreement].
- The planned phenomenon is present with a well-formed marker [phenomenon_*]. Code proves the MARKER STRUCTURE (cue words, positions, the
  abandoned value not standing as fact, the decisive verb in the last words), never the MEANING; a human sample is the only proof of meaning.

Not checked here (stated openly): spoken-ness against real speech (needs the style card, step R2: only metrics are returned), age-appropriate
vocabulary, naturalness, whether a value is plausible, and anything about audio.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Literal

from pydantic import Field

from recpipe.config import Contract, PipelineConfig
from recpipe.lexicon import Lexicons, VerbPair
from recpipe.planner import ClipSlot
from recpipe.spelling import DigitReader, HindiNumerals
from recpipe.taxonomy import Taxonomy

DEV_LETTERS = "ऀ-ॣॱ-ॿ"  # Devanagari letters and signs, without danda marks and without digits
ALLOWED_PUNCTUATION = "।,?! "
BAD_CHAR = re.compile(rf"[^{DEV_LETTERS}{re.escape(ALLOWED_PUNCTUATION)}]")
SENTENCE_MARKS = "।?!"

NEGATION_WORDS = frozenset({"नहीं", "नही", "न", "ना", "मत", "बिना"})
CONDITION_STARTERS = frozenset({"अगर", "यदि", "जब", "जैसे", "वरना", "वर्ना"})
CONFIRM_REFUSE_WORDS = frozenset({"हाँ", "ठीक", "पक्का", "कन्फर्म", "मंज़ूर", "स्वीकार", "मना", "इनकार", "रद्द", "चाहिए", "तैयार", "मान"})
REPAIR_CUES = frozenset({"नहीं", "मतलब", "सॉरी", "माफ़", "रुकिए", "दरअसल", "बल्कि", "ओह", "या"})
APPROX_CUES = frozenset({"करीब", "लगभग", "आसपास", "अगले", "पिछले", "परसों", "कल", "बाद", "पहले"})

MASC_FORMS = frozenset("रहा गया आया करता जाता चाहता सकता चुका होता लेता देता बैठा खड़ा सोया उठा भेजता बोलता पूछता कहता देखता मिलता रुका थका फँसा पहुँचा निकला".split())
FEM_FORMS = frozenset("रही गई आई करती जाती चाहती सकती चुकी होती लेती देती बैठी खड़ी सोई उठी भेजती बोलती पूछती कहती देखती मिलती रुकी थकी फँसी पहुँची निकली".split())
HOON = frozenset({"हूँ", "हूं"})

# Number words. STRICT excludes एक and दो (also ordinary words: 'एक बार', 'दो') so they never count as a stray number by themselves.
_FRACTIONS = {"डेढ़", "ढाई", "सवा", "साढ़े", "पौने", "पौन", "आधा", "आधी", "पाव", "दशमलव"}
_SCALES = {"सौ", "हज़ार", "लाख", "करोड़"}
_DIGIT_NAMES = set(DigitReader.HINDI) | set(DigitReader.ENGLISH) | {"डबल"}
_TENS_TEENS = set(DigitReader.EN_TEENS) | {w for w in DigitReader.EN_TENS if w}
_HINDI_WORDS = set(HindiNumerals.ONES_TO_99)
NUMBER_WORDS_STRICT = frozenset((_HINDI_WORDS - {"एक", "दो"}) | _SCALES | _FRACTIONS | (_DIGIT_NAMES - {"एक", "दो"}) | _TENS_TEENS)
NUMBER_WORDS_RUN = frozenset(NUMBER_WORDS_STRICT | {"एक", "दो"})
LETTER_NAMES = frozenset(DigitReader.LETTERS.values())
DIGIT_NAMES_ALL = frozenset(_DIGIT_NAMES)

# Systematic alternative spellings of English-origin words (a variant is flagged when it is not itself a canonical spelling).
_VARIANT_RULES = [("ंट", "न्ट"), ("ंड", "न्ड"), ("ंक", "न्क"), ("ंग", "न्ग"), ("ंच", "न्च"), ("ंज", "न्ज"), ("ंत", "न्त"), ("ंद", "न्द"),
                  ("ंप", "म्प"), ("ंब", "म्ब"), ("ंभ", "म्भ"), ("ज़", "ज"), ("फ", "फ़"), ("ऑ", "ओ"), ("ऑ", "आ"), ("ॉ", "ो"), ("ॉ", "ा"), ("ँ", "ं")]


class ExpectedEntity(Contract):
    cls: str
    surface: str = Field(min_length=1)


class ClipSpec(Contract):
    """What the transcript must satisfy: the planned slot, the exact entity surfaces chosen for it, and the scenario's verb pair."""

    slot: ClipSlot
    entities: tuple[ExpectedEntity, ...]
    verb_pair_id: str | None = None
    verb_side: str | None = None  # 'a' or 'b': which verb of the pair the decisive sentence must end with (planned by code)
    target: ExpectedEntity | None = None  # the entity the phenomenon is about (for a self-correction: the final value)
    abandoned: ExpectedEntity | None = None  # a self-correction's wrong value, drawn by code, never annotated as an entity
    fact_ids: tuple[str, ...] = ()


class ScriptEntity(Contract):
    cls: str
    surface: str


class Marker(Contract):
    """Where the writer says the phenomenon is. Fields used depend on ``type``."""

    type: str
    span: str = ""
    abandoned: str | None = None
    final: str | None = None
    subject: str | None = None
    object: str | None = None
    verb: str | None = None
    sentence: str | None = None
    pair_id: str | None = None
    side: str | None = None


class Script(Contract):
    clip_id: str
    text: str
    entities: tuple[ScriptEntity, ...]
    phenomenon: Marker


class Issue(Contract):
    code: str
    severity: Literal["error", "warning"]
    message: str


class CheckResult(Contract):
    clip_id: str
    issues: tuple[Issue, ...]
    metrics: dict[str, Any]

    @property
    def errors(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == "error")

    @property
    def ok(self) -> bool:
        return not self.errors


def tokens(text: str) -> list[str]:
    return re.sub(r"[।?!,]", " ", text).split()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.findall(rf"[^{SENTENCE_MARKS}]+[{SENTENCE_MARKS}]*", text) if s.strip()]


def _boundary(piece: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![{DEV_LETTERS}]){re.escape(piece)}(?![{DEV_LETTERS}])")


def occurrences(text: str, piece: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _boundary(piece).finditer(text)] if piece else []


def _starts_at_word(text: str, stem: str) -> bool:
    return re.search(rf"(?<![{DEV_LETTERS}]){re.escape(stem)}", text) is not None


def spelling_variants(english_words: dict[str, str]) -> dict[str, str]:
    """Map every systematic alternative spelling to its canonical spelling, leaving out variants that are canonical for another word."""
    canonical = set(english_words.values())
    out: dict[str, str] = {}
    for word in canonical:
        frontier = {word}
        for _ in range(2):  # up to two substitutions
            nxt = set()
            for w in frontier:
                for a, b in _VARIANT_RULES:
                    for x, y in ((a, b), (b, a)):
                        start = 0
                        while (i := w.find(x, start)) != -1:
                            nxt.add(w[:i] + y + w[i + len(x):])
                            start = i + 1
            frontier = nxt - {word}
            for v in frontier:
                if v not in canonical:
                    out.setdefault(v, word)
    return out


def lexicon_tokens(lex: Lexicons) -> set[str]:
    """Every word that appears in the name, place, organisation and product lexicons (ordinary Hindi words and proper names)."""
    words: set[str] = {f.name for f in lex.first_names} | {s for s, _ in lex.surnames}
    for t in lex.towns:
        words.update(tokens(t.name))
    for phrase in (*lex.landmarks, *(o.name for o in lex.orgs), *(p for _, p in lex.products)):
        words.update(tokens(phrase))
    return words


class TranscriptChecker:
    def __init__(self, cfg: PipelineConfig, taxonomy: Taxonomy, lexicons: Lexicons) -> None:
        self._cfg = cfg
        self._tax = taxonomy
        self._lex = lexicons
        self._classes = {c.id: c for c in taxonomy.entity_classes}
        # A systematic variant that is also an ordinary word in our own lexicons (बोस, माल) is not an English misspelling.
        self._variants = {v: c for v, c in spelling_variants(lexicons.english_words).items() if v not in lexicon_tokens(lexicons)}
        self._markers = lexicons.other_language_markers
        self._banned = frozenset(lexicons.banned_terms)
        self._english_spellings = frozenset(lexicons.english_words.values())
        self._pairs: dict[str, VerbPair] = {p.id: p for p in lexicons.verb_pairs}
        self._bands = {b.name: b for b in cfg.duration_bands}

    # ---- public --------------------------------------------------------------------------------------------------- #

    def check(self, spec: ClipSpec, script: Script) -> CheckResult:
        issues: list[Issue] = []

        def add(code: str, message: str, severity: Literal["error", "warning"] = "error") -> None:
            issues.append(Issue(code=code, severity=severity, message=message))

        if script.clip_id != spec.slot.clip_id:
            add("clip_id", f"script is for {script.clip_id!r}, slot is {spec.slot.clip_id!r}")
        text = script.text
        format_ok = self._format(text, add)
        if format_ok:
            self._words(spec, script, add)
            self._entities(spec, script, add)
            self._reader(spec, script, add)
            self._purity(text, add)
            self._gender(spec, text, add)
            self._phenomenon(spec, script, add)
            self._length(spec, text, add)
        return CheckResult(clip_id=script.clip_id, issues=tuple(issues), metrics=self.metrics(text, spec))

    def metrics(self, text: str, spec: ClipSpec | None = None) -> dict[str, Any]:
        """Style numbers for later comparison with real speech (no pass or fail yet; the style card is step R2)."""
        toks = tokens(text)
        sents = split_sentences(text)
        repeats = sum(1 for a, b in zip(toks, toks[1:]) if a == b)
        segments = [len(tokens(s)) for s in re.split(r"[,।?!]", text) if s.strip()]
        out: dict[str, Any] = {
            "words": len(toks), "sentences": len(sents), "words_per_sentence": round(len(toks) / len(sents), 2) if sents else 0.0,
            "longest_segment_words": max(segments) if segments else 0, "english_share": round(sum(t in self._english_spellings for t in toks) / len(toks), 3) if toks else 0.0,
            "repeat_per_100": round(100 * repeats / len(toks), 2) if toks else 0.0, "questions": sum(s.endswith("?") for s in sents)}
        if spec is not None:
            out["predicted_seconds"] = round(len(toks) / self._cfg.words.per_second, 1)
        return out

    # ---- format --------------------------------------------------------------------------------------------------- #

    def _format(self, text: str, add: Any) -> bool:
        ok = True
        bad = sorted(set(BAD_CHAR.findall(text)))
        if bad:
            kinds = []
            if any(c.isdigit() or "०" <= c <= "९" for c in bad):
                kinds.append("digits")
            if any(c.isascii() and c.isalpha() for c in bad):
                kinds.append("Latin letters")
            if "-" in bad or "‐" <= max(bad) <= "―":
                kinds.append("hyphens")
            add("format_chars", f"characters not allowed ({', '.join(kinds) or 'symbols or brackets'}): {''.join(bad)!r}")
            ok = False
        if "।।" in text or re.search(r"[?!।][?!।]", text):
            add("format_marks", "two sentence marks in a row")
            ok = False
        if not text.strip() or text[-1] not in SENTENCE_MARKS:
            add("format_marks", "the transcript must end with ।, ? or !")
            ok = False
        if "  " in text or text != text.strip() or "\n" in text:
            add("format_chars", "extra spaces or line breaks")
            ok = False
        if re.search(r"[,]\s*[।?!]", text) or re.search(r"(^|[।?!,])\s*,", text):
            add("format_marks", "a comma next to a sentence mark or at the start")
            ok = False
        return ok

    def _words(self, spec: ClipSpec, script: Script, add: Any) -> None:
        toks = tokens(script.text)
        for t in toks:
            if t in self._variants and t not in self._english_spellings:
                add("english_spelling", f"{t!r} is not the canonical spelling; use {self._variants[t]!r}")
        masked = self._entity_mask(script)
        for start, token in self._token_spans(script.text):
            if token in NUMBER_WORDS_STRICT and not any(a <= start < b for a, b in masked):
                add("stray_number", f"number word {token!r} outside any annotated entity")
                break

    # ---- entities ------------------------------------------------------------------------------------------------- #

    def _entity_mask(self, script: Script) -> list[tuple[int, int]]:
        """Where number words are allowed: inside annotated entities, and inside the abandoned value of a self-correction."""
        spans: list[tuple[int, int]] = []
        for e in script.entities:
            spans.extend(occurrences(script.text, e.surface))
        if script.phenomenon.type == "self_correction" and script.phenomenon.abandoned:
            spans.extend(occurrences(script.text, script.phenomenon.abandoned))
        return spans

    @staticmethod
    def _token_spans(text: str) -> list[tuple[int, str]]:
        return [(m.start(), m.group()) for m in re.finditer(rf"[{DEV_LETTERS}]+", text)]

    def _entities(self, spec: ClipSpec, script: Script, add: Any) -> None:
        slot = spec.slot
        want = Counter((e.cls, e.surface) for e in spec.entities)
        got = Counter((e.cls, e.surface) for e in script.entities)
        if len(spec.entities) != slot.entity_count:
            add("entity_count", f"the spec lists {len(spec.entities)} entities but the slot plans {slot.entity_count}")
        if len(script.entities) != slot.entity_count:
            add("entity_count", f"the script annotates {len(script.entities)} entities, the slot plans {slot.entity_count}")
        if want != got:
            missing, extra = want - got, got - want
            add("entity_set", f"annotated entities differ from the planned ones (missing {sorted(missing)[:3]}, extra {sorted(extra)[:3]})")
        for e in script.entities:
            if e.cls not in self._classes:
                add("entity_set", f"unknown entity class {e.cls!r}")
            if not occurrences(script.text, e.surface):
                add("entity_missing", f"annotated {e.cls} {e.surface!r} does not appear in the text as a whole phrase")
        classes = Counter(e.cls for e in script.entities)
        cov = self._cfg.coverage
        if len(classes) < cov.min_distinct_classes:
            add("coverage_classes", f"{len(classes)} entity classes, at least {cov.min_distinct_classes} needed")
        if classes and max(classes.values()) / sum(classes.values()) > cov.max_class_share:
            add("coverage_share", f"one class is {max(classes.values())} of {sum(classes.values())} entities, above {cov.max_class_share:.0%}")
        if sum(n for c, n in classes.items() if c in self._classes and self._classes[c].numeric) < cov.min_numeric_entities:
            add("coverage_numeric", "no numeric entity")
        if slot.digit_string and not (classes["phone"] or classes["account_id"]):
            add("coverage_digit_string", "the slot needs a phone or account number entity")
        if slot.person_or_org and not (classes["person"] or classes["org"]):
            add("coverage_person_org", "the slot needs a person or organisation entity")
        if not slot.digit_string and (classes["phone"] or classes["account_id"]) and slot.phenomenon != "dictation":
            add("coverage_digit_string", "a phone or account number appears but the slot did not plan one", "warning")

    # ---- length --------------------------------------------------------------------------------------------------- #

    def _length(self, spec: ClipSpec, text: str, add: Any) -> None:
        slot = spec.slot
        n = len(tokens(text))
        if not slot.word_min <= n <= slot.word_max:
            add("length_words", f"{n} words, the slot allows {slot.word_min} to {slot.word_max}")
        seconds = n / self._cfg.words.per_second
        band = self._bands[slot.band]
        if not band.lo <= seconds <= band.hi:
            add("length_band", f"predicted {seconds:.1f} s at {self._cfg.words.per_second} words per second, band {band.lo:g} to {band.hi:g} s", "warning")

    # ---- reader-friendliness -------------------------------------------------------------------------------------- #

    def _reader(self, spec: ClipSpec, script: Script, add: Any) -> None:
        rt = self._cfg.reader_text
        text = script.text
        for s in split_sentences(text):
            n = len(tokens(s))
            if n > rt.max_sentence_words:
                add("reader_sentence", f"a sentence of {n} words (limit {rt.max_sentence_words})")
        for seg in re.split(r"[,।?!]", text):
            if seg.strip() and len(tokens(seg)) / self._cfg.words.per_second > rt.max_unbroken_sentence_seconds:
                add("reader_unbroken", f"{len(tokens(seg))} words without a comma or mark, over {rt.max_unbroken_sentence_seconds:g} s of reading")
                break
        toks = tokens(text)
        run = best = 0
        for t in toks:
            run = run + 1 if t in NUMBER_WORDS_RUN else 0
            best = max(best, run)
        if best > rt.max_consecutive_number_words:
            add("reader_number_run", f"{best} number words in a row (limit {rt.max_consecutive_number_words})")
        for i in range(len(toks) - 3):
            if len({t[0] for t in toks[i:i + 4]}) == 1 and all(t not in NUMBER_WORDS_RUN for t in toks[i:i + 4]):
                add("reader_twister", f"four words in a row starting with the same letter: {' '.join(toks[i:i + 4])!r}")
                break
        marker_words = set(tokens(script.phenomenon.span)) if script.phenomenon.type == "self_correction" else set()
        for i in range(len(toks) - 2):
            if toks[i] == toks[i + 1] == toks[i + 2] and toks[i] not in marker_words:
                add("reader_triple", f"{toks[i]!r} three times in a row")
                break
        for e in spec.entities:
            if e.cls in ("phone", "account_id"):
                digits = sum(w in NUMBER_WORDS_RUN or w in DIGIT_NAMES_ALL for w in tokens(e.surface))
                if digits > rt.max_digit_string_length + 6:  # grouped styles use fewer words than digits; this only catches runaways
                    add("reader_digit_length", f"entity {e.surface!r} reads out {digits} number words")

    # ---- purity and safety ---------------------------------------------------------------------------------------- #

    def _purity(self, text: str, add: Any) -> None:
        for t in tokens(text):
            if t in self._markers:
                add("other_language", f"{t!r} is a {self._markers[t]} word; use standard Hindi")
                break
        for t in tokens(text):
            if t in self._banned:
                add("banned_term", f"{t!r} is on the banned list")
                break

    def _gender(self, spec: ClipSpec, text: str, add: Any) -> None:
        gender = spec.slot.gender
        wrong = FEM_FORMS if gender == "male" else MASC_FORMS
        label = "feminine" if gender == "male" else "masculine"
        for s in split_sentences(text):
            toks = tokens(s)
            for a, b in zip(toks, toks[1:]):
                if a in wrong and b in HOON:
                    add("gender_agreement", f"{label} first-person form {a!r} {b!r} for a {gender} speaker")
                    return
            if "मैं" in toks:
                for a, b in zip(toks, toks[1:]):
                    if a in wrong and b in ("था", "थी"):
                        add("gender_agreement", f"{label} form {a!r} {b!r} next to मैं for a {gender} speaker", "warning")
                        return

    # ---- phenomena ------------------------------------------------------------------------------------------------ #

    def _phenomenon(self, spec: ClipSpec, script: Script, add: Any) -> None:
        slot, m, text = spec.slot, script.phenomenon, script.text
        if m.type != slot.phenomenon:
            add("phenomenon_type", f"the script marks {m.type!r} but the slot plans {slot.phenomenon!r}")
            return
        if m.type == "none":
            return
        span = m.span
        if m.type != "decisive_final_verb" and (not span or not occurrences(text, span)):
            add("phenomenon_span", "the marked span is empty or not found in the text")
            return
        words = set(tokens(span))
        t = m.type
        target = spec.target
        if target is not None and t in ("condition", "approximate_or_relative", "dictation", "negation") and not occurrences(span, target.surface):
            add("phenomenon_target", f"the marked span must contain the planned entity {target.surface!r}")
        if t == "negation":
            if not words & NEGATION_WORDS:
                add("phenomenon_negation", "no negation word in the marked span")
        elif t == "condition":
            if not words & CONDITION_STARTERS or not (words & {"तो", "वरना", "वर्ना"}):
                add("phenomenon_condition", "the span needs a condition word (अगर, यदि, जब ...) and a consequence word (तो, वरना)")
        elif t == "self_correction":
            self._self_correction(spec, script, add)
        elif t == "refusal_or_confirmation":
            if not words & CONFIRM_REFUSE_WORDS:
                add("phenomenon_refusal", "no confirming or refusing word in the marked span")
        elif t == "role_swap":
            self._role_swap(script, add)
        elif t == "decisive_final_verb":
            self._decisive(spec, script, add)
        elif t == "approximate_or_relative" and spec.target is not None and occurrences(span, spec.target.surface):
            pass  # the planned approximate or relative expression is used as written
        elif t == "approximate_or_relative":
            toks = tokens(span)
            adjacent = any(a in NUMBER_WORDS_RUN and b in NUMBER_WORDS_RUN for a, b in zip(toks, toks[1:])) and not (set(toks) & _FRACTIONS)
            if not (words & APPROX_CUES) and "यही कोई" not in span and not adjacent:
                add("phenomenon_approximate", "no approximation or relative cue (करीब, लगभग, अगले, परसों, के बाद ... or two numbers said together)")
        elif t == "dictation" and spec.target is not None and occurrences(span, spec.target.surface):
            pass  # the planned phone or account number is being read out, in whatever digit style was planned (grouped styles have no digit names)
        elif t == "dictation":
            toks = tokens(span)
            digit_run = letter_run = d = lt = 0
            for w in toks:
                d = d + 1 if w in DIGIT_NAMES_ALL else 0
                lt = lt + 1 if w in LETTER_NAMES else 0
                digit_run, letter_run = max(digit_run, d), max(letter_run, lt)
            if digit_run < 4 and letter_run < 3:
                add("phenomenon_dictation", "the span needs at least 4 digit names or 3 letter names in a row")
        elif t == "question_vs_statement":
            if not any(s.endswith("?") for s in split_sentences(text)):
                add("phenomenon_question", "no sentence ends with a question mark")
        else:
            add("phenomenon_type", f"unknown phenomenon {t!r}")
        if slot.position is not None:
            where = occurrences(text, span)[0][0] / max(1, len(text)) if span and occurrences(text, span) else 0.5
            realized = "early" if where < 1 / 3 else "mid" if where < 2 / 3 else "late"
            if realized != slot.position:
                add("phenomenon_position", f"marked at the {realized} part, the slot asks for {slot.position}", "warning")

    def _self_correction(self, spec: ClipSpec, script: Script, add: Any) -> None:
        m, text = script.phenomenon, script.text
        if not m.abandoned or not m.final or m.abandoned == m.final:
            add("phenomenon_correction", "a self-correction needs two different values: abandoned and final")
            return
        if spec.target is not None and m.final != spec.target.surface:
            add("phenomenon_target", f"the final value is {m.final!r}, the plan chose {spec.target.surface!r}")
        if spec.abandoned is not None and m.abandoned != spec.abandoned.surface:
            add("phenomenon_target", f"the abandoned value is {m.abandoned!r}, the plan chose {spec.abandoned.surface!r}")
        ab, fin = occurrences(text, m.abandoned), occurrences(text, m.final)
        if len(ab) != 1:
            add("phenomenon_correction", f"the abandoned value appears {len(ab)} times; it must appear once, before the repair")
            return
        if not fin or fin[-1][0] <= ab[0][0]:
            add("phenomenon_correction", "the final value must come after the abandoned one")
            return
        between = tokens(text[ab[0][1]:fin[-1][0]])
        if not set(between) & REPAIR_CUES:
            add("phenomenon_correction", "no repair cue (नहीं, मतलब, सॉरी, माफ़, रुकिए, दरअसल, बल्कि ...) between the two values")
        if any(e.surface == m.abandoned for e in script.entities):
            add("phenomenon_correction", "the abandoned value is annotated as an entity; only the final value stands")
        if not any(e.surface == m.final for e in script.entities):
            add("phenomenon_correction", "the final value is not one of the annotated entities", "warning")

    def _role_swap(self, script: Script, add: Any) -> None:
        m, text = script.phenomenon, script.text
        if not (m.subject and m.object and m.verb) or m.subject == m.object:
            add("phenomenon_role", "a role swap needs a subject, an object and a verb, and the two parties must differ")
            return
        for s in split_sentences(text):
            if occurrences(s, m.subject) and occurrences(s, m.object) and occurrences(s, m.verb):
                return
        add("phenomenon_role", "subject, object and verb do not appear together in one sentence")

    def _decisive(self, spec: ClipSpec, script: Script, add: Any) -> None:
        m, text = script.phenomenon, script.text
        if not m.sentence or not occurrences(text, m.sentence.rstrip(SENTENCE_MARKS)):
            add("phenomenon_decisive", "the marked sentence is missing or not in the text")
            return
        if spec.verb_pair_id is None or m.pair_id != spec.verb_pair_id:
            add("phenomenon_decisive", f"pair {m.pair_id!r} is not the scenario's pair {spec.verb_pair_id!r}")
            return
        pair = self._pairs.get(m.pair_id)
        if pair is None or m.side not in ("a", "b"):
            add("phenomenon_decisive", "unknown verb pair or side")
            return
        if spec.verb_side is not None and m.side != spec.verb_side:
            add("phenomenon_decisive", f"the sentence is built on side {m.side!r}, the plan chose {spec.verb_side!r}")
        sentence = m.sentence.rstrip(SENTENCE_MARKS + " ")
        toks = tokens(sentence)
        if len(toks) < 10:
            add("phenomenon_decisive", f"the decisive sentence has {len(toks)} words; it needs long material before the verb (at least 10)")
        tail = " ".join(toks[-3:])
        own, other = (pair.a, pair.b) if m.side == "a" else (pair.b, pair.a)
        if not any(_starts_at_word(tail, s) for s in own.stems):
            add("phenomenon_decisive", f"none of {list(own.stems)} starts a word in the last three words {tail!r}")
        if any(_starts_at_word(tail, s) for s in other.stems):
            add("phenomenon_decisive", f"the last three words also match the opposite verb {list(other.stems)}")
        head = " ".join(toks[:-3])
        if any(_starts_at_word(head, s) for s in own.stems + other.stems):
            add("phenomenon_decisive", "a decisive verb stem also appears earlier in the sentence; the meaning must not be settled before the end", "warning")


def summarize(results: list[CheckResult]) -> dict[str, Any]:
    """Counts for a batch: pass rate and how often each error or warning code fires."""
    errors: Counter[str] = Counter()
    warnings: Counter[str] = Counter()
    for r in results:
        for i in r.issues:
            (errors if i.severity == "error" else warnings)[i.code] += 1
    ok = sum(r.ok for r in results)
    return {"clips": len(results), "ok": ok, "pass_rate": round(ok / len(results), 4) if results else 0.0, "errors": dict(errors), "warnings": dict(warnings)}


__all__ = ["lexicon_tokens", "CheckResult", "ClipSpec", "ExpectedEntity", "Issue", "Marker", "Script", "ScriptEntity", "TranscriptChecker", "occurrences", "split_sentences",
           "spelling_variants", "summarize", "tokens"]
