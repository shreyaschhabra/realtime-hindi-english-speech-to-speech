"""Rule-based Hindi/Hinglish cues for the hard-case gates (1 Nov 2026). No model: normalisation, word and phrase lexicons, and a few
syntactic patterns, written to avoid rejecting correct transcripts:

- negation: strong negators (नहीं, मत, न/ना used as a negator, कभी नहीं, बिना, नो, नॉट ...) and lexical negation (मना, इनकार, नामंज़ूर, खारिज,
  असफल ...). न / ना at the end of a clause or before ? is the tag particle ("है ना?", "आइए न"), not a negation.
- counterfactual conditions ("अगर पैसे आते तो मैं रुकता"): a condition that is not met, though it has no negation word.
- refusal and confirmation: words and phrases in Hindi and English, plus negated first-person future verbs (नहीं लूँगा).
- approximation and relative time: cue words before or after a value, or inside it.
"""
from __future__ import annotations

import re
import unicodedata

_PUNCT = re.compile(r"[।?!,;:\"'“”‘’()\[\]{}…\-–—॰]")


def norm(text: str) -> str:
    """NFC; nukta, chandrabindu and ZWJ folded; punctuation turned into spaces."""
    t = unicodedata.normalize("NFC", text).replace("‍", "").replace("ँ", "ं").replace("़", "")
    return " ".join(_PUNCT.sub(" ", t).split())


def tokens(text: str) -> list[str]:
    return norm(text).split()


def _n(words) -> set[str]:
    return {norm(w) for w in words}


CORE_NEG = _n(["नहीं", "नही", "नहिं", "नहीँ", "मत", "नॉट", "नेवर"])  # negate the claim itself; an affirmed claim must have none
STRONG_NEG = CORE_NEG | _n(["बिना", "बगैर", "बग़ैर", "नो", "नथिंग", "कतई", "हरगिज़"])  # also count for a negated claim
LEXICAL_NEG = _n(["मना", "इनकार", "इंकार", "नामंज़ूर", "नामंजूर", "खारिज", "ख़ारिज", "रद्द", "कैंसल", "रिजेक्ट", "असफल", "नाकाम", "गैरहाज़िर",
                  "अनुपस्थित"])
NEG_PHRASES = [norm(p) for p in ("कभी नहीं", "बिल्कुल नहीं", "बिलकुल नहीं", "ज़रा भी नहीं", "बिल्कुल भी नहीं", "एक भी नहीं", "कुछ भी नहीं",
                                  "नॉट इंटरेस्टेड", "न तो", "नहीं तो")]
PARTICLE_NA = _n(["न", "ना"])


def negation_cues(text: str, lexical: bool = True, core_only: bool = False) -> list[str]:
    """Negation cues in ``text``. ``lexical`` adds words that negate by meaning (मना, इनकार ...). ``core_only`` keeps only cues that
    negate the claim (नहीं, मत, negator न/ना, नॉट): बिना दिक्कत के or नो प्रॉब्लम does not make an affirmed claim negated."""
    toks = tokens(text)
    out = [t for t in toks if t in (CORE_NEG if core_only else STRONG_NEG)]
    joined = " " + " ".join(toks) + " "
    if not core_only:
        out += [p for p in NEG_PHRASES if f" {p} " in joined]
    raw = unicodedata.normalize("NFC", text)
    for i, t in enumerate(toks):
        if t in PARTICLE_NA:
            # a particle when it ends the clause or comes right before ? (है ना?, आइए न); a negator when a word follows it in the same clause
            after = toks[i + 1] if i + 1 < len(toks) else None
            pos = _nth_token_end(raw, i)
            ends_clause = after is None or (pos is not None and re.match(r"\s*[?।!,]", raw[pos:]) is not None)
            if not ends_clause:
                out.append(t)
    if lexical:
        out += [t for t in toks if t in LEXICAL_NEG]
    return out


def _nth_token_end(raw: str, n: int) -> int | None:
    count = -1
    for m in re.finditer(r"[^\s।?!,;:]+", raw):
        count += 1
        if count == n:
            return m.end()
    return None


def is_counterfactual(antecedent: str, consequent: str) -> bool:
    """अगर पैसे आते तो मैं रुकता / अगर वह समय पर पहुँचती तो ...: an imperfective participle (-ता/-ती/-ते, or होता) in the if-clause
    and a then-clause: Hindi's way of saying the condition was not met."""
    a, c = tokens(antecedent), tokens(consequent)
    if not a or not c or set(a) & PRESENT_AUX:  # अगर आप भेजते हैं तो ... is a real (habitual) condition, not a counterfactual
        return False
    part = lambda ws: [w for w in ws if w.endswith(("ता", "ती", "ते")) and len(w) > 2 and w not in NOT_VERBS]  # noqa: E731
    return bool(part(a)) and bool(part(c))  # both clauses: अगर पैसे आते तो मैं रुक जाता


PRESENT_AUX = _n(["है", "हैं", "हो", "हूँ", "हूं", "था", "थी", "थे", "गा", "गी", "गे"])
NOT_VERBS = _n(["खाते", "खाता", "रास्ते", "रास्ता", "वास्ते", "बातें", "पता", "माता", "पिता", "जनता", "कलकत्ता", "लता", "सीता", "गीता",
                "कोलकाता", "ता", "पत्ते", "रिश्ते", "रिश्ता", "नाश्ता", "नाश्ते", "सस्ता", "सस्ते", "सस्ती", "बस्ता", "दस्ते", "हफ़्ते",
                "हफ्ते", "चौराहे", "भत्ता", "भत्ते", "पत्ता", "जूते", "जूता", "कुत्ता", "कुत्ते", "छाता", "छाते", "आते-जाते", "रुपए"])


REFUSE = _n(["नहीं", "नही", "मना", "इनकार", "इंकार", "रहने", "नामंज़ूर", "नामंजूर", "नो", "नॉट", "कैंसल", "रद्द", "रिजेक्ट", "माफ़", "माफ"])
REFUSE_PHRASES = [norm(p) for p in ("नहीं चाहिए", "रहने दीजिए", "रहने दो", "ज़रूरत नहीं", "जरूरत नहीं", "नॉट इंटरेस्टेड", "बिल्कुल नहीं",
                                     "मुझे नहीं", "नहीं लूँगा", "नहीं लूँगी", "नहीं करूँगा", "नहीं करूँगी", "नहीं दूँगा", "नहीं दूँगी", "नहीं मानूँगा",
                                     "नहीं मानूँगी", "मंज़ूर नहीं", "मंजूर नहीं", "नहीं चलेगा")]
CONFIRM = _n(["हाँ", "हां", "ठीक", "पक्का", "बिलकुल", "बिल्कुल", "यस", "ओके", "श्योर", "डन", "कन्फ़र्म", "कन्फर्म", "मंज़ूर", "मंजूर",
              "ज़रूर", "जरूर", "चलेगा", "फ़ाइनल", "फाइनल", "डील"])  # bare जी and सही are left out: almost every clip has them
CONFIRM_PHRASES = [norm(p) for p in ("ठीक है", "जी हाँ", "हाँ जी", "कर दीजिए", "हो जाएगा", "सही है", "पक्का है", "मंज़ूर है", "चलेगा")]


def act_cues(text: str, act: str) -> list[str]:
    toks = tokens(text)
    joined = " " + " ".join(toks) + " "
    if act == "refuse":
        return [t for t in toks if t in REFUSE] + [p for p in REFUSE_PHRASES if f" {p} " in joined]
    return [t for t in toks if t in CONFIRM] + [p for p in CONFIRM_PHRASES if f" {p} " in joined]


APPROX_BEFORE = [norm(p) for p in ("करीब", "क़रीब", "लगभग", "तकरीबन", "तक़रीबन", "यही कोई", "कोई", "अराउंड", "अप्रॉक्स", "अंदाज़न", "अंदाजन",
                                    "आसपास", "मोटा मोटी", "करीब करीब", "लगभग लगभग", "ज़्यादा से ज़्यादा", "कम से कम", "ऊपर")]
APPROX_AFTER = [norm(p) for p in ("के आसपास", "के करीब", "के लगभग", "के ऊपर", "से ज़्यादा", "से ज्यादा", "से कम", "से ऊपर", "तक", "के अंदर",
                                   "के भीतर", "के बाद", "से पहले", "के आस पास", "के अराउंड", "ऊपर नीचे", "के लगभग")]
RELATIVE_DATE = _n(["आज", "कल", "परसों", "अगले", "पिछले", "इस", "आने", "बीते", "टुडे", "टुमॉरो", "टुमारो", "येस्टरडे", "नेक्स्ट", "लास्ट", "दिस"])


def approximate_around(before: str, inside: str, after: str) -> list[str]:
    """Cues that make a value approximate or relative, said before it, inside its words, or after it."""
    b, i, a = " " + norm(before) + " ", " " + norm(inside) + " ", " " + norm(after) + " "
    out = [p for p in APPROX_BEFORE if b.rstrip().endswith(" " + p) or i.lstrip().startswith(p + " ")]
    out += [p for p in APPROX_AFTER if a.lstrip().startswith(p + " ") or i.rstrip().endswith(" " + p)]
    return out
