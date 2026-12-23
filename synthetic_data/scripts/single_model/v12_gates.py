"""v12 text gates, built from the hand review of the 31 h run (3,846 clips, 588 bad; docs in classification/ERROR_REPORT.md).
Each gate is a pure function of the spoken text (and the speaker's gender); each is switched off by SDG_<NAME>=0 (see v9_features.on).
Precision first: every rule was replayed over the 3,258 clips read as good, and only rules with (near) zero false rejects were kept.
Tried and dropped (too many false rejects on correct clips): looped 5-word runs (5 bad caught, 18 good rejected), a stutter that starts a new
subject (3 vs 4), an if-part of two bare words (1 vs 4), 'नहीं हुआ, इसलिए' (many correct clips use it). Replay result for the two kept gates:
case_agreement caught 157 of 588 bad clips and rejected 3 of 3,258 'good' ones, all 3 real errors the hand review had missed;
speaker_role caught 2 and rejected 0."""
from __future__ import annotations

import re

_DEV = r"[ऀ-ॿ]+"
_TOK = re.compile(_DEV)

# --- 1. वाला + noun + oblique postposition: "सेक्टर वाला टावर में" must be "सेक्टर वाले टावर में" (322 of 588 bad clips)
OBLIQUE = r"(?:में|पर|से|तक|को|के\s+लिए|के\s+सामने|के\s+बाद|के\s+बिना|के\s+पास|के\s+साथ|के\s+बाहर|के\s+अंदर|के\s+ऊपर|के\s+नीचे)"
# a person/agent word before वाला makes "वाला" the agent ("कैब वाला गेट पर" = the cab driver at the gate): not an error
AGENT_BEFORE = frozenset("""कैब ऑटो डिलीवरी दूध सब्ज़ी सब्जी अखबार पेपर बैंक दुकान मिस्त्री ठेकेदार नाई धोबी राइडर कूरियर ड्राइवर ट्रक बस
टैक्सी रिक्शा हॉकर फल चाय पान रेहड़ी पोस्ट डाक गैस सिलेंडर पानी टैंकर बिजली केबल इंटरनेट वाई-फ़ाई""".split())
_WALA_NOUN_POST = re.compile(r"(?<!\S)(" + _DEV + r")\s+वाला\s+(" + _DEV + r")\s+(" + OBLIQUE + r")(?![\u0900-\u097F])")
_WALA_POST = re.compile(r"वाला\s+(?:में|पर|से|तक|को|के\s+लिए|का|की|के)(?![\u0900-\u097F])")
# masculine -ा noun before a postposition (should be -े): "चचेरा भाई के सामने", "बेटा को"
_A_NOUN = r"(?:बेटा|भतीजा|भांजा|पोता|नाती|लड़का|बच्चा|चचेरा\s+भाई|बड़ा\s+भाई|छोटा\s+भाई|मँझला\s+बेटा|मंझला\s+बेटा|बड़ा\s+बेटा|छोटा\s+बेटा)"
_A_NOUN_POST = re.compile(r"(?<![\u0900-\u097F])" + _A_NOUN + r"\s+(?:को|से|में|पर|के\s+लिए|के\s+सामने|के\s+साथ)(?![\u0900-\u097F])")


def case_agreement_issues(text: str) -> list[str]:
    for m in _WALA_NOUN_POST.finditer(text):
        before, noun, post = m.group(1), m.group(2), m.group(3)
        if before in AGENT_BEFORE or noun.endswith("ने"):
            continue
        return [f"'{before} वाला {noun} {post}': before a postposition वाला becomes वाले ('{before} वाले {noun} {post}')"]
    m = _WALA_POST.search(text)
    if m:
        return [f"'{m.group(0)}': वाला cannot stand directly before a postposition; use वाले, or name the thing"]
    m = _A_NOUN_POST.search(text)
    if m:
        return [f"'{m.group(0)}': a masculine -ा noun becomes -े before a postposition (चचेरे भाई के सामने, बेटे को)"]
    return []


# --- 2. speaker gender and own family words: a man does not say मेरा पति; a woman does not say मेरी पत्नी
_MALE_SAYS = re.compile(r"(?<![\u0900-\u097F])(मेरा\s+पति|मेरे\s+पति|मेरी\s+पति|मेरी\s+बीवी\s+के\s+पति)(?![\u0900-\u097F])")
_FEMALE_SAYS = re.compile(r"(?<![\u0900-\u097F])(मेरी\s+पत्नी|मेरा\s+बीवी|मेरी\s+बीवी|मेरी\s+वाइफ़?|मेरे\s+पत्नी|मेरा\s+हसबैंड\s+की\s+पत्नी)(?![\u0900-\u097F])")


def speaker_role_issues(text: str, speaker_gender: str | None) -> list[str]:
    if speaker_gender == "male":
        m = _MALE_SAYS.search(text)
        if m:
            return [f"'{m.group(1)}': the speaker is a man; he has a wife (पत्नी), not a husband"]
    if speaker_gender == "female":
        m = _FEMALE_SAYS.search(text)
        if m:
            return [f"'{m.group(1)}': the speaker is a woman; she has a husband (पति), not a wife"]
    return []


# --- 3. a feminine possessive on a masculine thing ("आपकी डिपॉज़िट नंबर", "आपकी फ़ोन नंबर"): found in the third review (3 bad, 0 good in the 31 h run)
_POSS_MASC = re.compile(r"(?<![\u0900-\u097F])(?:आपकी|मेरी|उनकी|हमारी|तुम्हारी)\s+(?:डिपॉज़िट\s+नंबर|फ़ोन\s+नंबर|फोन\s+नंबर|नंबर|पिन|नोट|एग्रीमेंट|रिफ़ंड|इनवॉइस|चेक)(?![\u0900-\u097F])")


def possessive_issues(text: str) -> list[str]:
    m = _POSS_MASC.search(text)
    if m:
        return [f"'{m.group(0)}': a masculine word takes का / मेरा / आपका, not a feminine possessive (आपका फ़ोन नंबर)"]
    return []


# --- 4. a measure that is not a count of pieces ("पावर बयालीस पीस", "पुराना पावर एक इंच"): lens power, size and grade take no "पीस"
_QTY_PIECE = re.compile(r"(?<![\u0900-\u097F])(?:पावर|नंबर|ग्रेड|साइज़|नाप)\s+(?:[\u0900-\u097F]+\s+){0,3}पीस(?![\u0900-\u097F])")


def qty_unit_issues(text: str) -> list[str]:
    m = _QTY_PIECE.search(text)
    if m:
        return [f"'{m.group(0)}': power, number, size or grade is not counted in pieces; give a count of things (दो पीस) or drop the unit"]
    return []
