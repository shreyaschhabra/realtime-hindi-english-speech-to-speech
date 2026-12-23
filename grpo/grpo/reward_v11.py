"""Reward v1.1 CANDIDATE: reward v1 (grpo/reward.py, frozen at db29bb7) plus name precision.

v1 only rewards names and numbers of the reference that appear in the output (recall), so a wrong or
invented name in the output costs nothing (e.g. "Aadhaar update" for a birth-registration clip).
v1.1 multiplies the entity term by name precision: the share of capitalised words in the output (same
rule as v1) that are allowed. Invented names can only lower the score. Allowed = words of the reference, Latin words already in the Hindi
transcript (code mixing), a Hindi word with the same consonant skeleton (rough transliteration, so
"Rasoi" passes for रसोई), and a short list of honorifics and common words.

Known limits: a wrong name written in lowercase is not seen (the cheat suite keeps that case);
skeleton matching is crude, so a wrong name can pass by chance and a valid one can fail.
Everything else is v1 unchanged.
"""
import re

import reward as R
from reward import *  # noqa: F401,F403  (same helpers; score is replaced below)

ALLOWED = {"mr", "mrs", "ms", "dr", "sir", "madam", "ji", "sahib", "india", "indian", "hindi", "english",
           "god", "lord", "okay", "ok", "hello", "rupees", "rs", "january", "february", "march", "april",
           "may", "june", "july", "august", "september", "october", "november", "december", "monday",
           "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}

# Devanagari consonant -> Latin consonant class (vowels and signs dropped)
DEV = {}
for letters, latin in [("कक़", "k"), ("खख़", "k"), ("गग़", "g"), ("घ", "g"), ("चछ", "c"), ("जज़झ", "j"),
                       ("टठतथ", "t"), ("डड़ढढ़दध", "d"), ("णन", "n"), ("पफ", "p"), ("फ़", "f"), ("बभ", "b"),
                       ("म", "m"), ("य", "y"), ("रऱ", "r"), ("लळ", "l"), ("वव़", "v"), ("शषस", "s"), ("ह", "h"),
                       ("ङञ", "n"), ("ं", "n")]:
    for ch in letters:
        DEV[ch] = latin
DEV.pop("\u093c", None)  # nukta is a separate character in decomposed text: never a consonant
LAT = [("sh", "s"), ("ch", "c"), ("kh", "k"), ("gh", "g"), ("th", "t"), ("dh", "d"), ("ph", "p"), ("bh", "b"),
       ("jh", "j"), ("w", "v"), ("z", "j"), ("q", "k"), ("x", "ks"), ("c", "k")]


COMMON = set()  # words that are usually lowercase in the reference corpus; load_common() fills it


def load_common(path):
    """JSON list of common lowercase words (built from reference translations by build_common)."""
    import json
    COMMON.clear()
    COMMON.update(json.load(open(path)))


def build_common(texts, min_count=3, min_lower_share=.5):
    lower, total = {}, {}
    for text in texts:
        for w in re.findall(r"[A-Za-z]+", text):
            k = w.lower()
            total[k] = total.get(k, 0) + 1
            if w.islower():
                lower[k] = lower.get(k, 0) + 1
    return sorted(k for k, n in lower.items() if n >= min_count and n / total[k] >= min_lower_share)


def dev_skeleton(word):
    return "".join(DEV.get(ch, "") for ch in word)


def lat_skeleton(word):
    w = word.lower()
    for a, b in LAT:
        w = w.replace(a, b)
    w = w.replace("c", "k")
    return re.sub(r"[aeiouhy]", "", w)


def norm(skeleton):
    """Merge sounds that romanise inconsistently and collapse doubled letters."""
    s = skeleton.replace("h", "").replace("c", "k").replace("y", "").replace("r", "d").replace("v", "b")
    return re.sub(r"(.)\1+", r"\1", s)


def near(a, b):
    """Edit distance at most 1 (for skeletons of 3 or more letters), else equal."""
    if a == b:
        return True
    if min(len(a), len(b)) < 3 or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[i + 1:] == b[i + 1:] or a[i + 1:] == b[i:] or a[i:] == b[i + 1:]


def allowed_names(ref_text, hindi_words):
    tokens = {re.sub(r"'s$", "", t) for t in R.toks(ref_text)} | set(R.toks(ref_text))
    latin = {w.lower() for h in hindi_words for w in re.findall(r"[A-Za-z]+", h)}
    skeletons = {norm(dev_skeleton(h)) for h in hindi_words}
    skeletons.discard("")
    return tokens | latin | ALLOWED | COMMON, skeletons


def name_precision(hyp_text, ref_text, hindi_words):
    """(share of output names that are allowed, list of names that are not); None if no names.

    Not checked: acronyms (2-6 capitals, the Hindi spells them out), possessive 's is removed first.
    """
    words, skeletons = allowed_names(ref_text, hindi_words)
    raw = re.findall(r"[A-Za-z][A-Za-z'.]*", hyp_text)
    acronyms = {w.replace(".", "").lower() for w in raw if 2 <= len(w.replace(".", "")) <= 6 and w.replace(".", "").isupper()}
    names = []
    for sent in re.split(r"(?<=[.?!])\s+", hyp_text):
        for i, w in enumerate(sent.split()):
            if i == 0 or not w[:1].isupper():
                continue
            for part in re.findall(r"[A-Za-z]+", re.sub(r"['\u2019]s\b", "", w)):  # "Chittorgarh-based", "Ram's"
                if len(part) > 1 and part[0].isupper() and part != "I":
                    names.append(part.lower())
    names = [n for n in names if n not in acronyms and n not in COMMON and n not in ALLOWED]  # ordinary words never count,
    if not names:                                                                    # so they cannot dilute invented ones
        return None, []
    bad = [n for n in names if n not in words and not any(near(norm(lat_skeleton(n)), k) for k in skeletons)]
    return 1 - len(bad) / len(names), bad


def score(clip, words, times, ended=True):
    """Reward v1 with the entity term multiplied by name precision: invented names can only lower it."""
    s = R.score(clip, words, times, ended)
    ref_text = " ".join(x["en_text"] for x in clip["sentences"])
    prec, bad = name_precision(" ".join(words), ref_text, [w["w"] for w in clip["hi_words"]])
    s["entity_parts"] = dict(s["entity_parts"])
    s["invented_names"] = bad
    if prec is None or prec == 1:
        return s
    quality = (1 - R.ALPHA) * s["final"] + R.ALPHA * s["prefix"]
    used = s["entity"] if s["entity"] is not None else quality
    s["entity_parts"]["name_precision"] = prec
    s["entity"] = used * prec
    s["total"] += R.W_ENTITY * (s["entity"] - used)
    return s
