"""Spoken numbers as people say them in Hindi and Hinglish, written in Devanagari (added 1 Nov 2026).

Reads what a writer model may produce for a created value: Hindi number words, English number words (फाइव थाउज़ेंड), the two mixed
(टू हज़ार पाँच सौ), colloquial fractions (डेढ़, ढाई, सवा, साढ़े, पौने, पाव, आधा), decimals (दो दशमलव पाँच, टू पॉइंट फाइव), and ordinals in
Hindi (पहला, तीसरी, पंद्रहवीं) and English (फर्स्ट, ट्वेंटी फर्स्ट). Also English month names, weekdays and English clock words.

``parse_number(words)`` returns ``(value, rest, info)``: the number at the start of ``words``, the words after it, and
``info = {"ordinal": bool, "english": bool, "hindi": bool, "decimal": bool}``. It raises ``ValueError`` when no number starts the list.
"""
from __future__ import annotations

from decimal import Decimal

HINDI_0_99 = (
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
)
HINDI_SMALL = {w: i for i, w in enumerate(HINDI_0_99)}
HINDI_SMALL.update({"पांच": 5, "छः": 6, "छे": 6, "पन्द्रह": 15, "उनचालीस": 39, "अट्ठारह": 18, "बाइस": 22, "तेइस": 23, "पचीस": 25,
                    "सताईस": 27, "अठाईस": 28, "छतीस": 36, "चवालीस": 44, "चौअन": 54, "पंचानवे": 95,
                    # 1 Nov 2026 (140 h run): अठासी (88) was missing, plus common variant spellings
                    "अठासी": 88, "अठतीस": 38, "अड़तीस्": 38, "पाँचों": 5, "दोनों": 2, "तीनों": 3, "चारों": 4, "उनासी": 79, "उन्नासी": 79, "सतसठ": 67, "सरसठ": 67, "सतासी": 87, "सैंतालिस": 47, "इकतालिस": 41,
                    "अठानवे": 98, "अट्ठानबे": 98, "अठानबे": 98, "निन्नानवे": 99, "निन्यानबे": 99, "इक्यानबे": 91, "बानबे": 92,
                    "तिरानबे": 93, "चौरानबे": 94, "पचानबे": 95, "छियानबे": 96, "सत्तानबे": 97, "उन्नचास": 49, "उनचालिस": 39,
                    "पैंतालिस": 45, "छियालिस": 46, "अड़तालिस": 48, "बयालिस": 42, "तैंतालिस": 43, "चौवालिस": 44})
HINDI_SCALE = {"सौ": 100, "हज़ार": 1000, "हजार": 1000, "लाख": 100_000, "करोड़": 10_000_000, "करोड": 10_000_000, "अरब": 1_000_000_000}

EN_SMALL = {
    "ज़ीरो": 0, "जीरो": 0, "वन": 1, "टू": 2, "थ्री": 3, "फोर": 4, "फ़ोर": 4, "फाइव": 5, "फ़ाइव": 5, "सिक्स": 6, "सेवन": 7, "सेवेन": 7, "एट": 8, "एइट": 8, "ऐट": 8, "नाइन": 9, "नाईन": 9,
    "टेन": 10, "इलेवन": 11, "ट्वेल्व": 12, "ट्वेल्भ": 12, "थर्टीन": 13, "फोर्टीन": 14, "फ़ोर्टीन": 14, "फिफ्टीन": 15, "फ़िफ़्टीन": 15,
    "सिक्सटीन": 16, "सेवनटीन": 17, "सेवेनटीन": 17, "एटीन": 18, "नाइनटीन": 19,
    # spellings seen in the pilot or likely (1 Nov 2026)
    "सेवेंटीन": 17, "सेवन्टीन": 17, "एलेवन": 11, "इलेवेन्": 11, "सिक्स्टीन": 16, "नाइंटीन": 19, "नाइन्टीन": 19, "ऐटीन": 18, "एइटीन": 18, "फोरटीन": 14,
    "थर्टीन्": 13, "ट्वेल्भ्": 12, "ट्वेल्फ": 12, "इलेवेन": 11,
}
EN_TENS = {"ट्वेंटी": 20, "ट्वेन्टी": 20, "थर्टी": 30, "फोर्टी": 40, "फ़ोर्टी": 40, "फिफ्टी": 50, "फ़िफ़्टी": 50, "सिक्सटी": 60,
           "सेवेंटी": 70, "सेवनटी": 70, "सेवेन्टी": 70, "एटी": 80, "एट्टी": 80, "ऐटी": 80, "एइटी": 80, "सिक्स्टी": 60, "फ़िफ्टी": 50, "नाइंटी": 90, "नाइनटी": 90, "नाइन्टी": 90}
EN_SCALE = {"हंड्रेड": 100, "हन्ड्रेड": 100, "थाउज़ेंड": 1000, "थाउजेंड": 1000, "थाउज़न्ड": 1000, "मिलियन": 1_000_000, "क्रोर": 10_000_000}
SCALE = {**HINDI_SCALE, **EN_SCALE}

FRACTION_HEAD = {"डेढ़": Decimal("1.5"), "ढाई": Decimal("2.5"), "आधा": Decimal("0.5"), "आधी": Decimal("0.5"), "पाव": Decimal("0.25"),
                 "पौन": Decimal("0.75")}
DECIMAL_POINT = {"दशमलव", "पॉइंट", "प्वाइंट", "पॉइन्ट"}

HINDI_ORDINAL = {}
for _w, _n in (("पहला", 1), ("पहली", 1), ("पहले", 1), ("दूसरा", 2), ("दूसरी", 2), ("दूसरे", 2), ("तीसरा", 3), ("तीसरी", 3), ("तीसरे", 3),
               ("चौथा", 4), ("चौथी", 4), ("चौथे", 4), ("छठा", 6), ("छठी", 6), ("छठे", 6), ("छटा", 6), ("छटी", 6)):
    HINDI_ORDINAL[_w] = _n
ORDINAL_SUFFIXES = ("वाँ", "वां", "वीं", "वी", "वें", "वे", "वा")
EN_ORDINAL = {"फर्स्ट": 1, "फ़र्स्ट": 1, "सेकंड": 2, "सेकेंड": 2, "थर्ड": 3, "फोर्थ": 4, "फ़ोर्थ": 4, "फिफ्थ": 5, "फ़िफ़्थ": 5, "सिक्स्थ": 6,
              "सेवन्थ": 7, "एट्थ": 8, "एटथ": 8, "नाइंथ": 9, "नाइन्थ": 9, "टेंथ": 10, "टेन्थ": 10, "इलेवन्थ": 11, "ट्वेल्फ्थ": 12,
              "थर्टींथ": 13, "थर्टीन्थ": 13, "फोर्टींथ": 14, "फोर्टीन्थ": 14, "फिफ्टींथ": 15, "फिफ्टीन्थ": 15, "सिक्सटींथ": 16, "सिक्सटीन्थ": 16,
              "सेवनटींथ": 17, "सेवनटीन्थ": 17, "एटींथ": 18, "एटीन्थ": 18, "नाइनटींथ": 19, "नाइनटीन्थ": 19, "ट्वेंटिएथ": 20, "थर्टिएथ": 30,
              # 1 Nov 2026 (pilot): ट्वेंटीथ was not read
              "ट्वेंटीथ": 20, "ट्वेन्टीथ": 20, "ट्वेंटिथ": 20, "ट्वेंटियथ": 20, "थर्टीथ": 30, "थर्टियथ": 30, "थर्टिथ": 30,
              # 140 h run: सेवेंथ was not read; other common spellings
              "सेवेंथ": 7, "सेवेन्थ": 7, "सेवनथ": 7, "एथ": 8, "ऐट्थ": 8, "नाईंथ": 9, "इलेवेंथ": 11, "इलेवनथ": 11, "ट्वेल्थ": 12,
              "थर्टींथ्": 13, "फिफ्टीनथ": 15, "सिक्सटींथ्": 16, "सेवेंटींथ": 17, "सेवेंटीन्थ": 17, "नाइंटींथ": 19, "नाइंटीन्थ": 19,
              "फ़िफ्थ": 5, "फिफ्त": 5, "सिक्सथ": 6, "फ़ोर्थ्": 4}

HINDI_MONTHS = ("जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर")
MONTH_INDEX = {m: i + 1 for i, m in enumerate(HINDI_MONTHS)}
MONTH_INDEX.update({"फरवरी": 2, "सितम्बर": 9, "अक्तूबर": 10, "नवम्बर": 11, "दिसम्बर": 12,
                    # English month names as said in Hinglish
                    "जैनुअरी": 1, "जनुअरी": 1, "फ़ेब्रुअरी": 2, "फेब्रुअरी": 2, "फेब्रुअरि": 2, "एप्रिल": 4, "अप्रिल": 4, "मे": 5, "जुलाइ": 7,
                    "ऑगस्ट": 8, "आगस्ट": 8, "सेप्टेंबर": 9, "सेप्टेम्बर": 9, "ऑक्टोबर": 10, "अक्टोबर": 10, "नवेंबर": 11, "नोवेंबर": 11,
                    "डिसेंबर": 12, "डिसेम्बर": 12})
WEEKDAYS = {"सोमवार": "mon", "मंगलवार": "tue", "बुधवार": "wed", "गुरुवार": "thu", "बृहस्पतिवार": "thu", "वीरवार": "thu", "शुक्रवार": "fri",
            "शनिवार": "sat", "रविवार": "sun", "इतवार": "sun", "मंडे": "mon", "ट्यूज़डे": "tue", "ट्यूसडे": "tue", "वेडनेसडे": "wed", "वेन्सडे": "wed",
            "थर्सडे": "thu", "फ्राइडे": "fri", "फ़्राइडे": "fri", "सैटरडे": "sat", "संडे": "sun"}
NEXT_WORDS = {"अगले": "next", "अगला": "next", "अगली": "next", "आने": "next", "नेक्स्ट": "next", "इस": "on", "पिछले": "last",
              "पिछला": "last", "लास्ट": "last"}


def number_words() -> frozenset[str]:
    """Every word that can be part of a spoken number (used by the value-shape checks)."""
    return frozenset(HINDI_SMALL) | frozenset(SCALE) | frozenset(EN_SMALL) | frozenset(EN_TENS) | frozenset(FRACTION_HEAD) \
        | frozenset(DECIMAL_POINT) | frozenset(HINDI_ORDINAL) | frozenset(EN_ORDINAL) | {"साढ़े", "सवा", "पौने"}


def _ordinal_root(word: str) -> int | None:
    if word in HINDI_ORDINAL:
        return HINDI_ORDINAL[word]
    if word in EN_ORDINAL:
        return EN_ORDINAL[word]
    if word.endswith("थ") and len(word) > 2:  # any English ordinal spelling: cardinal + थ (सेवंथ, ट्वेल्वथ, सेवेंटीन्थ), 140 h run
        base = word[:-1].rstrip("्")
        for cand in (base, base.replace("ं", "न"), base.replace("ें", "ेन"), base.replace("ीं", "ीन"), base.replace("ि", "ी")):
            if cand in EN_SMALL:
                return EN_SMALL[cand]
    for suf in ORDINAL_SUFFIXES:
        if word.endswith(suf) and len(word) > len(suf):
            root = word[: -len(suf)]
            for cand in (root, root.replace("ँ", ""), root + "ँ"):
                if cand in HINDI_SMALL:
                    return HINDI_SMALL[cand]
                if cand in ("सौ",):
                    return 100
    return None


def _small(word: str) -> tuple[int, str] | None:
    if word in HINDI_SMALL:
        return HINDI_SMALL[word], "hindi"
    if word in EN_SMALL:
        return EN_SMALL[word], "english"
    if word in EN_TENS:
        return EN_TENS[word], "english"
    return None


def _digit_value(word: str) -> str | None:
    hit = _small(word)
    if hit is None:
        return None
    return str(hit[0])


def parse_number(words: list[str]) -> tuple[Decimal, list[str], dict]:
    info = {"ordinal": False, "english": False, "hindi": False, "decimal": False}
    if not words:
        raise ValueError("no number")
    first = words[0]
    # colloquial heads: डेढ़, ढाई, आधा, पाव, पौन; साढ़े / सवा / पौने + small number
    head: Decimal | None = None
    i = 0
    if first in FRACTION_HEAD:
        head, i = FRACTION_HEAD[first], 1
    elif first in ("साढ़े", "सवा", "पौने") and len(words) > 1 and _small(words[1]):
        n = Decimal(_small(words[1])[0])
        head = n + Decimal("0.5") if first == "साढ़े" else (n + Decimal("0.25") if first == "सवा" else n - Decimal("0.25"))
        i = 2
    elif first == "सवा":
        head, i = Decimal("1.25"), 1
    if head is not None:
        info["hindi"] = True
        if i < len(words) and words[i] in SCALE:
            return head * SCALE[words[i]], words[i + 1:], info
        return head, words[i:], info
    total = Decimal(0)
    current = Decimal(0)
    seen = False
    last_small = None  # the previous word's value when it was a number word with no scale after it
    while i < len(words):
        w = words[i]
        small = _small(w)
        if small is not None:
            if last_small is not None and last_small < 10 and small[0] < 10:
                # two single-digit words in a row are digits, not a sum: दो एक पाँच = 215 (pilot, 1 Nov 2026: it was read as 8)
                current = current * 10 + small[0]
            else:
                current += small[0]
            last_small = small[0]
            info[small[1]] = True
            seen = True
            i += 1
            continue
        last_small = None
        if w in SCALE:
            current = (current or Decimal(1)) * SCALE[w]
            info["english" if w in EN_SCALE else "hindi"] = True
            seen = True
            i += 1
            if SCALE[w] >= 1000:
                total += current
                current = Decimal(0)
            continue
        ordv = _ordinal_root(w)
        if ordv is not None:
            current += ordv
            info["ordinal"] = True
            info["english" if w in EN_ORDINAL else "hindi"] = True
            seen = True
            i += 1
            break  # an ordinal ends the number
        if w in DECIMAL_POINT and seen and i + 1 < len(words):
            digits = []
            j = i + 1
            while j < len(words) and _digit_value(words[j]) is not None:
                digits.append(_digit_value(words[j]))
                j += 1
            if not digits:
                break
            value = total + current
            frac = Decimal("0." + "".join(digits))
            info["decimal"] = True
            return value + frac, words[j:], info
        break
    if not seen:
        raise ValueError("no number")
    return total + current, words[i:], info


def parse_english_year_pair(words: list[str]) -> int | None:
    """ट्वेंटी ट्वेंटी फाइव = 2025; ट्वेंटी ट्वेंटी सिक्स = 2026 (the English way of saying a year in two halves)."""
    century = {"ट्वेंटी": 2000, "ट्वेन्टी": 2000, "नाइनटीन": 1900, "नाइंटीन": 1900, "नाइन्टीन": 1900}  # नाइनटीन एटी फाइव = 1985 (140 h run)
    if len(words) in (2, 3) and words[0] in century:
        rest = words[1:]
        try:
            low, tail, _ = parse_number(rest)
        except ValueError:
            return None
        if not tail and 0 <= low < 100:
            return century[words[0]] + int(low)
    return None
