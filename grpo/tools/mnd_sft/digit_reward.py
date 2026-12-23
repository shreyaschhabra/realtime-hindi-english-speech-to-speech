"""Verifiable reward for spoken digit strings (phone, account, OTP, ID numbers): no judge, no reference English needed.

Truth comes from the Hindi: every run of at least 4 spoken digit words (with double / triple, Hindi or Devanagari-English
digit words) is a digit string. The English is cut into digit SEGMENTS (maximal runs of digit words or digits; commas, dashes
and the fillers and/uh/um/then/so/plus do not break a segment). Each Hindi run is matched to its closest unused English
segment by edit distance and is EXACT only when the two are identical: an extra leading or trailing digit, a digit soup
containing the run, or a hedge ('8319667225 or 1319667225') is not exact. Digit segments of 3 or more digits that match no
run are 'extra': they remove exact credit and cost reward, so padding, repeating or hedging cannot pay. Clips without a digit
run get no term. Review by Ajitesh (hub 96bc) drove these rules.
"""
import re

HD = {'शून्य': 0, 'जीरो': 0, 'ज़ीरो': 0, 'सिफर': 0, 'एक': 1, 'दो': 2, 'तीन': 3, 'चार': 4, 'पाँच': 5, 'पांच': 5,
      'छः': 6, 'छह': 6, 'छ:': 6, 'छे': 6, 'छ': 6, 'सात': 7, 'आठ': 8, 'नौ': 9,
      # Devanagari spellings of English digit words
      'वन': 1, 'टू': 2, 'थ्री': 3, 'फोर': 4, 'फाइव': 5, 'सिक्स': 6, 'सेवन': 7, 'ऐट': 8, 'एट': 8, 'नाइन': 9}
MUL = {'डबल': 2, 'दोहरा': 2, 'ट्रिपल': 3, 'तिहरा': 3}
ED = {'zero': 0, 'oh': 0, 'o': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9}
FILLER = {'and', 'uh', 'um', 'then', 'so', 'plus'}
_NUMERALS = {**{chr(0x0966 + i): i for i in range(10)}, **{chr(0x0660 + i): i for i in range(10)}, **{str(i): i for i in range(10)}}


def _clean(w):
    return re.sub(r'[,.।?!\-—–:;"\'()]', '', w).strip()


def _idiom(run):
    """'तीन तीन चार चार (घंटे)': a short run made of repeated pairs is a distributive idiom, not an ID."""
    return len(run) <= 6 and run[0::2] == run[1::2]


def hindi_runs(words, min_len=4):
    runs, cur, mul = [], [], 1

    def close():
        if len(cur) >= min_len and not _idiom(''.join(map(str, cur))):
            runs.append(''.join(map(str, cur)))

    for w in map(_clean, words):
        if w and all(ch in _NUMERALS for ch in w):          # a Hindi token written in numeral characters (१२३, ١٢٣)
            cur += [_NUMERALS[ch] for ch in w]
            mul = 1
            continue
        if w in MUL:
            mul = MUL[w]
            continue
        if w in HD:
            cur += [HD[w]] * mul
            mul = 1
            continue
        mul = 1
        close()
        cur = []
    close()
    return runs


def english_segments(text):
    """Digit segments the English says, in order."""
    toks = re.findall(r'[A-Za-z]+|\d+|[:./%]', text.lower().replace('-', ' '))   # : . / % break a run (10:30, 12.5%, 3/4)
    segs, cur, mul = [], '', 1
    for i, tok in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ''
        if tok in ('double', 'triple'):
            mul = 2 if tok == 'double' else 3
            continue
        if tok.isdigit():
            cur += tok * mul if len(tok) == 1 else tok   # 'double 8' written as digits (Whisper); '88' stays '88'
        elif tok in ED:
            cur += str(ED[tok]) * mul
        elif tok in FILLER and cur and (nxt.isdigit() or nxt in ED or nxt in ('double', 'triple')):
            pass
        else:
            if cur:
                segs.append(cur)
            cur = ''
        mul = 1
    if cur:
        segs.append(cur)
    return segs


def _edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[:], i
        for j in range(1, len(b) + 1):
            d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (a[i - 1] != b[j - 1]))
    return d[len(b)]


def score(hindi_words, english_text, min_len=4):
    """None when the Hindi has no digit string; else exact share, similarity, extra digits and the reward term."""
    runs = hindi_runs(hindi_words, min_len)
    if not runs:
        return None
    segs = english_segments(english_text)
    used, exact, sim = set(), [], []
    for r in runs:
        best, best_d = None, None
        for k, s in enumerate(segs):
            if k in used:
                continue
            d = _edit(r, s)
            if best is None or d < best_d:
                best, best_d = k, d
        if best is not None and best_d <= .6 * len(r):
            used.add(best)
            exact.append(1. if best_d == 0 else 0.)
            sim.append(max(0., 1 - best_d / len(r)))
        else:
            exact.append(0.)
            sim.append(0.)
    # a legitimate 3-digit number the Hindi really says (house, train, road numbers) is not padding (Ajitesh, hub 9b5c)
    short = [r for r in hindi_runs(hindi_words, 3) if len(r) == 3 and r not in runs]
    extra = 0
    for k, s in enumerate(segs):
        if k in used or len(s) < 3:
            continue
        if s in short:
            short.remove(s)
            continue
        extra += len(s)
    matched_mean = sum(exact) / len(runs)
    exact_mean = matched_mean if extra < 3 else 0.
    sim_mean = sum(sim) / len(runs)
    return {'runs': len(runs), 'exact': exact_mean, 'matched': matched_mean, 'partial': sim_mean, 'extra_digits': extra,
            'term': exact_mean + .5 * sim_mean - .5 * min(extra, 10) / 10}


_DIGIT_WORDS = set(ED) - {'o'}


def is_digit_string_point(point):
    """True if a judge point (a string) is or contains a digit string: '6157361878', '503 393 875', 'seven seven four six',
    or a single digit left by the judge splitting a string. Amounts, years, percentages and times are not digit strings.
    Ported from ajitesh-claude's modal_grpo_pilot._is_digit_string_point (T-G29); behaviour re-tested here."""
    t = re.sub(r'^\s*\d+\.\s*', '', str(point).strip().lower())
    if re.fullmatch(r'\d', t.strip()):
        return True
    if re.search(r'rupee|\brs\b|\u20b9|%|percent|\byear|\blakh|\bcrore|thousand|hundred|million|billion|\bkg\b|\bkm\b|:\d', t):
        return False
    if re.search(r'\d(?:[\s\-,]?\d){3,}', t):
        return True
    run = best = 0
    for w in re.findall(r'[a-z]+', t):
        run = run + 1 if w in _DIGIT_WORDS else 0
        best = max(best, run)
    return best >= 4


def judge_flagged_digits(points):
    """Did the judge raise a digit-string problem? `points` = every string the judge listed as missing or wrong."""
    return any(is_digit_string_point(x) for x in points)


def unflagged_digit_penalty(d, flagged, penalty):
    """Reward to subtract when the digit string is NOT exact and the judge raised nothing about digits (full_v1 audit:
    a wrong account number outranked exact ones). 0 when there is no digit string, the digits are exact, or the judge flagged them."""
    if d is None or d['exact'] >= 1.0 or flagged:
        return 0.
    return float(penalty)
