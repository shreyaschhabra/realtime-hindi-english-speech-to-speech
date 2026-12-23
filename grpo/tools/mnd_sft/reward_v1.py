"""Reward v0 (draft) for the GRPO arm. Pure Python, no dependencies, CPU.

Status: DRAFT. Weights and thresholds are first guesses, not tuned and not
validated against the judge. Only tests/reward_gaming/ has been run on it.

One attempt = English words with emission times, plus whether the stream ended.
One clip   = Part A manifest row: sentences (hi_start, hi_end, en_text) and
             hi_words (w, start, end).

Components (each reported separately; group standardisation happens in the
training loop, not here):
  final    sentence BLEU of the whole output against the whole reference
  prefix   mean BLEU at each Hindi sentence end: words emitted so far against
           the English of the sentences finished so far (pressure to keep up)
  entity   numbers (F1 on number tokens), names (recall), negation agreement
  guard    penalties: length ratio, repeated 3-grams, filler share, never ended
  latency  1 - mean lag / LAG_CAP, counted only if final >= GATE
"""
import math
import re
from collections import Counter

ALPHA = 0.4          # share of prefix BLEU in quality (Hibiki-Zero value)
W_ENTITY = 0.5
W_LATENCY = 0.3
GATE = 0.25          # latency earns nothing below this final BLEU
LAG_CAP = 6.0        # seconds
LEN_LO, LEN_HI = 0.7, 1.3
NOT_ENDED = -1.0

NEG = {"not", "no", "never", "none", "nothing", "nobody", "neither", "nor", "cannot", "without"}
FILLER = {"um", "uh", "hmm", "like", "well", "so", "okay", "yeah", "you", "know"}
UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand lakh lakhs crore crores million billion half quarter".split()
NUMW = set(UNITS)


def toks(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


def bleu(hyp, ref, n_max=4, length=None):
    """Smoothed sentence BLEU in [0, 1] on token lists (add-1 for n > 1). length: tokens counted for brevity."""
    if not hyp or not ref:
        return 0.0
    logp = 0.0
    for n in range(1, n_max + 1):
        h = Counter(tuple(hyp[i:i + n]) for i in range(len(hyp) - n + 1))
        r = Counter(tuple(ref[i:i + n]) for i in range(len(ref) - n + 1))
        match, total = sum(min(c, r[g]) for g, c in h.items()), sum(h.values())
        if n == 1:
            if match == 0:
                return 0.0
            p = match / total
        else:
            p = (match + 1) / (total + 1)
        logp += math.log(p) / n_max
    said = len(hyp) if length is None else length
    if said <= 0:
        return 0.0
    bp = 1.0 if said >= len(ref) else math.exp(1 - len(ref) / said)
    return bp * math.exp(logp)


def numbers(tokens):
    return Counter(t for t in tokens if t.isdigit() or t in NUMW)


def names(text):
    out = []
    for sent in re.split(r"(?<=[.?!])\s+", text):
        for i, w in enumerate(sent.split()):
            bare = re.sub(r"[^A-Za-z]", "", w)
            if i > 0 and len(bare) > 1 and bare[0].isupper() and bare.lower() not in NUMW and bare != "I":
                out.append(bare.lower())
    return out


def negs(tokens):
    return sum(t in NEG or t.endswith("n't") for t in tokens)


def entity(hyp_tokens, ref_text):
    ref_tokens, parts = toks(ref_text), {}
    rn, hn = numbers(ref_tokens), numbers(hyp_tokens)
    if rn or hn:
        m = sum(min(c, hn[k]) for k, c in rn.items())
        parts["number"] = 0.0 if m == 0 else 2 * m / (sum(rn.values()) + sum(hn.values()))
    nm = names(ref_text)
    if nm:
        hs = set(hyp_tokens)
        parts["name"] = sum(n in hs for n in nm) / len(nm)
    a, b = negs(ref_tokens), negs(hyp_tokens)
    if a or b:
        parts["negation"] = 1 - abs(a - b) / max(a, b)
    return (sum(parts.values()) / len(parts) if parts else None), parts


def guard(hyp_tokens, ref_tokens, ended):
    g = {}
    ratio = len(hyp_tokens) / max(1, len(ref_tokens))
    g["length"] = -min(1.0, (LEN_LO - ratio) / LEN_LO) if ratio < LEN_LO else -min(1.0, ratio - LEN_HI) if ratio > LEN_HI else 0.0
    tri = [tuple(hyp_tokens[i:i + 3]) for i in range(len(hyp_tokens) - 2)]
    ref_tri = set(tuple(ref_tokens[i:i + 3]) for i in range(len(ref_tokens) - 2))
    rep = sum(c - 1 for t, c in Counter(tri).items() if c > 1 and t not in ref_tri)
    g["repeat"] = -min(1.0, rep / max(1, len(tri)) * 3)
    extra = sum(t in FILLER for t in hyp_tokens) - sum(t in FILLER for t in ref_tokens)
    g["filler"] = -min(1.0, max(0, extra) / max(1, len(hyp_tokens)) * 3)
    g["ended"] = 0.0 if ended else NOT_ENDED
    return sum(g.values()), g


def mean_lag(hyp, times, src_ends, ref):
    """Mean lag over the reference words; extra or wrong words cannot change it.

    Each emitted word that occurs in the reference (at most as often as it occurs
    there; with extra copies the latest ones count) is compared with the end of the source word at the same relative position
    as that REFERENCE word. Reference words never said count as LAG_CAP. So padding
    cannot shift positions (found by tests/reward_gaming: "one filler at start"),
    and dropping or replacing words cannot lower the lag. Cost: a correct paraphrase
    also counts as not said, so this term is only meaningful next to the quality terms.
    """
    n, m = len(ref), len(src_ends)
    if not m or not n:
        return LAG_CAP
    places, said = {}, {}
    for j, token in enumerate(ref):
        places.setdefault(token, []).append(j)
    for token, t in zip(hyp, times):
        said.setdefault(token, []).append(t)
    total, matched = 0.0, 0
    for token, where in places.items():
        copies = sorted(said.get(token, ()))[-len(where):]  # extra early copies are ignored
        for j, t in zip(where, copies):
            source = src_ends[max(0, min(m - 1, int((j + 1) * m / n + 1e-9) - 1))]
            total += min(LAG_CAP, max(0.0, t - source))
            matched += 1
    return (total + LAG_CAP * (n - matched)) / n


def score(clip, words, times, ended=True):
    """clip: manifest row. words/times: emitted English words and their times (s). Returns component dict."""
    sents = clip["sentences"]
    ref_text = " ".join(s["en_text"] for s in sents)
    ref, hyp = toks(ref_text), toks(" ".join(words))
    # token-level times: a word that splits into k tokens gives its time to each
    ttimes = [t for w, t in zip(words, times) for _ in toks(w)]
    final = bleu(hyp, ref)
    pref = []
    for j, s in enumerate(sents[:-1]):
        ref_p = toks(" ".join(x["en_text"] for x in sents[:j + 1]))
        hyp_p = [h for h, t in zip(hyp, ttimes) if t <= s["hi_end"]]
        # brevity counts only words that occur in the reference so far, so junk cannot ease the short-prefix penalty
        pref.append(bleu(hyp_p, ref_p, length=sum((Counter(hyp_p) & Counter(ref_p)).values())))
    prefix = sum(pref) / len(pref) if pref else final
    ent, ent_parts = entity(hyp, ref_text)
    g, g_parts = guard(hyp, ref, ended)
    lag = mean_lag(hyp, ttimes, [w["end"] for w in clip["hi_words"]], ref)
    lat = max(0.0, 1 - lag / LAG_CAP) if final >= GATE else 0.0
    quality = (1 - ALPHA) * final + ALPHA * prefix
    total = quality + W_ENTITY * (ent if ent is not None else quality) + g + W_LATENCY * lat
    return {"total": total, "final": final, "prefix": prefix, "entity": ent, "guard": g, "latency": lat,
            "lag_s": lag, "entity_parts": ent_parts, "guard_parts": g_parts}
