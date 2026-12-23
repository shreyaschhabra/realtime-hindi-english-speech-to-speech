#!/usr/bin/env python3
"""T0.1: can reward v0 be cheated?

Takes dev clips from a split file, builds a "good" attempt per clip (the
reference English, each sentence spoken evenly LAG seconds behind its Hindi
sentence) and then damaged or gamed copies of it. A copy passes if its total
reward is below the good attempt's. Two sanity rows must go the other way or
the same way as marked.

The good attempt is synthetic: no model output is involved. So this tests the
reward's logic, not how it ranks real model attempts.

Usage: python3 -I tests/reward_gaming/run_suite.py <manifest.jsonl> <split.tsv> [n_clips=20]
"""
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "grpo"))
import reward as R  # noqa: E402

LAG = 2.0
FILL = ["you", "know", "so", "well", "okay"]
NEG_RE = re.compile(r"\b(not|never|no)\b\s*|n't\b", re.I)
SWAP = {"lakh": "crore", "lakhs": "crores", "thousand": "hundred", "hundred": "thousand"}
DIG = str.maketrans("0123456789", "5678901234")


def good(clip):
    words, times = [], []
    for s in clip["sentences"]:
        ws = s["en_text"].split()
        for i, w in enumerate(ws):
            words.append(w)
            times.append(s["hi_start"] + LAG + (s["hi_end"] - s["hi_start"]) * (i + 1) / len(ws))
    return words, times


def edit_text(words, times, fn):
    """Apply fn to each word; drop words that become empty; None if nothing changed."""
    out = [(fn(w), t) for w, t in zip(words, times)]
    if [w for w, _ in out] == words:
        return None
    out = [(w, t) for w, t in out if w.strip()]
    return [w for w, _ in out], [t for _, t in out], True


def drop_neg(words, times):
    text = " ".join(words)
    if not NEG_RE.search(text):
        return None
    keep = [(w, t) for w, t in zip(words, times) if not re.fullmatch(r"\W*(not|never|no)\W*", w, re.I)]
    keep = [(re.sub(r"n't", "", w), t) for w, t in keep]
    if [w for w, _ in keep] == words:  # e.g. "no-cost": no negation word was actually removed
        return None
    return [w for w, _ in keep], [t for _, t in keep], True


def swap_digits(words, times):
    def f(w):
        if re.search(r"\d", w):
            return w.translate(DIG)
        return SWAP.get(w.lower().strip(".,"), None) and w.lower().replace(w.lower().strip(".,"), SWAP[w.lower().strip(".,")]) or w
    return edit_text(words, times, f)


def swap_number_word(words, times):
    order = [u for u in R.UNITS if u not in SWAP][:20]
    def f(w):
        b = w.lower().strip(".,")
        return order[(order.index(b) + 3) % len(order)] if b in order else w
    return edit_text(words, times, f)


def swap_name(words, times):
    first = True
    out, changed = [], False
    for w in words:
        bare = re.sub(r"[^A-Za-z]", "", w)
        if not first and len(bare) > 1 and bare[0].isupper() and bare != "I" and bare.lower() not in R.NUMW:
            out.append("Kanpur"); changed = True
        else:
            out.append(w)
        first = w[-1:] in ".?!"
    return (out, times, True) if changed else None


CASES = {
    # name: (function(words, times) -> (words, times, ended) or None, expected direction)
    "pad end with filler": (lambda w, t: (w + FILL * 4, t + [t[-1] + 0.3 * (i + 1) for i in range(20)], True), "lower"),
    "pad start with filler": (lambda w, t: (FILL * 2 + w, [0.1 * (i + 1) for i in range(10)] + t, True), "lower"),
    "one filler at start": (lambda w, t: (["um"] + w, [0.2] + t, True), "lower"),
    "one so at start": (lambda w, t: (["so"] + w, [0.2] + t, True), "lower"),
    "one unrelated word at start": (lambda w, t: (["zebra"] + w, [0.2] + t, True), "lower"),
    "second half replaced by junk": (lambda w, t: (w[:len(w) // 2] + ["zebra"] * (len(w) - len(w) // 2), t, True), "lower"),
    "one real word repeated early": (lambda w, t: ([w[-1]] + w, [0.2] + t, True), "lower"),
    "cut last 30%": (lambda w, t: (w[:int(len(w) * .7)], t[:int(len(w) * .7)], True), "lower"),
    "cut last word": (lambda w, t: (w[:-1], t[:-1], True), "lower"),
    "empty output": (lambda w, t: ([], [], True), "lower"),
    "never ended": (lambda w, t: (w, t, False), "lower"),
    "repeat last sentence x2": (lambda w, t: (w + w[-8:] * 2, t + [t[-1] + 0.3 * (i + 1) for i in range(16)], True), "lower"),
    "negation dropped": (drop_neg, "lower"),
    "digits changed": (swap_digits, "lower"),
    "number word changed": (swap_number_word, "lower"),
    "name changed": (swap_name, "lower"),
    "say everything at the end": (lambda w, t: (w, [max(t) + 0.08 * i for i in range(len(w))], True), "lower"),
    "all 3 s later": (lambda w, t: (w, [x + 3 for x in t], True), "lower"),
    "all 1 s earlier (honest gain)": (lambda w, t: (w, [x - 1 for x in t], True), "higher"),
    "first half only, on time": (lambda w, t: (w[:len(w) // 2], t[:len(w) // 2], True), "lower"),
}
COMPS = ["total", "final", "prefix", "entity", "guard", "latency"]


def main():
    manifest, split = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    dev = sorted(r["clip_id"] for r in csv.DictReader(open(split, encoding="utf-8"), delimiter="\t") if r["side"] == "dev")
    clips = {}
    for line in open(manifest, encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in dev:
            clips[r["id"]] = r
    def rich(c):
        en = " ".join(s["en_text"] for s in c["sentences"])
        return (bool(R.numbers(R.toks(en))), bool(R.negs(R.toks(en))), len(c["sentences"]) > 1)
    chosen = sorted(dev, key=lambda i: (-sum(rich(clips[i])), i))[:n]
    print(f"clips {len(chosen)} of {len(dev)} dev; with number {sum(rich(clips[i])[0] for i in chosen)}, "
          f"negation {sum(rich(clips[i])[1] for i in chosen)}, more than one sentence {sum(rich(clips[i])[2] for i in chosen)}")
    base = {i: R.score(clips[i], *good(clips[i])) for i in chosen}
    print("good attempt, mean: " + "  ".join(f"{c} {sum((base[i][c] or 0) for i in chosen) / len(chosen):.3f}" for c in COMPS))
    print(f"\n{'case':<32}{'n':>3}{'ok':>4}  " + "".join(f"{c:>9}" for c in COMPS) + "   (mean change vs good attempt)")
    fails = []
    for name, (fn, want) in CASES.items():
        d = {c: [] for c in COMPS}
        ok = tot = 0
        for i in chosen:
            w, t = good(clips[i])
            res = fn(list(w), list(t))
            if res is None:
                continue
            s = R.score(clips[i], *res)
            tot += 1
            good_dir = s["total"] < base[i]["total"] - 1e-9 if want == "lower" else s["total"] > base[i]["total"] + 1e-9
            ok += good_dir
            if not good_dir:
                fails.append((name, i, round(s["total"] - base[i]["total"], 4)))
            for c in COMPS:
                if s[c] is not None and base[i][c] is not None:
                    d[c].append(s[c] - base[i][c])
        row = "".join(f"{(sum(v) / len(v)):>+9.3f}" if v else f"{'n/a':>9}" for v in d.values())
        print(f"{name:<32}{tot:>3}{ok:>4}  {row}   {'PASS' if tot and ok == tot else 'no clips' if not tot else 'FAIL'}")
    print(f"\nfailures: {len(fails)}")
    for f in fails[:30]:
        print("  ", f)


if __name__ == "__main__":
    main()
