#!/usr/bin/env python3
"""Reference triage: which held-out sentences should a Hindi speaker check first?

Compares the English columns of each held-out sentence (Atlas from the manifest
plus any number of reference files) and ranks sentences by disagreement:
  number     the columns do not carry the same number words
  negation   the columns do not carry the same count of negation words
  chrf_min   lowest pairwise chrF between two columns (wording far apart)
  count      a reference file has a different number of sentences for the clip
  odd_one_out  with three or more columns, the one column whose numbers or
             negation count differ from all the others (a pointer, not a verdict)

Disagreement says "look here"; it does not say which column is wrong.

Reference file: jsonl, one row per clip, fields clip_id, model, en_sents[].
Usage: python3 -I eval/ref_triage.py <manifest.jsonl> <split.tsv> <out.tsv> <refs.jsonl> [<refs.jsonl> ...]
"""
import collections
import csv
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "grpo"))
import reward as R  # noqa: E402


def chrf(a, b, n_max=6, beta=2.0):
    """Character n-gram F-score in [0, 1], spaces removed, averaged over n = 1..6."""
    a, b = "".join(R.toks(a)), "".join(R.toks(b))
    if not a or not b:
        return 0.0
    fs = []
    for n in range(1, n_max + 1):
        ca = collections.Counter(a[i:i + n] for i in range(len(a) - n + 1))
        cb = collections.Counter(b[i:i + n] for i in range(len(b) - n + 1))
        if not ca or not cb:
            continue
        m = sum(min(c, cb[g]) for g, c in ca.items())
        p, r = m / sum(ca.values()), m / sum(cb.values())
        fs.append(0.0 if m == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r))
    return sum(fs) / len(fs) if fs else 0.0


def main(manifest, split, out, ref_files):
    side = {r["clip_id"]: (r["side"], r["corpus"]) for r in csv.DictReader(open(split, encoding="utf-8"), delimiter="\t")
            if r["side"] in ("dev", "test")}
    cols = {"atlas": {}}
    hindi = {}
    for line in open(manifest, encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in side:
            cols["atlas"][r["id"]] = [s["en_text"] for s in r["sentences"]]
            hindi[r["id"]] = [s["hi_text"] for s in r["sentences"]]
    for path in ref_files:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            cols.setdefault(r["model"], {})[r["clip_id"]] = r["en_sents"]
    names = list(cols)
    rows, stats = [], collections.Counter()
    for cid in sorted(side):
        n = len(hindi[cid])
        have = [m for m in names if cid in cols[m]]
        bad = [m for m in have if len(cols[m][cid]) != n]
        for m in bad:
            stats["count mismatch " + m] += 1
        use = [m for m in have if m not in bad]
        for j in range(n):
            texts = {m: cols[m][cid][j] for m in use}
            if len(texts) < 2:
                stats["sentences with fewer than two columns"] += 1
                continue
            tk = {m: R.toks(t) for m, t in texts.items()}
            num = len({tuple(sorted(R.numbers(t).items())) for t in tk.values()}) > 1
            neg = len({R.negs(t) for t in tk.values()}) > 1
            cmin = min(chrf(texts[a], texts[b]) for a, b in itertools.combinations(use, 2))
            # with three or more columns: the single column whose numbers or negation count differ from all the others
            odd = set()
            for key in (lambda t: tuple(sorted(R.numbers(t).items())), R.negs):
                vals = collections.Counter(key(t) for t in tk.values())
                if len(tk) >= 3 and len(vals) == 2 and min(vals.values()) == 1:
                    odd.add(next(m for m, t in tk.items() if vals[key(t)] == 1))
            for m in odd:
                stats["odd one out " + m] += 1
            stats["sentences"] += 1
            stats["number flag"] += num
            stats["negation flag"] += neg
            stats["chrf_min < 0.4"] += cmin < 0.4
            prio = 2 * num + 2 * neg + (cmin < 0.4)
            rows.append([prio, cid, j, side[cid][0], side[cid][1], int(num), int(neg), round(cmin, 3),
                         ",".join(bad), ",".join(sorted(odd)), hindi[cid][j]] + [texts.get(m, "") for m in names])
    rows.sort(key=lambda r: (-r[0], r[7], r[1], r[2]))
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["priority", "clip_id", "sentence", "side", "corpus", "number_flag", "negation_flag", "chrf_min",
                    "count_mismatch", "odd_one_out", "hindi"] + names)
        w.writerows(rows)
    print("columns:", names)
    for k in sorted(stats):
        print(f"{k}: {stats[k]}")
    print("sentences with priority > 0:", sum(r[0] > 0 for r in rows), "of", len(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
