#!/usr/bin/env python3
"""T0.5: is system B really different from system A?

Paired comparison on per-session score files (one row per session and seed).
For each metric it averages a session's seeds, takes B minus A per session, and
bootstraps over sessions to get a 95% range for the mean difference.

A failed session gets the worst value: 0 for higher-is-better metrics, and the
largest value seen in either file for lower-is-better metrics. This follows the
problem statement ("failed session = worst on every metric"); the lower-is-better
choice is ours, not Sarvam's.

Usage:
  python3 eval/compare.py --a A.csv --b B.csv --metrics intent,entity,comet \
      --lower laal_s,end_offset_s [--where split=test,block=real] \
      [--a-where seed=0 --b-where seed=1] [--boot 10000]

Verdict column: "B better" / "B worse" only if the 95% range excludes 0,
otherwise "not resolved". It says nothing about whether the gain matters.

Caution: each row is a separate 95% test. With 8 metrics, about one run in three
flags something by chance. Null check on the base model's own seeds (minitestset
6a68ca0, 147 real test sessions, seed 0 vs seed 1) flagged number_recall
(n=40, -0.091, range [-0.191, -0.004]) although both sides are the same model.
Name the decision metric before the run and treat other flags as hints.
"""
import argparse
import csv
import random
import sys


def parse_where(s):
    out = {}
    for part in filter(None, (s or "").split(",")):
        k, v = part.split("=", 1)
        out[k] = v
    return out


def load(path, where):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if all(r.get(k) == v for k, v in where.items())]
    if not rows:
        sys.exit(f"no rows left in {path} after filter {where}")
    return rows


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def per_session(rows, metric, lower, worst, id_col, fail_col):
    """session id -> mean over seeds; sessions with a missing value in any seed are dropped."""
    acc, bad = {}, set()
    for r in rows:
        sid = r[id_col]
        if fail_col and r.get(fail_col) == "True":
            v = worst if lower else 0.0
        else:
            v = num(r.get(metric))
        if v is None:
            bad.add(sid)
            continue
        acc.setdefault(sid, []).append(v)
    return {k: sum(v) / len(v) for k, v in acc.items() if k not in bad}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--metrics", default="")
    p.add_argument("--lower", default="", help="metrics where lower is better")
    p.add_argument("--where", default="", help="col=val,... applied to both files")
    p.add_argument("--a-where", default="")
    p.add_argument("--b-where", default="")
    p.add_argument("--id-col", default="id")
    p.add_argument("--fail-col", default="failed_session", help="'' to switch the failure penalty off")
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    base = parse_where(a.where)
    ra = load(a.a, {**base, **parse_where(a.a_where)})
    rb = load(a.b, {**base, **parse_where(a.b_where)})
    higher = [m for m in a.metrics.split(",") if m]
    lower = [m for m in a.lower.split(",") if m]
    if not higher and not lower:
        sys.exit("give --metrics and/or --lower")
    fail = a.fail_col or None
    nfa = sum(r.get(fail) == "True" for r in ra) if fail else 0
    nfb = sum(r.get(fail) == "True" for r in rb) if fail else 0
    print(f"A rows {len(ra)} (failed {nfa})   B rows {len(rb)} (failed {nfb})   bootstrap {a.boot}, seed {a.seed}")
    print(f"{'metric':<18}{'n':>5}{'A':>9}{'B':>9}{'B-A':>9}{'95% range':>20}{'B>A':>6}{'B<A':>6}  verdict")
    rng = random.Random(a.seed)
    for m in higher + lower:
        low = m in lower
        seen = [v for r in ra + rb if (v := num(r.get(m))) is not None]
        if not seen:
            print(f"{m:<18} no numeric values")
            continue
        worst = max(seen)
        sa = per_session(ra, m, low, worst, a.id_col, fail)
        sb = per_session(rb, m, low, worst, a.id_col, fail)
        ids = sorted(set(sa) & set(sb))
        if len(ids) < 2:
            print(f"{m:<18} fewer than 2 shared sessions")
            continue
        d = [sb[i] - sa[i] for i in ids]
        n = len(d)
        mean = sum(d) / n
        boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(a.boot))
        lo, hi = boots[int(0.025 * a.boot)], boots[min(a.boot - 1, int(0.975 * a.boot))]
        good = (hi < 0) if low else (lo > 0)
        badv = (lo > 0) if low else (hi < 0)
        verdict = "B better" if good else "B worse" if badv else "not resolved"
        ma, mb = sum(sa[i] for i in ids) / n, sum(sb[i] for i in ids) / n
        print(f"{m:<18}{n:>5}{ma:>9.3f}{mb:>9.3f}{mean:>+9.3f}{f'[{lo:+.3f}, {hi:+.3f}]':>20}"
              f"{sum(x > 0 for x in d):>6}{sum(x < 0 for x in d):>6}  {verdict}{' (lower is better)' if low else ''}")


if __name__ == "__main__":
    main()
