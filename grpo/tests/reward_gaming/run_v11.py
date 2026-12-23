#!/usr/bin/env python3
"""Cheat suite on reward v1.1, plus invented-name cases. Same usage as run_suite.py."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "grpo"))
import reward_v11  # noqa: E402
import run_suite  # noqa: E402

run_suite.R = reward_v11
import json as _json  # noqa: E402
reward_v11.COMMON.update(reward_v11.build_common([x["en_text"] for l in open(sys.argv[1], encoding="utf-8") for x in _json.loads(l).get("sentences", [])]))


def add_name(lowercase):
    def f(words, times):
        name = "zebrapur" if lowercase else "Zebrapur"
        k = max(1, len(words) // 2)
        return words[:k] + ["in", name] + words[k:], times[:k] + [times[k - 1]] * 2 + times[k:], True
    return f


def swap_name_v11(words, times):
    out, changed, first = [], False, True
    for w in words:
        bare = "".join(c for c in w if c.isalpha())
        if not changed and not first and len(bare) > 1 and bare[0].isupper() and bare != "I":
            out.append("Zebrapur"); changed = True
        else:
            out.append(w)
        first = w[-1:] in ".?!"
    return (out, times, True) if changed else None


run_suite.CASES["invented name added"] = (add_name(False), "lower")
run_suite.CASES["invented name added, lowercase (known blind spot)"] = (add_name(True), "lower")
run_suite.CASES["name replaced by an invented one"] = (swap_name_v11, "lower")

if __name__ == "__main__":
    run_suite.main()
