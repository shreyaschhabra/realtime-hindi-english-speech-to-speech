"""Lock for the augmentation pipeline. `python -m tools.channel_aug.lock --write` records the sha256 of the code files and the locked set in
LOCK.json; `augment.py` refuses to run if a code file no longer matches (use --unlocked to experiment, outputs are then marked unlocked)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

try:
    from . import profiles as P
    from . import chain as C
except ImportError:
    import profiles as P
    import chain as C

HERE = Path(__file__).parent
FILES = ("chain.py", "profiles.py", "augment.py")
VERSION = "channel-aug-v3.1"


def digest():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in FILES}


def state():
    return {"version": VERSION, "files": digest(), "default_seed": 20261203, "sample_rate": C.SR,
            "locked_set": [[c, s, list(k) if k else None] for c, s, k in P.LOCKED],
            "mix": {k: [[c, s, p] for c, s, p in t] for k, t in P.MIX.items()},
            "eq_db": list(C.EQ_DB), "codecs": sorted(C.CODEC_SPECS), "noise_kinds": list(C.NOISES),
            "rules": ["no background voices (babble) anywhere", "stress sets are evaluation artifacts, never part of the Part A dataset",
                      "noisy_phone/medium only on synthetic-corpus clips", "mix mode: untouched 20% for synthetic clips and 30% for IndicVoices/real clips; noisy_wideband/medium 6%; severe cells 2-4% each", "output 24 kHz mono 16-bit, same length as the source"]}


def check():
    """Returns a list of problems (empty = locked state intact)."""
    f = HERE / "LOCK.json"
    if not f.exists():
        return ["LOCK.json missing"]
    want, have = json.loads(f.read_text()), state()
    out = [f"{k} changed since the lock" for k in FILES if want["files"].get(k) != have["files"][k]]
    if want["locked_set"] != have["locked_set"]:
        out.append("locked set changed")
    if want.get("mix") != have["mix"]:
        out.append("locked mix probabilities changed")
    return out


if __name__ == "__main__":
    if "--write" in sys.argv:
        (HERE / "LOCK.json").write_text(json.dumps(state(), indent=1))
        print("wrote LOCK.json", VERSION)
    else:
        probs = check()
        print("LOCK OK" if not probs else "LOCK BROKEN: " + "; ".join(probs))
        sys.exit(1 if probs else 0)
