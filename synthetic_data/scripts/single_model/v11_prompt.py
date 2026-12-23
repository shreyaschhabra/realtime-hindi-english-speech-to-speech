"""v11 prompt helpers: the per-clip hesitation suggestion, chosen by code (seeded by the slot), so the fixed prompt prefix names no filler
words that every clip then copies (v9: 'अ' in 17 of 18 clips; v10: 'अं'/'उम्म' in 15 of 19 and 'मतलब' in 12 of 19 after the style
samples showed them). Switch: SDG_FILLER_SAMPLING=0 renders no suggestion line (the v11 template then says 'choose your own').

The inventory weights are PROPOSED shares for spoken Hindi conversation, not measured on a corpus here (no annotated filler counts of
real Hindi speech were available offline); they only make the suggestions vary in a plausible proportion.
No network, no model.
"""
from __future__ import annotations

import os
import random

# (words, weight, register: None = any, "formal", "casual")
FILLED_PAUSES = (("अ", 30, None), ("अं", 14, None), ("उम्म", 10, None), ("हम्म", 5, None), ("ए", 4, None), ("आ", 3, None))
DISCOURSE = (("मतलब", 10, None), ("वो", 10, None), ("तो", 8, None), ("यानी", 4, None), ("वैसे", 5, None), ("अच्छा", 6, None),
             ("बस", 4, None), ("हाँ तो", 4, None), ("क्या है कि", 4, None), ("ऐसा है कि", 4, None), ("देखिए", 6, "formal"),
             ("सुनिए", 3, "formal"), ("देखो", 5, "casual"), ("सुनो", 3, "casual"), ("पता है", 3, "casual"), ("जैसे", 3, None))
REPETITION = ("a short word said twice as you stumble (a pronoun, a verb start, a small word like 'वो' or 'तो'; never a fact)",
              "the first word of a sentence repeated once as you restart it")
FALSE_START = ("a phrase you begin, drop with a dash, and restart differently",
               "half a sentence abandoned for a better way to say it")
SKIP_SHARE = 0.15  # some clips get no suggestion: the writer picks, so the code's choices do not become a new fixed pattern


def on() -> bool:
    return os.environ.get("SDG_FILLER_SAMPLING", "1").strip() not in ("0", "false", "off", "no")


def _pick(rng: random.Random, table, register: str):
    rows = [r for r in table if r[2] in (None, register)]
    return rng.choices([r[0] for r in rows], [r[1] for r in rows])[0]


def filler_line(seed: str, allowed: list[str], n_max: int, register: str) -> str:
    """One line for THE CLIP: which kinds of hesitation, and which words, suit this clip. Seeded by the slot (a retry sees the same)."""
    if not on():
        return "Hesitations: choose your own, varied; do not use the same filler twice."
    rng = random.Random(f"{seed}|v11-fillers")
    if rng.random() < SKIP_SHARE:
        return "Hesitations: choose your own words for them, the ones this person would use; do not use the same filler twice."
    kinds = [k for k in ("filled_pause", "discourse_filler", "repetition", "false_start") if k in allowed] or list(allowed)
    weights = {"filled_pause": 4, "discourse_filler": 4, "repetition": 2, "false_start": 1.5}
    want = max(1, min(n_max, 2))
    chosen: list[str] = []
    for _ in range(want):
        k = rng.choices(kinds, [weights.get(x, 1) for x in kinds])[0]
        if k == "filled_pause":
            chosen.append(f"a filled pause '{_pick(rng, FILLED_PAUSES, register)}'")
        elif k == "discourse_filler":
            chosen.append(f"the filler '{_pick(rng, DISCOURSE, register)}'")
        elif k == "repetition":
            chosen.append(rng.choice(REPETITION))
        elif k == "false_start":
            chosen.append(rng.choice(FALSE_START))
    chosen = list(dict.fromkeys(chosen))
    return ("Hesitations that suit this clip (or others of the allowed types): "
            + "; ".join(chosen) + ".")
