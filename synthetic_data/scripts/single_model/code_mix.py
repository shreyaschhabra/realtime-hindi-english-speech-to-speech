"""Code-mix level: how much English a clip's speaker mixes into Hindi (issue #121).

Each slot gets one level, dealt like the digit style: a pure function of the slot id and the speaker's register, so the same slot always gets
the same level and a re-run changes nothing. The level's name (Hindi first / Hinglish / English heavy) goes into the writer prompt (``${code_mix_level}``), with no rule and a record in the
clip's checks. It is a request, not a gate: nothing rejects a clip for its English share, because the share can only be estimated here.

Measure (``english_share``): the share of Devanagari words that are known English loanwords (``data/resources/loanwords.yaml``, 176 words, spellings
and variants) or carry the loan-vowel marks ऑ ॉ ॅ. It is a LOWER BOUND and a proxy: English words missing from the list are not counted, and it
does not separate a level from the next by itself. On the 6,518 clips of the 4 Nov run it was 4.3% on average (casual 4.4%, formal 4.2%).
"""
from __future__ import annotations

import hashlib
import re

CODE_MIX_VERSION = "codemix-v0-2026-11-05"

HINDI_FIRST, HINGLISH, ENGLISH_HEAVY = "hindi_first", "hinglish", "english_heavy"
LEVELS = (HINDI_FIRST, HINGLISH, ENGLISH_HEAVY)

# Shares of slots per level, by speech register. Set by the owner on 5 Nov 2026: not measured against real speech.
SHARES = {
    "formal": {HINDI_FIRST: 0.35, HINGLISH: 0.50, ENGLISH_HEAVY: 0.15},
    "casual": {HINDI_FIRST: 0.20, HINGLISH: 0.60, ENGLISH_HEAVY: 0.20},
}

# What the prompt says: only the level's name, no rule (a rule made the writer restrictive).
LABELS = {HINDI_FIRST: "Hindi first", HINGLISH: "Hinglish", ENGLISH_HEAVY: "English heavy"}

_LOAN_MARKS = re.compile("[ऑॉॅ]")
_WORD = re.compile(r"[ऀ-ॿ]+")
_TAG = re.compile(r"<[^<>]+>")


def level_for(slot_id: str, register: str) -> str:
    """The level of a slot: the hash of the slot id placed on the register's cumulative shares."""
    shares = SHARES.get(str(register), SHARES["casual"])
    u = int(hashlib.sha256(f"{CODE_MIX_VERSION}|{slot_id}".encode("utf-8")).hexdigest()[:12], 16) / float(16 ** 12)
    total = 0.0
    for level in LEVELS:
        total += shares[level]
        if u < total:
            return level
    return LEVELS[-1]


def label_for(level: str) -> str:
    return LABELS[level]


def english_share(text: str, lexicon=None) -> float:
    """Share of Devanagari words that are known English loanwords or carry a loan-vowel mark (tags removed). A lower bound."""
    words = _WORD.findall(_TAG.sub(" ", text))
    if not words:
        return 0.0
    known = set()
    if lexicon is not None:
        known = set(lexicon.preferred) | set(getattr(lexicon, "_variant_of", {}))
    hits = sum(1 for w in words if w in known or _LOAN_MARKS.search(w))
    return hits / len(words)
