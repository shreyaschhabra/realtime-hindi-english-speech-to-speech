"""One spelling per English loanword (ARCHITECTURE.md §10.1, ``loanword_spelling``).

The Level-1 rule is "English words in Devanagari". Entity surfaces are fixed by the catalog, but the free text around
them is not, so the same loanword can be written several ways. ``data/resources/loanwords.yaml`` lists the preferred
spelling of common loanwords and the variants to refuse. Matching is on whole words after Unicode NFC.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml

#: A Devanagari word: the block without the danda signs and the Devanagari digits (digits are banned by Level 1).
WORD = re.compile(r"[ऀ-ॣ॰-ॿ]+")


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


@dataclass(frozen=True)
class LoanwordHit:
    word: str
    start: int
    end: int


class LoanwordLexicon:
    """Preferred spellings and the variants that map to them."""

    def __init__(self, words: dict[str, list[str]], version: str = "") -> None:
        self.version = version
        self._preferred = {_nfc(word) for word in words}
        self._variant_of: dict[str, str] = {}
        for preferred, variants in words.items():
            for variant in variants:
                key = _nfc(variant)
                if key in self._preferred and key != _nfc(preferred):
                    raise ValueError(f"{variant!r} is a variant of {preferred!r} and also a preferred spelling")
                self._variant_of[key] = _nfc(preferred)
        clash = self._preferred & set(self._variant_of)
        if clash:
            raise ValueError(f"a spelling is both preferred and a variant: {sorted(clash)}")

    @classmethod
    def from_file(cls, path: Path) -> LoanwordLexicon:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls({str(k): [str(v) for v in vs] for k, vs in raw["words"].items()}, str(raw.get("resources_version", "")))

    @classmethod
    def from_directory(cls, directory: Path) -> LoanwordLexicon:
        return cls.from_file(Path(directory) / "loanwords.yaml")

    @property
    def preferred(self) -> tuple[str, ...]:
        return tuple(sorted(self._preferred))

    def variants_in(self, text: str) -> list[tuple[str, str]]:
        """``(variant, preferred)`` for every refused spelling in ``text``, in order and without repeats."""
        seen: dict[str, str] = {}
        for match in WORD.finditer(_nfc(text)):
            preferred = self._variant_of.get(match.group())
            if preferred is not None:
                seen.setdefault(match.group(), preferred)
        return list(seen.items())

    def found_in(self, text: str) -> tuple[LoanwordHit, ...]:
        """The preferred loanwords in ``text`` with character offsets (for the TTS stage's pronunciation checks)."""
        return tuple(LoanwordHit(m.group(), m.start(), m.end())
                     for m in WORD.finditer(text) if _nfc(m.group()) in self._preferred)
