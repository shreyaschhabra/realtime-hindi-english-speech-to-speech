"""Overlap and duplicate control: within the recording set and against any other set (existing or future synthetic text).

Four levels (plan section 6.1): same story (seed step), same values, same sentences, same templates. This module covers the last three
for finished transcripts:
- ``OverlapIndex`` keeps every transcript with a source label ('recording', 'synthetic...') and answers: how much of this text's 6-word
  runs already exist elsewhere, does a whole sentence repeat, does a long digit-name run repeat, and (with vectors) how close is the
  nearest neighbour by cosine.
- ``template_report`` checks a whole batch: openers, repeated phrases, how often one person name or one organisation or place is used.
All thresholds come from ``config.overlap``; they are provisional until calibrated (step R5). Vectors come from an embedder passed in by
the caller (the Granite model once the similarity extra is installed); this module never downloads or loads a model.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from recpipe.checks import NUMBER_WORDS_RUN, Issue, occurrences, split_sentences, tokens
from recpipe.config import PipelineConfig

NGRAM = 6
DIGIT_RUN_MIN = 6


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        ...


def ngrams(toks: Sequence[str], n: int = NGRAM) -> set[tuple[str, ...]]:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def digit_runs(text: str, min_len: int = DIGIT_RUN_MIN) -> set[str]:
    """Runs of at least ``min_len`` consecutive number words, joined into one string (spoken digit strings)."""
    out: set[str] = set()
    run: list[str] = []
    for t in [*tokens(text), ""]:
        if t in NUMBER_WORDS_RUN:
            run.append(t)
            continue
        if len(run) >= min_len:
            out.add(" ".join(run))
        run = []
    return out


def _mask(text: str, surfaces: Sequence[str]) -> str:
    spans = sorted({span for s in surfaces for span in occurrences(text, s)})
    out, last = [], 0
    for start, end in spans:
        if start < last:
            continue
        out.append(text[last:start])
        out.append(" ENT ")
        last = end
    out.append(text[last:])
    return "".join(out)


@dataclass
class _Item:
    item_id: str
    source: str
    domain: str | None
    scenario_id: str | None
    sentences: frozenset[str]
    grams: frozenset[tuple[str, ...]]
    runs: frozenset[str]
    vector: np.ndarray | None = None


@dataclass
class OverlapIndex:
    """All texts seen so far. ``add`` never changes an item; a text is compared only with items other than itself."""

    _items: dict[str, _Item] = field(default_factory=dict)
    _by_gram: dict[tuple[str, ...], set[str]] = field(default_factory=lambda: defaultdict(set))
    _by_sentence: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    _by_run: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))

    def __len__(self) -> int:
        return len(self._items)

    def add(self, item_id: str, text: str, source: str, *, domain: str | None = None, scenario_id: str | None = None,
            vector: Sequence[float] | None = None, entity_surfaces: Sequence[str] = ()) -> None:
        """Index a text. ``entity_surfaces`` are planned entity phrases: they are replaced by a placeholder before sentences and 6-word runs are
        taken, so that two clips of one scenario that share a planned value (allowed by design) are not called alike for sharing it; only the
        wording around the value counts. Spoken digit strings are still taken from the raw text."""
        if item_id in self._items:
            raise ValueError(f"{item_id!r} is already in the index")
        masked = _mask(text, entity_surfaces)
        sents = frozenset(" ".join(tokens(s)) for s in split_sentences(masked) if len(tokens(s)) >= 4)
        grams = frozenset(ngrams(tokens(masked)))
        runs = frozenset(digit_runs(text))
        vec = None
        if vector is not None:
            v = np.asarray(vector, dtype=float)
            norm = float(np.linalg.norm(v))
            vec = v / norm if norm else v
        self._items[item_id] = _Item(item_id, source, domain, scenario_id, sents, grams, runs, vec)
        for g in grams:
            self._by_gram[g].add(item_id)
        for s in sents:
            self._by_sentence[s].add(item_id)
        for r in runs:
            self._by_run[r].add(item_id)

    def remove(self, item_id: str) -> None:
        """Take an item out again (a transcript that was indexed to be compared and then rejected must not stay in the index)."""
        item = self._items.pop(item_id)
        for g in item.grams:
            self._by_gram[g].discard(item_id)
        for s in item.sentences:
            self._by_sentence[s].discard(item_id)
        for r in item.runs:
            self._by_run[r].discard(item_id)

    def item(self, item_id: str) -> _Item:
        return self._items[item_id]

    def _others(self, ids: Iterable[str], me: str, source_prefix: str | None) -> set[str]:
        return {i for i in ids if i != me and (source_prefix is None or self._items[i].source.startswith(source_prefix))}

    def ngram_share(self, item_id: str, source_prefix: str | None = None) -> tuple[float, str | None]:
        """Share of this item's 6-word runs found in another item, and the item that shares the most."""
        me = self._items[item_id]
        if not me.grams:
            return 0.0, None
        hit = 0
        per: Counter[str] = Counter()
        for g in me.grams:
            owners = self._others(self._by_gram[g], item_id, source_prefix)
            if owners:
                hit += 1
                per.update(owners)
        return hit / len(me.grams), (per.most_common(1)[0][0] if per else None)

    def repeated_sentences(self, item_id: str, source_prefix: str | None = None) -> list[str]:
        me = self._items[item_id]
        return sorted(s for s in me.sentences if self._others(self._by_sentence[s], item_id, source_prefix))

    def shared_digit_runs(self, item_id: str, source_prefix: str | None = None) -> list[str]:
        me = self._items[item_id]
        return sorted(r for r in me.runs if self._others(self._by_run[r], item_id, source_prefix))

    def nearest(self, item_id: str, *, same_domain: bool = False, same_scenario: bool = False, source_prefix: str | None = None) -> tuple[float, str | None]:
        """Highest cosine to another item (optionally limited to the same domain, the same scenario or a source), and that item."""
        me = self._items[item_id]
        if me.vector is None:
            return 0.0, None
        pool = [i for i in self._items.values() if i.item_id != item_id and i.vector is not None
                and (not same_domain or (i.domain == me.domain and me.domain is not None))
                and (not same_scenario or (i.scenario_id == me.scenario_id and me.scenario_id is not None))
                and (source_prefix is None or i.source.startswith(source_prefix))]
        if not pool:
            return 0.0, None
        matrix = np.vstack([i.vector for i in pool if i.vector is not None])
        sims = matrix @ me.vector  # type: ignore[operator]
        best = int(np.argmax(sims))
        return float(sims[best]), pool[best].item_id


def check_item(index: OverlapIndex, item_id: str, cfg: PipelineConfig) -> list[Issue]:
    """Issues for one indexed transcript against the rest of the index (recording and synthetic sources)."""
    o = cfg.overlap
    issues: list[Issue] = []

    def add(code: str, message: str, severity: str = "error") -> None:
        issues.append(Issue(code=code, severity=severity, message=message))  # type: ignore[arg-type]

    share, other = index.ngram_share(item_id)
    if share > o.clip_vs_synthetic_ngram6_share_max:
        add("overlap_ngram", f"{share:.0%} of its 6-word runs also appear in {other!r} (limit {o.clip_vs_synthetic_ngram6_share_max:.0%})")
    dup = index.repeated_sentences(item_id)
    if dup:
        add("overlap_sentence", f"{len(dup)} sentence(s) repeat another text word for word, for example {dup[0]!r}")
    runs = index.shared_digit_runs(item_id, source_prefix="synthetic")
    if len(runs) > o.shared_digit_strings_with_synthetic_max:
        add("overlap_digits", f"digit string(s) shared with synthetic text: {runs[0]!r}")
    internal = index.shared_digit_runs(item_id, source_prefix="recording")
    if internal:
        add("overlap_digits", f"a spoken digit string repeats another recording transcript: {internal[0]!r}", "warning")
    for label, kwargs, limit in (("domain", {"same_domain": True, "source_prefix": "recording"}, o.clip_vs_clip_domain_cosine_max),
                                 ("sibling", {"same_scenario": True, "source_prefix": "recording"}, o.clip_vs_scenario_siblings_cosine_max),
                                 ("synthetic", {"source_prefix": "synthetic"}, o.clip_vs_synthetic_cosine_max)):
        cos, near = index.nearest(item_id, **kwargs)  # type: ignore[arg-type]
        if near is not None and cos > limit:
            add(f"overlap_cosine_{label}", f"cosine {cos:.3f} to {near!r} (limit {limit})")
    return issues


def template_report(texts: dict[str, str], entities: dict[str, Sequence[tuple[str, str]]], cfg: PipelineConfig) -> dict[str, Any]:
    """Batch-level template and value caps. ``texts``: clip id to transcript; ``entities``: clip id to (class, surface) pairs.

    An opener or phrase is reported when its share of clips is above the config cap AND it occurs at least 3 times.
    """
    o = cfg.overlap
    n = len(texts)
    floor = 3  # a share cap alone would flag every single use in a small batch, so something must repeat at least this often
    openers: Counter[str] = Counter(" ".join(tokens(t)[:4]) for t in texts.values())
    phrase_clips: Counter[tuple[str, ...]] = Counter()
    for t in texts.values():
        phrase_clips.update(ngrams(tokens(t)))
    names: Counter[str] = Counter()
    by_class: dict[str, Counter[str]] = defaultdict(Counter)
    for clip_id, ents in entities.items():
        for cls, surface in ents:
            by_class[cls][surface] += 1
            if cls == "person":
                names[surface] += 1
    org_place_over = []
    for cls in ("org", "place"):
        total = sum(by_class[cls].values())
        for surface, count in by_class[cls].items():
            if total and count / total > o.org_or_place_class_share_max and total >= 50:
                org_place_over.append((cls, surface, round(count / total, 4)))
    return {
        "clips": n,
        "openers_over_cap": sorted(((k, c) for k, c in openers.items() if n and c / n > o.opener4_share_max and c >= floor), key=lambda x: -x[1]),
        "phrases_over_cap": sorted(((" ".join(k), c) for k, c in phrase_clips.items() if n and c / n > o.phrase6_share_max and c >= floor), key=lambda x: -x[1])[:50],
        "names_over_cap": sorted(((k, c) for k, c in names.items() if c > o.name_use_max), key=lambda x: -x[1]),
        "org_or_place_over_cap": sorted(org_place_over, key=lambda x: -x[2]),
        "distinct_openers": len(openers),
    }


def build_index(items: Iterable[tuple[str, str, str, str | None, str | None]], embedder: Embedder | None = None) -> OverlapIndex:
    """Index ``(item_id, text, source, domain, scenario_id)`` tuples, embedding them in one batch when an embedder is given."""
    items = list(items)
    vectors: Sequence[Sequence[float]] | None = embedder.encode([t for _, t, _, _, _ in items]) if embedder is not None else None
    index = OverlapIndex()
    for i, (item_id, text, source, domain, scenario) in enumerate(items):
        index.add(item_id, text, source, domain=domain, scenario_id=scenario, vector=vectors[i] if vectors is not None else None)
    return index

