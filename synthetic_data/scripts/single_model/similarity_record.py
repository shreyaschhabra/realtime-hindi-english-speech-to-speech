"""Granite similarity for the one-call runner (record 1 Nov 2026; enforce 1 Nov 2026, owner decision).

Each transcript's entity-masked text (``views.sim_text``) is embedded with Granite and compared with the earlier accepted transcripts of the same
domain in the same run (the other half of its own minimal pair is exempt). Rule when enforcing: a transcript is blocked when some accepted
transcript has cosine >= ``threshold`` AND shares at least ``min_shared`` 4-word runs of real words with it (runs that contain an entity mask
such as ``<amount_inr>`` do not count). This combined rule is the candidate from docs/research/single_model/tuning_reasoning/similarity.md:
precision 0.80 against 0.38 for cosine alone on the labelled sample, replay rejection 23% against 63%. A blocked transcript is not added.
"""
from __future__ import annotations

import os
import threading
from collections import defaultdict

MODEL = "ibm-granite/granite-embedding-97m-multilingual-r2"


def four_grams(text: str) -> set[tuple[str, ...]]:
    words = [w.strip("।?!,;:—…॰\"'“”‘’-") for w in text.split()]
    words = [w for w in words if w]
    return {tuple(words[i:i + 4]) for i in range(len(words) - 3)
            if all(w and not (w.startswith("<") and w.endswith(">")) for w in words[i:i + 4])}


class SimilarityRecorder:
    """Thread-safe. ``check_and_add`` scores a transcript against its domain and adds it unless it is blocked."""

    def __init__(self, model_name: str = MODEL) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        from sentence_transformers import SentenceTransformer  # optional dependency: pip install sentence-transformers

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._lock = threading.Lock()
        self._by_domain: dict[str, list[tuple[str, str | None, list[float], str, set]]] = defaultdict(list)

    def _embed(self, text: str) -> list[float]:
        return [float(x) for x in self._model.encode([text], normalize_embeddings=True)[0]]

    def add(self, script_id: str, domain: str, group: str | None, text: str) -> None:
        """Add an already accepted transcript (used on resume) without scoring it."""
        vec = self._embed(text)
        with self._lock:
            self._by_domain[domain].append((script_id, group, vec, text, four_grams(text)))

    def check_and_add(self, script_id: str, domain: str, group: str | None, text: str,
                      threshold: float | None, min_shared: int, enforce: bool) -> tuple[bool, dict, str]:
        """Returns (blocked, info, text of the blocking transcript). Not blocked = added to the domain's accepted set."""
        vec, grams = self._embed(text), four_grams(text)
        with self._lock:
            best, nearest, block = None, None, None
            for other_id, other_group, other, other_text, other_grams in self._by_domain[domain]:
                if group and other_group == group:
                    continue  # minimal-pair halves are meant to be near-identical
                cos = sum(a * b for a, b in zip(vec, other))
                if best is None or cos > best:
                    best, nearest = cos, other_id
                if threshold is not None and cos >= threshold:
                    shared = len(grams & other_grams)
                    if shared >= min_shared and (block is None or cos > block[1]):
                        block = (other_id, cos, shared, other_text)
            info = {"model": self.model_name, "mode": "enforce" if enforce else "record_only", "threshold": threshold, "min_shared_4grams": min_shared,
                    "max_cos": None if best is None else round(best, 4), "nearest": nearest, "compared_with": len(self._by_domain[domain])}
            if block is not None:
                info.update(blocked_by=block[0], blocked_cos=round(block[1], 4), blocked_shared_4grams=block[2])
            blocked = enforce and block is not None
            if not blocked:
                self._by_domain[domain].append((script_id, group, vec, text, grams))
        return blocked, info, (block[3] if blocked else "")
