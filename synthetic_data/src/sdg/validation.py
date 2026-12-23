"""Contracts shared by the single-model runner: the exact checks code can make on a transcript, and the similarity gate.

No LLM is used here. ``_slot_references``, ``_entity_presence`` and ``_word_count`` check slot ids, exact entity surfaces and the word-count band.
``SimilarityFilter`` is a separate duplicate check and never counts as semantic validation.
"""

from __future__ import annotations

import hashlib
import math
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from sdg.config import LoadedConfig
from sdg.models import CheckName, CheckOutcome, CheckStatus, EntitySegment, GenerationSpec, SimilarityResult


def _gapless(text: str) -> str:
    """Presence match ignores a comma or danda sitting between the required words."""
    return _norm(text).replace(",", "").replace("،", "").replace("।", "")


def _norm(text: str) -> str:
    """NFC, no ZWJ, chandrabindu as anusvara, and no nukta (हजार and हज़ार are one spelling for matching)."""
    text = unicodedata.normalize("NFC", text).replace("\u200d", "").replace("\u0901", "\u0902").replace("\u093c", "")
    text = text.replace("रुपए", "रुपये")  # both spellings are standard (1 Nov 2026)
    return " ".join(text.split())


def _pass(name: CheckName, detail: str = "") -> CheckOutcome:
    return CheckOutcome(name=name, status=CheckStatus.PASS, detail=detail)


def _fail(name: CheckName, detail: str) -> CheckOutcome:
    return CheckOutcome(name=name, status=CheckStatus.FAIL, detail=detail)


def _entity_presence(spec: GenerationSpec, spoken: str) -> CheckOutcome:
    """Each required surface is an exact string in the verbatim text (nukta and spacing folded)."""
    hay = _gapless(spoken)
    missing = [slot.slot_id for slot in spec.slots if _gapless(slot.value.surface) not in hay]
    if missing:
        surfaces = {slot.slot_id: slot.value.surface for slot in spec.slots}
        shown = [f"{item} (say exactly: {surfaces[item]})" for item in missing]
        return _fail(CheckName.ENTITY_PRESENCE, "missing " + ", ".join(shown))
    return _pass(CheckName.ENTITY_PRESENCE)


def _slot_references(spec: GenerationSpec, entities: list[EntitySegment]) -> CheckOutcome:
    known = {slot.slot_id for slot in spec.slots}
    unknown = sorted({ent.slot_id for ent in entities if ent.slot_id not in known})
    if unknown:
        return _fail(CheckName.SLOT_REFERENCES, "unknown slot " + ", ".join(unknown))
    return _pass(CheckName.SLOT_REFERENCES)


def _word_count(spec: GenerationSpec, spoken: str, tolerance: float) -> CheckOutcome:
    count = len(spoken.split())
    low = spec.word_target * (1 - tolerance)
    high = spec.word_target * (1 + tolerance)
    if low <= count <= high:
        return _pass(CheckName.WORD_COUNT, f"{count} words")
    side = "too short" if count < low else "too long"
    return _fail(CheckName.WORD_COUNT, f"{count} words is {side}; write {math.ceil(low)} to {math.floor(high)} words "
                 f"(target {spec.word_target})")


class Embedder(Protocol):
    """Embedding provider (BGE-M3, dense). Injected; no model is bundled."""

    @property
    def model_name(self) -> str: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class _Pending:
    text: str
    domain: str
    embedding: list[float]
    variant_group_id: str | None


@dataclass(frozen=True)
class _Stored:
    item_id: str
    scope: str
    domain: str
    model: str
    variant_group_id: str
    order: int
    embedding: list[float]
    text: str = ""


class _AcceptedStore:
    """Chroma collection of accepted items. Cosine is computed here, not by the index."""

    def __init__(self, path: Path | None) -> None:
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as exc:  # chromadb is an optional dependency
            raise ImportError(
                "SimilarityFilter needs chromadb; install it with: pip install -e '.[similarity]'") from exc

        settings = Settings(anonymized_telemetry=False)
        if path is None:
            client = chromadb.EphemeralClient(settings=settings)
        else:
            path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(path), settings=settings)
        self._client = client
        self._collection = client.get_or_create_collection("accepted", metadata={"hnsw:space": "cosine"})

    def close(self) -> None:
        """Release the on-disk store. Windows keeps chroma.sqlite3 locked until the client is closed."""
        close = getattr(self._client, "close", None)
        if callable(close):
            close()

    def rows(self) -> list[_Stored]:
        got = self._collection.get(include=["embeddings", "metadatas", "documents"])
        stored: list[_Stored] = []
        embeddings = _rows(got.get("embeddings"))
        metadatas = _rows(got.get("metadatas"))
        documents = _rows(got.get("documents")) or [""] * len(metadatas)
        for embedding, meta, document in zip(embeddings, metadatas, documents):
            if embedding is None or meta is None:
                continue
            stored.append(_Stored(
                item_id=str(meta["item_id"]),
                scope=str(meta["scope"]),
                domain=str(meta["domain"]),
                model=str(meta["model"]),
                variant_group_id=str(meta.get("variant_group_id") or ""),
                order=int(meta["order"]),
                embedding=[float(value) for value in embedding],
                text=str(document or ""),
            ))
        return stored

    def delete(self, item_id: str, scope: str) -> None:
        self._collection.delete(ids=[f"{scope}:{item_id}"])

    def upsert(self, item_id: str, scope: str, domain: str, model: str, text: str,
               variant_group_id: str | None, order: int, embedding: list[float]) -> None:
        vectors: list[Sequence[float] | Sequence[int]] = [embedding]
        self._collection.upsert(
            ids=[f"{scope}:{item_id}"],
            embeddings=vectors,
            documents=[text],
            metadatas=[{
                "item_id": item_id,
                "scope": scope,
                "domain": domain,
                "model": model,
                "variant_group_id": variant_group_id or "",
                "order": order,
            }],
        )


def _rows(value) -> list:
    if value is None:
        return []
    size = getattr(value, "size", None)
    if size == 0:
        return []
    return list(value)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return _dot(_unit(left), _unit(right))


def _unit(vector: Sequence[float]) -> tuple[float, ...]:
    """The vector scaled to length 1 (all zeros stays all zeros), so a cosine is one dot product."""
    norm = math.sqrt(math.fsum(v * v for v in vector))
    return tuple(v / norm for v in vector) if norm else tuple(0.0 for _ in vector)


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(left, right))))


class SimilarityFilter:
    """Exact pairwise cosine against the accepted items of the same domain, in planner order (§12).

    Briefs are compared on speaker + listener + moment + goal; scripts on ``sim_text``. Minimal-pair
    halves are exempt from each other. Accepted items are stored in Chroma, which only persists them: the
    stored items are read once when the filter opens and kept in memory per (scope, domain) as unit vectors,
    so a check is one dot product per item of its own domain and never rereads the store. The index is not
    used for the score. Independent of ``CodeValidator``.
    """

    def __init__(self, embedder: Embedder, config: LoadedConfig, *, path: Path | None = None) -> None:
        self._embedder = embedder
        self._config = config
        self._store = _AcceptedStore(path)
        self._pending: dict[tuple[str, str], _Pending] = {}
        # (scope, domain) -> item_id -> (stored row, its unit vector), loaded once from the store
        self._cache: dict[tuple[str, str], dict[str, tuple[_Stored, tuple[float, ...]]]] = {}
        self._order = 0
        for row in self._store.rows():
            self._cache.setdefault((row.scope, row.domain), {})[row.item_id] = (row, _unit(row.embedding))
            self._order = max(self._order, row.order + 1)

    def check_script(self, script_id: str, domain: str, sim_text: str, variant_group_id: str | None) -> SimilarityResult:
        return self._check("script", script_id, domain, sim_text, variant_group_id)

    def accept(self, item_id: str, domain: str, scope: str) -> None:
        """Add the item from its latest check to the comparison set."""
        pending = self._pending.get((scope, item_id))
        if pending is None or pending.domain != domain:
            raise ValueError(f"no checked {scope} item {item_id} in {domain} to accept")
        items = self._cache.setdefault((scope, domain), {})
        if item_id in items:
            order = items[item_id][0].order  # re-accepting keeps the item's place in the order
        else:
            order, self._order = self._order, self._order + 1
        self._store.upsert(
            item_id, scope, domain, self._embedder.model_name, pending.text,
            pending.variant_group_id, order, pending.embedding,
        )
        row = _Stored(item_id=item_id, scope=scope, domain=domain, model=self._embedder.model_name,
                      variant_group_id=pending.variant_group_id or "", order=order, embedding=pending.embedding,
                      text=pending.text)
        items[item_id] = (row, _unit(pending.embedding))

    def remove(self, scope: str, domain: str, item_id: str) -> None:
        """Take an accepted item out of the comparison set (its slot was swapped, or its pair was rejected).
        A no-op when the item is not in the set."""
        self._pending.pop((scope, item_id), None)
        if self._cache.get((scope, domain), {}).pop(item_id, None) is not None:
            self._store.delete(item_id, scope)

    def text_of(self, scope: str, domain: str, item_id: str) -> str | None:
        """The text of an accepted item, for showing a writer what not to sound like."""
        entry = self._cache.get((scope, domain), {}).get(item_id)
        return None if entry is None else entry[0].text or None

    def close(self) -> None:
        """Release the store. Safe to call more than once."""
        close = getattr(self._store, "close", None)
        if callable(close):
            close()

    def _check(self, scope: Literal["script"], item_id: str, domain: str, text: str,
               variant_group_id: str | None) -> SimilarityResult:
        vectors = self._embedder.embed((text,))
        if len(vectors) != 1:
            raise ValueError(f"embedder returned {len(vectors)} vectors for one text")
        embedding = [float(value) for value in vectors[0]]
        self._pending[(scope, item_id)] = _Pending(text, domain, embedding, variant_group_id)
        settings = self._config.pipeline.similarity
        nearest_id, max_cosine = self._nearest(scope, item_id, domain, embedding, variant_group_id)
        threshold = settings.threshold_script
        mode = settings.mode
        return SimilarityResult(
            scope=scope,
            model=self._embedder.model_name,
            mode=mode,
            max_cosine=max_cosine,
            nearest_id=nearest_id,
            threshold=threshold,
            threshold_version=None if mode == "record_only" and threshold is None else settings.calibration_version,
        )

    def _nearest(self, scope: str, item_id: str, domain: str, embedding: list[float],
                 variant_group_id: str | None) -> tuple[str | None, float | None]:
        model = self._embedder.model_name
        unit = _unit(embedding)
        best: tuple[float, int, str] | None = None  # (score, order, item_id); a tie keeps the earlier item
        for row, vector in self._cache.get((scope, domain), {}).values():
            if row.item_id == item_id or row.model != model:
                continue
            if variant_group_id and row.variant_group_id == variant_group_id:
                continue
            score = _dot(unit, vector)
            if best is None or score > best[0] or (score == best[0] and row.order < best[1]):
                best = (score, row.order, row.item_id)
        return (None, None) if best is None else (best[2], best[0])
