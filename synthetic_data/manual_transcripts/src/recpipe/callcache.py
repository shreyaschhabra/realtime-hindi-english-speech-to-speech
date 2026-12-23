"""Append-only archive of every model call, plus a caching wrapper.

The PS asks for a pipeline that rebuilds every record from archived outputs (LLM non-determinism is tolerated). So every call is
written to a JSONL file the first time and answered from it afterwards; a resumed or repeated run asks the provider for nothing it
already has. The archive is never edited; a malformed line is an error, not something to skip.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class ArchiveError(ValueError):
    """The archive file is damaged; the message says which line."""


@dataclass(frozen=True)
class LLMRequest:
    """Everything that can change an answer. Two requests with equal fields share one archive entry."""

    model: str
    messages: tuple[dict[str, str], ...]
    params: dict[str, Any] = field(default_factory=dict)
    purpose: str = ""  # free label for humans (for example 'seed r3-rec-banking-001'); not part of the key

    def key(self) -> str:
        body = {"model": self.model, "messages": list(self.messages), "params": self.params}
        text = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LLMResponse:
    text: str
    meta: dict[str, Any] = field(default_factory=dict)  # provider id, token counts, cost: whatever the provider reports


class LLMClient(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse: ...


class CallArchive:
    """JSONL file keyed by request hash. Safe to share between threads of one process."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()
        self._entries: dict[str, LLMResponse] = {}
        if self._path.exists():
            self._load()

    def _load(self) -> None:
        for number, line in enumerate(self._path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                self._entries[row["key"]] = LLMResponse(text=row["text"], meta=row.get("meta", {}))
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ArchiveError(f"{self._path}:{number}: unreadable archive line ({exc})") from exc

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, request: LLMRequest) -> LLMResponse | None:
        return self._entries.get(request.key())

    def put(self, request: LLMRequest, response: LLMResponse) -> None:
        key = request.key()
        row = {"key": key, "model": request.model, "purpose": request.purpose, "params": request.params,
               "messages": list(request.messages), "text": response.text, "meta": response.meta}
        with self._lock:
            if key in self._entries:
                return  # first answer wins; the archive never changes an entry
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            self._entries[key] = response


class CachingLLM:
    """Wraps a client: answers from the archive when it can, otherwise calls the client and archives the answer."""

    def __init__(self, client: LLMClient, archive: CallArchive) -> None:
        self._client = client
        self._archive = archive
        self.hits = 0
        self.misses = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        cached = self._archive.get(request)
        if cached is not None:
            self.hits += 1
            return cached
        response = self._client.complete(request)
        self._archive.put(request, response)
        self.misses += 1
        return response
