"""Anthropic and Azure writers for the single-model runner.

    SDG_BACKEND=anthropic  SDG_TEXT_MODEL=claude-haiku-5-5  ANTHROPIC_API_KEY
    SDG_BACKEND=azure      SDG_TEXT_MODEL=gpt-6-luna        AZURE_API_KEY, AZURE_ENDPOINT

Haiku 5.5 uses adaptive thinking and rejects temperature. GPT-6 Luna is called
on the Azure Responses API with reasoning effort and a reasoning summary. The
thinking text, thinking-token count, latency, and estimated list-price cost are
placed on ``LLMResponse.raw`` so the runner can store them with each attempt.
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from http.client import IncompleteRead
from pathlib import Path

from sdg.config import LoadedConfig
from sdg.models import LLMRequest, LLMResponse
from sdg.providers import Providers

REPO = Path(__file__).resolve().parents[1]
RETRY_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529})
MAX_TRIES = 6
CALL_TIMEOUT_S = float(os.environ.get("SDG_LLM_TIMEOUT", "300"))
EFFORT = os.environ.get("SDG_EFFORT", "medium").strip().lower() or "medium"
#: Raises the pipeline output cap for this process. GPT-6 high effort was filling 16384 tokens with thinking and cutting off the clip.
OUTPUT_CAP = int(os.environ.get("SDG_MAX_OUTPUT_TOKENS", "0") or "0")
BENCH_LOG = os.environ.get("SDG_BENCH_LOG", "")
_BENCH_LOCK = threading.Lock()
CACHE_MARK = "@@CACHE@@"


def bench_row(row: dict) -> None:
    if not BENCH_LOG:
        return
    with _BENCH_LOCK, open(BENCH_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _env_file() -> dict[str, str]:
    values: dict[str, str] = {}
    env = REPO / ".env"
    if not env.is_file():
        return values
    for line in env.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def _setting(name: str) -> str:
    return os.environ.get(name, "").strip() or _env_file().get(name, "").strip()


class LLMCallError(RuntimeError):
    pass


class EmptyReply(RuntimeError):
    pass


def _int(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _split_prompt(prompt: str) -> tuple[str, str]:
    if CACHE_MARK in prompt:
        prefix, tail = prompt.split(CACHE_MARK, 1)
        return prefix.strip(), tail.strip()
    return "", prompt.replace(CACHE_MARK, "").strip()


def _haiku_cost(usage: dict) -> float:
    """Published Claude Haiku 5.5 list price. Output includes thinking tokens."""
    prompt = int(usage.get("input_tokens") or 0)
    cache_read = int(usage.get("cache_read_input_tokens") or 0)
    cache_write = int(usage.get("cache_creation_input_tokens") or 0)
    output = int(usage.get("output_tokens") or 0)
    billed_input = prompt + cache_read + cache_write
    big = billed_input > 100_000
    in_rate, out_rate = (0.50, 2.50) if big else (0.10, 0.50)
    read_rate = 0.05 if big else 0.01
    write_rate = 0.625 if big else 0.125
    return (prompt * in_rate + cache_read * read_rate + cache_write * write_rate + output * out_rate) / 1_000_000


def _luna_cost(input_tokens: int, output_tokens: int, cached_tokens: int) -> float:
    """Published GPT-6 Luna list price. Output includes reasoning tokens. No regional premium."""
    uncached = max(0, input_tokens - max(0, cached_tokens))
    big = input_tokens > 272_000
    in_mult, out_mult = (2.0, 1.5) if big else (1.0, 1.0)
    return (uncached * 0.10 * in_mult + cached_tokens * 0.01 * in_mult + output_tokens * 0.50 * out_mult) / 1_000_000


def _thinking_tokens(usage: dict):
    details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    if not isinstance(details, dict):
        details = {}
    for source in (details, usage):
        for key in ("thinking_tokens", "reasoning_tokens"):
            found = _int(source.get(key))
            if found is not None:
                return found
    return None


class HostedWriter:
    def __init__(self, backend: str, model: str, key: str, endpoint: str = "") -> None:
        self.backend = backend
        self.model = model
        self._key = key
        self.endpoint = endpoint.rstrip("/")
        self._lock = threading.Lock()
        self.calls = 0
        self.retries = 0
        self.spent = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.thinking_tokens = 0
        self.latencies: list[float] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        prefix, tail = _split_prompt(request.prompt)
        data = None
        latency_ms = 0.0
        for attempt in range(1, MAX_TRIES + 1):
            started = time.perf_counter()
            try:
                data = self._call(prefix, tail, request.max_output_tokens)
                latency_ms = (time.perf_counter() - started) * 1000.0
            except urllib.error.HTTPError as error:
                latency_ms = (time.perf_counter() - started) * 1000.0
                detail = self._redact(error.read().decode("utf-8", errors="replace"))
                bench_row({"backend": self.backend, "model": self.model, "attempt": attempt,
                           "latency_ms": round(latency_ms), "error": f"HTTP {error.code}", "detail": detail[:300], "t": time.time()})
                if error.code not in RETRY_CODES or attempt == MAX_TRIES:
                    raise LLMCallError(f"HTTP {error.code}: {detail[:500]}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, IncompleteRead) as exc:
                latency_ms = (time.perf_counter() - started) * 1000.0
                bench_row({"backend": self.backend, "model": self.model, "attempt": attempt,
                           "latency_ms": round(latency_ms), "error": type(exc).__name__, "t": time.time()})
                if attempt == MAX_TRIES:
                    raise
            else:
                break
            with self._lock:
                self.retries += 1
            time.sleep(min(60.0, 2.0 ** attempt) * (0.5 + random.random()))
        text, thinking, usage, returned = self._parse(data)
        if returned and not (returned == self.model or returned.startswith(self.model)):
            raise LLMCallError(f"response model was {returned}")
        thinking_tokens = _thinking_tokens(usage)
        prompt_tokens = _int(usage.get("prompt_tokens"))
        completion_tokens = _int(usage.get("completion_tokens"))
        cost = usage.get("cost")
        with self._lock:
            self.calls += 1
            self.latencies.append(latency_ms)
            if isinstance(cost, (int, float)):
                self.spent += float(cost)
            if prompt_tokens:
                self.prompt_tokens += prompt_tokens
            if completion_tokens:
                self.completion_tokens += completion_tokens
            if thinking_tokens:
                self.thinking_tokens += thinking_tokens
        bench_row({
            "backend": self.backend, "model": returned or self.model, "attempt": 1, "latency_ms": round(latency_ms),
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "thinking_tokens": thinking_tokens,
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "cost": cost, "thinking_chars": len(thinking), "reply_chars": len(text),
            "finish": data.get("stop_reason") or data.get("status"), "empty": not text.strip(), "t": time.time(),
        })
        if not text.strip():
            raise EmptyReply(f"empty content (finish={data.get('stop_reason') or data.get('status')})")
        raw = {
            "provider": self.backend,
            "id": data.get("id"),
            "usage": usage,
            "thinking": thinking,
            "thinking_tokens": thinking_tokens,
            "effort": EFFORT,
            "temperature_sent": None,
            "latency_ms": round(latency_ms),
            "cost_basis": "published list price; Azure regional premium not included",
        }
        return LLMResponse(text=text, model=returned or self.model, raw=raw)

    def _call(self, prefix: str, tail: str, max_tokens: int) -> dict:
        if OUTPUT_CAP > 0:
            max_tokens = max(max_tokens, OUTPUT_CAP)
        if self.backend == "anthropic":
            return self._anthropic(prefix, tail, max_tokens)
        if self.backend == "azure":
            return self._azure(prefix, tail, max_tokens)
        raise LLMCallError(f"unknown backend {self.backend}")

    def _anthropic(self, prefix: str, tail: str, max_tokens: int) -> dict:
        body: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": EFFORT},
            "messages": [{"role": "user", "content": tail or "."}],
        }
        if prefix:
            block: dict = {"type": "text", "text": prefix}
            if len(prefix) >= 2000:
                block["cache_control"] = {"type": "ephemeral"}
            body["system"] = [block]
        return self._post(
            "https://api.anthropic.com/v1/messages",
            body,
            {"x-api-key": self._key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        )

    def _azure(self, prefix: str, tail: str, max_tokens: int) -> dict:
        text = f"{prefix}\n\n{tail}".strip() if prefix else tail
        body = {
            "model": self.model,
            "input": text,
            "max_output_tokens": max_tokens,
            "reasoning": {"effort": EFFORT, "summary": "detailed"},
        }
        return self._post(
            f"{self.endpoint}/responses",
            body,
            {"Authorization": f"Bearer {self._key}", "api-key": self._key, "Content-Type": "application/json"},
        )

    def _post(self, url: str, body: dict, headers: dict) -> dict:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=encoded, method="POST", headers=headers)
        with urllib.request.urlopen(request, timeout=CALL_TIMEOUT_S) as response:
            return json.loads(response.read().decode("utf-8"))

    def _parse(self, data: dict) -> tuple[str, str, dict, str]:
        if self.backend == "anthropic":
            return self._parse_anthropic(data)
        return self._parse_azure(data)

    def _parse_anthropic(self, data: dict) -> tuple[str, str, dict, str]:
        thinking, text = [], []
        for block in data.get("content") or []:
            kind = block.get("type")
            if kind == "thinking":
                thinking.append(str(block.get("thinking") or ""))
            elif kind == "text":
                text.append(str(block.get("text") or ""))
        usage_in = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        thinking_tokens = _thinking_tokens(usage_in)
        prompt = int(usage_in.get("input_tokens") or 0)
        completion = int(usage_in.get("output_tokens") or 0)
        cached = int(usage_in.get("cache_read_input_tokens") or 0)
        cache_write = int(usage_in.get("cache_creation_input_tokens") or 0)
        cost = round(_haiku_cost(usage_in), 8)
        usage = {
            "cost": cost,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "completion_tokens_details": {"reasoning_tokens": thinking_tokens},
            "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": cache_write},
            "input_tokens": prompt,
            "output_tokens": completion,
            "cache_read_input_tokens": cached,
            "cache_creation_input_tokens": cache_write,
        }
        return "".join(text), "\n\n".join(part for part in thinking if part).strip(), usage, str(data.get("model") or "")

    def _parse_azure(self, data: dict) -> tuple[str, str, dict, str]:
        thinking, text = [], []
        for item in data.get("output") or []:
            if item.get("type") == "reasoning":
                for part in item.get("summary") or []:
                    if isinstance(part, dict):
                        thinking.append(str(part.get("text") or part.get("summary_text") or ""))
                    elif part:
                        thinking.append(str(part))
            if item.get("type") == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("type") in (None, "output_text", "text"):
                        text.append(str(part.get("text") or ""))
        usage_in = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt = int(usage_in.get("input_tokens") or usage_in.get("prompt_tokens") or 0)
        completion = int(usage_in.get("output_tokens") or usage_in.get("completion_tokens") or 0)
        in_details = usage_in.get("input_tokens_details") or usage_in.get("prompt_tokens_details") or {}
        cached = int(in_details.get("cached_tokens") or 0) if isinstance(in_details, dict) else 0
        thinking_tokens = _thinking_tokens(usage_in)
        cost = round(_luna_cost(prompt, completion, cached), 8)
        usage = {
            "cost": cost,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "completion_tokens_details": {"reasoning_tokens": thinking_tokens},
            "prompt_tokens_details": {"cached_tokens": cached},
            "input_tokens": prompt,
            "output_tokens": completion,
        }
        return "".join(text), "\n\n".join(part for part in thinking if part).strip(), usage, str(data.get("model") or "")

    def _redact(self, text: str) -> str:
        return text.replace(self._key, "[redacted]") if self._key and self._key in text else text


class BlankOnEmpty:
    def __init__(self, inner: HostedWriter) -> None:
        self._inner = inner

    def complete(self, request: LLMRequest) -> LLMResponse:
        try:
            return self._inner.complete(request)
        except EmptyReply:
            return LLMResponse(text="", model=self._inner.model, raw={"error": "empty", "provider": self._inner.backend})


def build(config: LoadedConfig) -> Providers:
    del config
    backend = os.environ.get("SDG_BACKEND", "").strip().lower()
    if backend not in ("anthropic", "azure"):
        raise SystemExit("set SDG_BACKEND=anthropic or SDG_BACKEND=azure")
    if backend == "anthropic":
        model = os.environ.get("SDG_TEXT_MODEL", "claude-haiku-5-5").strip()
        key = _setting("ANTHROPIC_API_KEY")
        if not key:
            raise SystemExit("ANTHROPIC_API_KEY is missing from the environment and from .env")
        client = HostedWriter("anthropic", model, key)
    else:
        model = os.environ.get("SDG_TEXT_MODEL", "gpt-6-luna").strip()
        key = _setting("AZURE_API_KEY")
        endpoint = _setting("AZURE_ENDPOINT")
        if not key or not endpoint:
            raise SystemExit("AZURE_API_KEY and AZURE_ENDPOINT are required in the environment or .env")
        client = HostedWriter("azure", model, key, endpoint)
    from llm_provider import HashEmbedder

    return Providers(
        llm=BlankOnEmpty(client),
        embedder=HashEmbedder(),
        summary=lambda: (
            f"{client.calls} calls, {client.retries} retries, "
            f"prompt {client.prompt_tokens}, completion {client.completion_tokens}, "
            f"thinking {client.thinking_tokens}, estimated ${client.spent:.4f}"
        ),
    )


def _scripts_on_path() -> None:
    scripts = str(Path(__file__).resolve().parent)
    if scripts not in sys.path:
        sys.path.insert(0, scripts)


_scripts_on_path()
