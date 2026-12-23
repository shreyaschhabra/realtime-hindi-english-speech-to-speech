"""The writer-model client for the single-model runner: OpenRouter, AICredits, or a local vLLM server.

Use it with:  python scripts/single_model/bplus_run.py --provider scripts/llm_provider.py:build ...
Local model: set SDG_LLM_BASE_URL=http://host:8000/v1 and SDG_TEXT_MODEL=<name the server serves> (no key needed; SDG_LLM_THINKING=0|1 sets
chat_template_kwargs.enable_thinking). The file lives outside the `sdg` package so the package stays free of HTTP clients.

The client is shared by all worker threads, so its counters are locked. Transient failures (rate limits, 5xx, timeouts, dropped connections,
cut-off bodies, `http.client.IncompleteRead`) are retried with backoff. HTTP 402 and 400 are not. Anything else raises `LLMCallError`.
OpenRouter `reasoning.max_tokens` stays 8000. Call marks record latency and limiter wait (`scripts/call_marks.py`).
"""

from __future__ import annotations

import hashlib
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
MUSE_MODEL = os.environ.get("SDG_TEXT_MODEL", "meta/muse-spark-1.3-contributor")
BENCH_LOG = os.environ.get("SDG_BENCH_LOG", "")
_BENCH_LOCK = threading.Lock()


def bench_row(row: dict) -> None:
    if BENCH_LOG:
        with _BENCH_LOCK, open(BENCH_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + chr(10))

#: Gateways that serve the model under the same id. OpenRouter is used when its key is set, else aicredits.
GATEWAYS = (("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"), ("AICREDITS_API_KEY", "https://api.aicredits.in/v1"))
RETRY_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529})  # 52x: provider-side errors seen in the 140 h run
MAX_TRIES = 6
#: Seconds to wait for one reply. 180 suits a hosted model; a local GPU with long replies may need more (SDG_LLM_TIMEOUT=600).
CALL_TIMEOUT_S = float(os.environ.get("SDG_LLM_TIMEOUT", "180"))
#: Calls per minute shared by every domain thread. 0 means no limit. Set it from the writer model's real limit, and
#: lower it if runs hit 429s (a pilot run with --workers 1 shows the cost and the limit first).
CALLS_PER_MINUTE = int(os.environ.get("SDG_CALLS_PER_MINUTE", "0"))
#: OpenRouter reasoning budget for brief, writer, and judge. The same field the judge already sent
#: (``reasoning.max_tokens``); a half-hour call returned HTTP 200 with it. AICredits does not get the field.
#: OpenRouter counts reasoning inside ``max_tokens``, so the output cap in pipeline.yaml stays above this.
REASONING_MAX_TOKENS = 8000
#: ``SDG_REASONING`` picks the thinking setting sent to OpenRouter. Unset keeps ``reasoning.max_tokens`` = 8000 (the old behaviour).
#: ``effort:minimal|low|medium|high`` sends ``reasoning.effort`` instead. Measured on the writer model (2 Nov 2026): ``max_tokens`` below 8000 does
#: not lower the thinking, ``effort`` does; reasoning cannot be turned off ("Reasoning is mandatory for this endpoint").
REASONING_SETTING = os.environ.get("SDG_REASONING", "").strip().lower()


#: ``SDG_PROVIDER`` chooses which OpenRouter providers may serve a call (a model can have many, at very different prices; on 2 Nov 2026
#: deepseek/deepseek-v4.1-flash listed about 40 with output from $0.14 to $1.80 per million tokens, while the Muse writer has one).
#:   sort:price | sort:throughput | sort:latency   rank the providers
#:   only:A,B      use only these (strict; fallback stays inside the list)       ignore:A,B   never use these
#:   order:A,B     try these first, then the rest                                 {...}        a full OpenRouter ``provider`` object as JSON
#: Cheaper providers can serve a lower-precision copy of the model (fp8 or fp4); check the output before pinning one. Unset sends nothing.
PROVIDER_SETTING = os.environ.get("SDG_PROVIDER", "").strip()


def provider_payload() -> dict | None:
    s = PROVIDER_SETTING
    if not s:
        return None
    if s.startswith("{"):
        return json.loads(s)
    kind, _, value = s.partition(":")
    names = [x.strip() for x in value.split(",") if x.strip()]
    if kind == "sort" and value in ("price", "throughput", "latency"):
        return {"sort": value}
    if kind in ("only", "order", "ignore") and names:
        return {kind: names}
    raise SystemExit(f"SDG_PROVIDER={s!r} is not sort:price|throughput|latency, only:A,B, order:A,B, ignore:A,B or a JSON object")


def reasoning_payload() -> dict:
    kind, _, value = REASONING_SETTING.partition(":")
    if kind == "effort" and value in ("minimal", "low", "medium", "high"):
        return {"effort": value}
    if kind == "max_tokens" and value.isdigit():
        return {"max_tokens": int(value)}
    if REASONING_SETTING:
        raise SystemExit(f"SDG_REASONING={REASONING_SETTING!r} is not effort:minimal|low|medium|high or max_tokens:N")
    return {"max_tokens": REASONING_MAX_TOKENS}
#: Send the request seed to the API (SDG_SEND_SEED=1). Off by default: not every provider accepts the field, and
#: the run's llm_cache.jsonl is what makes a run reproducible, seed or not.
SEND_SEED = os.environ.get("SDG_SEND_SEED", "") == "1"
PROGRESS_EVERY = 200  # print the running spend after this many calls


class RateLimiter:
    """One limiter for all threads: spaces calls evenly (``calls_per_minute``) and lets every thread wait out a 429.

    The clock and the sleep are injectable so the spacing can be tested without waiting.
    """

    def __init__(self, calls_per_minute: int, *, clock=time.monotonic, sleep=time.sleep) -> None:
        self._gap = 60.0 / calls_per_minute if calls_per_minute > 0 else 0.0
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next = 0.0  # the earliest time the next call may start

    def wait(self) -> float:
        """Block until this call may start. Returns the milliseconds spent waiting on this limiter."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self._gap
            delay = start - now
        if delay > 0:
            self._sleep(delay)
        return delay * 1000.0

    def back_off(self, seconds: float) -> None:
        """A thread was rate limited: no thread starts a call for ``seconds``."""
        with self._lock:
            self._next = max(self._next, self._clock() + seconds)


class LLMCallError(RuntimeError):
    """A call failed in a way that retrying will not fix (bad key, bad request, wrong model)."""


class MuseEmpty(RuntimeError):
    pass


def _env_file() -> dict[str, str]:
    values: dict[str, str] = {}
    env = REPO / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            name, value = stripped.split("=", 1)
            values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def read_gateway() -> tuple[str, str]:
    """``(base_url, key)``. ``SDG_LLM_BASE_URL`` (a vLLM or other OpenAI-compatible server, for example ``http://host:8000/v1``) wins and
    needs no key (``SDG_LLM_API_KEY`` if the server wants one); set ``SDG_TEXT_MODEL`` to the model name the server serves. Otherwise the
    first gateway whose key is in the environment or in ``.env``."""
    local = os.environ.get("SDG_LLM_BASE_URL", "").strip().rstrip("/")
    if local:
        return local, os.environ.get("SDG_LLM_API_KEY", "EMPTY")
    file = _env_file()
    for name, base in GATEWAYS:
        found = os.environ.get(name) or file.get(name, "")
        if found:
            return base, found
    raise SystemExit("no API key: set OPENROUTER_API_KEY (or AICREDITS_API_KEY) in the environment or in .env")


PLAN_LIMIT_REPLIES = ("Upgrade your plan to continue",)


def _parse_body(raw: str) -> dict:
    """A chat completion as JSON, or (some OpenAI-compatible bridges, 1 Nov 2026) an event stream of chunks, joined into the same shape.
    A bridge that is out of plan answers with a fixed sentence; that is raised as an error, never treated as a transcript."""
    text = raw.lstrip()
    if not any(line.startswith("data:") for line in text.splitlines()):  # keep-alive comments (": keepalive") may come first
        return json.loads(raw)
    content, usage, model, finish = [], None, "", None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
            continue
        chunk = json.loads(line[5:])
        model = chunk.get("model") or model
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            content.append((choice.get("delta") or {}).get("content") or "")
            finish = choice.get("finish_reason") or finish
    joined = "".join(content)
    if joined.strip() in PLAN_LIMIT_REPLIES:
        raise LLMCallError(f"the endpoint refused: {joined.strip()!r} (its account is out of plan)")
    return {"model": model, "usage": usage or {}, "choices": [{"message": {"content": joined}, "finish_reason": finish}]}


def read_key() -> str:
    return read_gateway()[1]


def redact(text: str, key: str) -> str:
    return text.replace(key, "[redacted]") if key and key in text else text


class HashEmbedder:
    """Stand-in embedder (character 3-gram hashing, 256 dims, unit length). Used so the benchmark needs no torch or model download;
    similarity runs in record_only mode, so it changes no decision."""
    model_name = "stand-in-hash-256"

    def embed(self, texts):
        import math
        out = []
        for t in texts:
            v = [0.0] * 256
            t = " ".join(str(t).split())
            for i in range(max(1, len(t) - 2)):
                v[int.from_bytes(hashlib.md5(t[i:i + 3].encode("utf-8")).digest()[:2], "big") % 256] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


CACHE_MARK = "@@CACHE@@"  # stable prefix before this mark; the per-clip tail after it is not cached


def messages_for(base: str, prompt: str) -> list[dict]:
    """OpenRouter caches the stable prefix. Other gateways get one user message and no cache field."""
    if CACHE_MARK in prompt:
        prefix, tail = prompt.split(CACHE_MARK, 1)
        prefix, tail = prefix.strip(), tail.strip()
    else:
        prefix, tail = "", prompt.strip()
    if "openrouter" in base and prefix:
        return [
            {"role": "system", "content": [
                {"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}},
            ]},
            {"role": "user", "content": tail or "."},
        ]
    text = f"{prefix}\n\n{tail}".strip() if prefix else prompt.replace(CACHE_MARK, "").strip()
    return [{"role": "user", "content": text}]


class MuseClient:
    def __init__(self, key: str, limiter: RateLimiter | None = None, base: str | None = None, marks=None) -> None:
        self._key = key
        self._base = base or GATEWAYS[-1][1]
        self._limiter = limiter or RateLimiter(CALLS_PER_MINUTE)
        self._marks = marks
        self._lock = threading.Lock()
        self.spent = 0.0
        self.calls = 0
        self.retries = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        payload = {
            "model": MUSE_MODEL,
            "messages": messages_for(self._base, request.prompt),
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
        }
        if "openrouter" in self._base:
            payload["usage"] = {"include": True}  # OpenRouter reports the cost of each call only when asked
            if os.environ.get("SDG_SESSION_ID"):
                payload["session_id"] = os.environ["SDG_SESSION_ID"]  # sticky routing keeps the prompt cache warm
            # All three roles. A 256 cap left the judge no room to apply the rulebook. AICredits is unchanged.
            payload["reasoning"] = reasoning_payload()
            if provider_payload():
                payload["provider"] = provider_payload()
        if os.environ.get("SDG_LLM_THINKING") in ("0", "1"):  # local Qwen-style chat templates: switch the thinking block off or on
            payload["chat_template_kwargs"] = {"enable_thinking": os.environ["SDG_LLM_THINKING"] == "1"}
        if SEND_SEED:
            payload["seed"] = int.from_bytes(hashlib.sha256(request.seed.encode("utf-8")).digest()[:4], "big") >> 1
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        data = None
        raw_body = ""
        for attempt in range(1, MAX_TRIES + 1):
            waited_ms = self._limiter.wait()
            http = urllib.request.Request(
                f"{self._base}/chat/completions", data=body, method="POST",
                headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
            started = time.perf_counter()
            try:
                with urllib.request.urlopen(http, timeout=CALL_TIMEOUT_S) as response:
                    raw_body = response.read().decode("utf-8", errors="replace")
                latency_ms = (time.perf_counter() - started) * 1000.0
                data = _parse_body(raw_body)
            except urllib.error.HTTPError as error:
                latency_ms = (time.perf_counter() - started) * 1000.0
                detail = redact(error.read().decode("utf-8", errors="replace"), self._key)
                self._mark_error(request, attempt, latency_ms, waited_ms, type(error).__name__, error.code)
                bench_row({"role": request.role, "attempt": attempt, "latency_ms": round(latency_ms), "waited_ms": round(waited_ms), "error": "HTTP %s" % error.code, "detail": detail[:200], "t": time.time()})
                if error.code not in RETRY_CODES or attempt == MAX_TRIES:
                    raise LLMCallError(f"HTTP {error.code}: {detail[:500]}") from None
                if error.code == 429:  # every thread waits, not only this one
                    self._limiter.back_off(min(60.0, 2.0 ** attempt))
            # IncompleteRead is a cut-off chunked body (base HTTPException). Named on purpose:
            # HTTPError is handled above, so a 402 or 400 is not retried as a dropped connection.
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError,
                    IncompleteRead) as exc:
                latency_ms = (time.perf_counter() - started) * 1000.0
                self._mark_error(request, attempt, latency_ms, waited_ms, type(exc).__name__, "")
                bench_row({"role": request.role, "attempt": attempt, "latency_ms": round(latency_ms), "waited_ms": round(waited_ms), "error": type(exc).__name__, "t": time.time()})
                if attempt == MAX_TRIES:
                    raise
            else:
                returned = str(data.get("model") or "")
                if returned and not (returned == MUSE_MODEL or returned.startswith(MUSE_MODEL)):
                    self._mark_error(request, attempt, latency_ms, waited_ms, "LLMCallError", "")
                    raise LLMCallError(f"response model was {returned}")
                _u = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                _c0 = (data.get("choices") or [{}])[0]
                _txt = (_c0.get("message") or {}).get("content") or ""
                bench_row({"role": request.role, "attempt": attempt, "latency_ms": round(latency_ms), "waited_ms": round(waited_ms),
                           "returned_model": returned, "finish": _c0.get("finish_reason"), "prompt_tokens": _u.get("prompt_tokens"),
                           "completion_tokens": _u.get("completion_tokens"), "reasoning_tokens": (_u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                           "cached_tokens": (_u.get("prompt_tokens_details") or {}).get("cached_tokens"), "cost": _u.get("cost"),
                           "empty": not str(_txt).strip(), "provider": data.get("provider"), "t": time.time()})
                self._mark_ok(request, attempt, latency_ms, waited_ms, _reasoning_tokens(data))
                break
            with self._lock:
                self.retries += 1
            time.sleep(min(60.0, 2.0 ** attempt) * (0.5 + random.random()))
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        cost = usage.get("cost")
        with self._lock:
            self.calls += 1
            call = self.calls
            if isinstance(cost, (int, float)):
                self.spent += float(cost)
            if call % PROGRESS_EVERY == 0:
                print(f"  [{call} calls, {self.retries} retries, spent {self.spent:.4f}]", flush=True)
        choices = data.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(str(part.get("text") or "") if isinstance(part, dict) else str(part) for part in content)
        content = redact(str(content), self._key)
        if not content.strip():
            reason = choices[0].get("finish_reason") if choices else None
            raise MuseEmpty(f"empty content (finish_reason={reason}, call {call})")
        safe = data if any(line.startswith("data:") for line in raw_body.splitlines()) else json.loads(redact(raw_body, self._key))
        return LLMResponse(text=content, model=MUSE_MODEL, raw=safe if isinstance(safe, dict) else {})

    def _mark_ok(self, request: LLMRequest, attempt: int, latency_ms: float, waited_ms: float, reasoning) -> None:
        if self._marks is None:
            return
        self._marks.ok(
            role=request.role, slot=_slot(request.seed), attempt=attempt,
            latency_ms=latency_ms, limiter_wait_ms=waited_ms, reasoning_tokens=reasoning)

    def _mark_error(self, request: LLMRequest, attempt: int, latency_ms: float, waited_ms: float,
                    error: str, http) -> None:
        if self._marks is None:
            return
        self._marks.error(
            role=request.role, slot=_slot(request.seed), attempt=attempt,
            latency_ms=latency_ms, limiter_wait_ms=waited_ms, error=error,
            http="" if http == "" else http, retry=attempt - 1)


class BlankOnEmpty:
    """An empty model reply becomes a blank response, so the pipeline retry can parse-fail it. It is not cached."""

    def __init__(self, inner: MuseClient) -> None:
        self._inner = inner

    def complete(self, request: LLMRequest) -> LLMResponse:
        try:
            return self._inner.complete(request)
        except MuseEmpty:
            return LLMResponse(text="", model=MUSE_MODEL, raw={"error": "empty"})


def _slot(seed: str) -> str:
    _scripts_on_path()
    from call_marks import slot_from_seed
    return slot_from_seed(seed)


def _reasoning_tokens(data: dict):
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    details = usage.get("completion_tokens_details")
    for value in (
        details.get("reasoning_tokens") if isinstance(details, dict) else None,
        usage.get("reasoning_tokens"),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        return int(value)
    return None


def _scripts_on_path() -> None:
    scripts = str(Path(__file__).resolve().parent)
    if scripts not in sys.path:
        sys.path.insert(0, scripts)


def _marks_from_env():
    path = os.environ.get("SDG_CALL_MARKS", "").strip()
    if not path:
        return None
    _scripts_on_path()
    from call_marks import CallMarkWriter
    return CallMarkWriter(Path(path))


def build(config: LoadedConfig) -> Providers:
    """The factory the single-model runner calls: one writer model (OpenRouter, AICredits or a local vLLM server through ``SDG_LLM_BASE_URL``)
    and a stand-in embedder. Speech is not made here; see ``scripts/single_model/tts_batch.py`` (Gemini batch) and ``scripts/tts_openrouter.py``."""

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    base, key = read_gateway()
    limiter = RateLimiter(CALLS_PER_MINUTE)
    marks = _marks_from_env()
    client = MuseClient(key, limiter=limiter, base=base, marks=marks)
    return Providers(
        llm=BlankOnEmpty(client), embedder=HashEmbedder(),
        summary=lambda: f"{client.calls} provider calls, {client.retries} retries, spent {client.spent:.4f}")
