"""A text-model client for any OpenAI-compatible chat endpoint (OpenRouter, a vLLM server, and so on).

Nothing is decided here: the endpoint, model and the name of the environment variable that holds the key all come from the caller. The key is read
from the environment at call time, never stored, printed or written to an archive.
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request

from recpipe.callcache import LLMRequest, LLMResponse


class ProviderError(RuntimeError):
    pass


class OpenAICompatible:
    def __init__(self, base_url: str, key_env: str | None, *, timeout_s: float = 180.0, retries: int = 8) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key_env = key_env
        self.timeout_s = timeout_s
        self.retries = retries

    def complete(self, request: LLMRequest) -> LLMResponse:
        key = os.environ.get(self.key_env) if self.key_env else None
        if self.key_env and not key:
            raise ProviderError(f"environment variable {self.key_env} is not set")
        body = json.dumps({"model": request.model, "messages": list(request.messages), **request.params}).encode("utf-8")
        last = ""
        for attempt in range(self.retries):
            req = urllib.request.Request(self.url, body, {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 (the URL is given by the operator)
                    data = json.load(resp)
                return LLMResponse(text=data["choices"][0]["message"]["content"] or "", meta={"usage": data.get("usage")})
            except urllib.error.HTTPError as exc:
                last = f"HTTP {exc.code}"
                if exc.code not in (429, 500, 502, 503, 504):
                    raise ProviderError(last) from exc
            except (OSError, http.client.HTTPException, KeyError, json.JSONDecodeError) as exc:  # connection reset, dropped or cut-off bodies, timeouts, bad JSON
                last = type(exc).__name__
            time.sleep(min(60, 2 ** (attempt + 1)))  # 2, 4, 8 ... up to 60 s: a network blip of a few minutes is waited out
        raise ProviderError(f"gave up after {self.retries} attempts ({last})")
