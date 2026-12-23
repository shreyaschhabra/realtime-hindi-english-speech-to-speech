"""A cut-off response body is retried. A 402 still fails immediately."""

import http.client
import importlib.util
import io
import json
import urllib.error
from pathlib import Path

import pytest

from sdg.models import LLMRequest

SECOND = "SECOND_BODY_OK"


def _providers():
    spec = importlib.util.spec_from_file_location(
        "llm_provider_incomplete",
        Path(__file__).resolve().parents[1] / "scripts" / "llm_provider.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Response:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._payload


def _body(text: str) -> bytes:
    return json.dumps({
        "model": "meta/muse-spark-1.3-contributor",
        "choices": [{"message": {"content": text}}],
        "usage": {"cost": 0},
    }).encode("utf-8")


def _client(module):
    return module.MuseClient(
        "sk-test-incomplete", limiter=module.RateLimiter(0), base="https://openrouter.ai/api/v1")


def _ask(client):
    return client.complete(LLMRequest(
        role="brief", prompt="hello", temperature=0.0, max_output_tokens=8, seed="slot-1"))


def test_incomplete_read_is_retried_and_still_raises_after_max_tries(monkeypatch):
    module = _providers()
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)
    assert issubclass(http.client.IncompleteRead, http.client.HTTPException)
    assert not issubclass(urllib.error.HTTPError, http.client.HTTPException)
    state = {"n": 0}

    def urlopen_once(_request, timeout=0):
        state["n"] += 1
        if state["n"] == 1:
            raise http.client.IncompleteRead(b"cut")
        return _Response(_body(SECOND))

    monkeypatch.setattr(module.urllib.request, "urlopen", urlopen_once)
    client = _client(module)
    got = _ask(client)
    assert got.text == SECOND
    assert state["n"] == 2
    assert client.retries == 1
    assert client.calls == 1

    def urlopen_always(_request, timeout=0):
        state["n"] += 1
        raise http.client.IncompleteRead(b"cut")

    state["n"] = 0
    monkeypatch.setattr(module.urllib.request, "urlopen", urlopen_always)
    exhausted = _client(module)
    with pytest.raises(http.client.IncompleteRead):
        _ask(exhausted)
    assert state["n"] == module.MAX_TRIES
    assert exhausted.retries == module.MAX_TRIES - 1
    assert exhausted.calls == 0

    def urlopen_402(request, timeout=0):
        state["n"] += 1
        raise urllib.error.HTTPError(
            request.full_url, 402, "Payment Required", hdrs=None, fp=io.BytesIO(b"balance"))

    state["n"] = 0
    monkeypatch.setattr(module.urllib.request, "urlopen", urlopen_402)
    denied = _client(module)
    with pytest.raises(module.LLMCallError, match=r"HTTP 402"):
        _ask(denied)
    assert state["n"] == 1
    assert denied.retries == 0
    assert denied.calls == 0
