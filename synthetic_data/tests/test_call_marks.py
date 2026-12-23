"""Call marks: one row and one stdout line per attempt. No live call."""

import importlib.util
import json
from pathlib import Path

from sdg.models import LLMRequest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_slot_from_seed_and_summary_percentiles():
    marks = _load("call_marks")
    assert marks.slot_from_seed("planner-v1:telecom-001-01:attempt-2") == "telecom-001-01"
    assert marks.slot_from_seed("planner-v1:telecom-001-01:judge") == "telecom-001-01"
    assert marks.slot_from_seed(
        "telecom-001:planner-v1:telecom-001-01,planner-v1:telecom-001-02"
    ) == "telecom-001-01,telecom-001-02"
    assert marks.slot_from_seed("slot-1") == ""
    assert marks._percentile([10, 20, 30, 40], 50) == 25
    assert marks._percentile([10, 20, 30, 40], 90) == 37


def test_mark_writer_appends_a_row_and_a_line_without_the_prompt(tmp_path, capsys):
    marks = _load("call_marks")
    path = tmp_path / "call_marks.jsonl"
    writer = marks.CallMarkWriter(path)
    writer.ok(role="writer", slot="telecom-001-01", attempt=1, latency_ms=12.4, limiter_wait_ms=1500,
              reasoning_tokens=5936)
    writer.error(role="judge", slot="", attempt=2, latency_ms=4, limiter_wait_ms=0,
                 error="URLError", http="", retry=1)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    ok = json.loads(lines[0])
    assert ok["status"] == "ok" and ok["reasoning_tokens"] == 5936
    assert "prompt" not in ok and "sk-or" not in lines[0]
    err = json.loads(lines[1])
    assert err["status"] == "error" and err["http"] == "" and err["retry"] == 1 and err["slot"] == ""
    out = capsys.readouterr().out
    assert "MARK delay role=writer slot=telecom-001-01 attempt=1 latency_ms=12 limiter_wait_ms=1500 status=ok reasoning_tokens=5936" in out
    assert "MARK error role=judge slot= attempt=2 latency_ms=4 limiter_wait_ms=0 status=error error=URLError http= retry=1" in out
    summary = marks.summary_lines(path)
    assert any(line.startswith("MARK summary role=writer n=1 errors=0 retries=0") for line in summary)
    assert any("role=judge n=1 errors=1 retries=1" in line for line in summary)
    assert any("role=tts n=0 " in line for line in summary)


def _load_named(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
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


def test_text_call_marks_provider_latency_apart_from_the_limiter(tmp_path, monkeypatch, capsys):
    module = _load_named("llm_provider_mark_live", SCRIPTS / "llm_provider.py")
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)
    marks = _load("call_marks")
    path = tmp_path / "call_marks.jsonl"
    writer = marks.CallMarkWriter(path)

    class _Limiter:
        def wait(self):
            return 1500

        def back_off(self, _seconds):
            return None

    def urlopen(_request, timeout=0):
        return _Response(json.dumps({
            "model": module.MUSE_MODEL,
            "choices": [{"message": {"content": "{}"}}],
            "usage": {"cost": 0, "completion_tokens_details": {"reasoning_tokens": 4121}},
        }).encode("utf-8"))

    monkeypatch.setattr(module.urllib.request, "urlopen", urlopen)
    client = module.MuseClient(
        "sk-test-mark", limiter=_Limiter(), base="https://openrouter.ai/api/v1", marks=writer)
    client.complete(LLMRequest(
        role="brief", prompt="do not store this prompt", temperature=0.0, max_output_tokens=16,
        seed="telecom-001:planner-v1:telecom-001-01"))
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["role"] == "brief" and row["slot"] == "telecom-001-01"
    assert row["limiter_wait_ms"] == 1500 and row["latency_ms"] < 500
    assert row["reasoning_tokens"] == 4121 and row["status"] == "ok"
    text = path.read_text(encoding="utf-8")
    assert "do not store this prompt" not in text and "sk-test-mark" not in text
    assert "reasoning_tokens=4121" in capsys.readouterr().out


def test_mark_file_redacts_a_key_shaped_slot(tmp_path, capsys):
    marks = _load("call_marks")
    path = tmp_path / "call_marks.jsonl"
    writer = marks.CallMarkWriter(path, echo=lambda *_args, **_kwargs: None)
    writer.ok(role="tts", slot="sk-or-v1-abcdefghijklmnopqrstuvwxyz", attempt=1, latency_ms=1, limiter_wait_ms=0)
    assert "sk-or-v1-" not in path.read_text(encoding="utf-8")
    capsys.readouterr()
