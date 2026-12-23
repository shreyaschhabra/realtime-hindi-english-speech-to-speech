"""Append-only marks for one provider attempt. No prompt, no audio, no key, no response body."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

_KEY = re.compile(r"sk-or-v1-[A-Za-z0-9_-]+")
ROLES = ("brief", "judge", "writer", "tts")


def redact(text: str) -> str:
    return _KEY.sub("[redacted]", text)


def slot_from_seed(seed: str) -> str:
    """Slot id carried in a request seed. Empty when the seed has no slot.

    Brief seeds are ``scenario:planner-v1:slot`` joined by commas. Judge seeds end in ``:judge``.
    Writer seeds end in ``:attempt-N``. The HTTP attempt is not this number.
    """
    text = seed
    if text.endswith(":judge"):
        text = text[: -len(":judge")]
    marker = ":attempt-"
    at = text.rfind(marker)
    if at != -1 and text[at + len(marker):].isdigit():
        text = text[:at]
    slots: list[str] = []
    for part in text.split(","):
        if ":" not in part:
            continue
        slot = part.rsplit(":", 1)[-1]
        if slot:
            slots.append(slot)
    return ",".join(slots)


def _percentile(values: list[float], percent: float) -> float:
    """Linear percentile. Index is ``(n - 1) * p / 100``."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * percent / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


class CallMarkWriter:
    """One row in ``call_marks.jsonl`` and one stdout line, written when the attempt finishes."""

    def __init__(self, path: Path, *, echo=print) -> None:
        self.path = path
        self._echo = echo
        self._lock = threading.Lock()

    def ok(
        self,
        *,
        role: str,
        slot: str,
        attempt: int,
        latency_ms: float,
        limiter_wait_ms: float,
        reasoning_tokens: int | None = None,
    ) -> None:
        row = {
            "role": role,
            "slot": redact(slot),
            "attempt": attempt,
            "latency_ms": int(round(latency_ms)),
            "limiter_wait_ms": int(round(limiter_wait_ms)),
            "status": "ok",
        }
        if reasoning_tokens is not None:
            row["reasoning_tokens"] = int(reasoning_tokens)
        self._write(row)

    def error(
        self,
        *,
        role: str,
        slot: str,
        attempt: int,
        latency_ms: float,
        limiter_wait_ms: float,
        error: str,
        http: str | int = "",
        retry: int,
    ) -> None:
        self._write({
            "role": role,
            "slot": redact(slot),
            "attempt": attempt,
            "latency_ms": int(round(latency_ms)),
            "limiter_wait_ms": int(round(limiter_wait_ms)),
            "status": "error",
            "error": redact(error),
            "http": "" if http == "" else str(http),
            "retry": retry,
        })

    def _write(self, row: dict) -> None:
        line = _stdout(row)
        payload = json.dumps(row, ensure_ascii=False, sort_keys=True)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(payload + "\n")
            self._echo(line, flush=True)


def _stdout(row: dict) -> str:
    base = (
        f"role={row['role']} slot={row['slot']} attempt={row['attempt']} "
        f"latency_ms={row['latency_ms']} limiter_wait_ms={row['limiter_wait_ms']} status={row['status']}"
    )
    if row["status"] == "ok":
        line = f"MARK delay {base}"
        if "reasoning_tokens" in row:
            line += f" reasoning_tokens={row['reasoning_tokens']}"
        return line
    return (
        f"MARK error {base} error={row['error']} http={row['http']} retry={row['retry']}"
    )


def load_marks(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def summary_lines(path: Path) -> list[str]:
    """Per-role n, errors, retries, median latency, p90 latency, median limiter wait."""
    grouped: dict[str, list[dict]] = {role: [] for role in ROLES}
    for row in load_marks(path):
        role = str(row.get("role") or "")
        if role in grouped:
            grouped[role].append(row)
    lines = []
    for role in ROLES:
        rows = grouped[role]
        errors = sum(1 for row in rows if row.get("status") == "error")
        retries = sum(1 for row in rows if int(row.get("attempt") or 1) > 1)
        if not rows:
            lines.append(
                f"MARK summary role={role} n=0 errors=0 retries=0 "
                "median_latency_ms= p90_latency_ms= median_limiter_wait_ms="
            )
            continue
        latency = [float(row["latency_ms"]) for row in rows]
        waits = [float(row["limiter_wait_ms"]) for row in rows]
        lines.append(
            f"MARK summary role={role} n={len(rows)} errors={errors} retries={retries} "
            f"median_latency_ms={_fmt(_percentile(latency, 50))} "
            f"p90_latency_ms={_fmt(_percentile(latency, 90))} "
            f"median_limiter_wait_ms={_fmt(_percentile(waits, 50))}"
        )
    return lines


def _fmt(value: float) -> str:
    rounded = round(value, 1)
    if rounded == int(rounded):
        return str(int(rounded))
    return f"{rounded:.1f}"
