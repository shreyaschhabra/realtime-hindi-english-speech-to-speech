"""OpenRouter speech for accepted transcripts.

The model id is the speech-models entry ``google/gemini-3.8-flash-lite-tts``
(OpenRouter ``/api/v1/models?output_modalities=speech``). Gemini TTS on that
endpoint returns raw PCM and rejects a non-pcm ``response_format`` with HTTP 400.
PCM is wrapped as mono 16-bit 24 kHz WAV. Another format is converted when
soundfile can read it; otherwise the provider bytes are kept and the sidecar
records the format. A format mismatch after a successful call does not raise.
"""

from __future__ import annotations

import io
import hashlib
import json
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from http.client import IncompleteRead
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from call_marks import redact  # noqa: E402
from llm_provider import MAX_TRIES, RETRY_CODES, RateLimiter  # noqa: E402
from sdg.tts_queue import TtsJob  # noqa: E402

#: Public models list, output modality speech. Not a guessed slug.
TTS_MODEL = "google/gemini-3.8-flash-lite-tts"
TTS_VOICE = "Kore"
PCM_RATE = 24000
_RATE = re.compile(r"rate=(\d+)", re.IGNORECASE)


class TtsCallError(RuntimeError):
    """A speech call failed in a way that retrying will not fix, or the tries ran out."""


class OpenRouterSpeaker:
    """One shared limiter and mark writer with the text client. Speaks ``accept`` rows only."""

    def __init__(
        self,
        key: str,
        *,
        base: str,
        limiter: RateLimiter,
        marks=None,
        model: str = TTS_MODEL,
        voice: str = TTS_VOICE,
    ) -> None:
        self._key = key
        self._base = base
        self._limiter = limiter
        self._marks = marks
        self.model = model
        self._voice = voice
        self.calls = 0
        self.retries = 0
        self.spent = 0.0
        self.written = 0
        self.failures = 0
        self.format_mismatches = 0
        self.cached = 0
        self.unknown_cost_calls = 0
        self._lock_stats = threading.Lock()

    def speak(self, job: TtsJob, audio_dir: Path) -> None:
        if job.status != "accept":
            return
        text = (job.spoken or job.verbatim or "").strip()
        slot = job.script_id
        voice = job.voice or self._voice
        sidecar = audio_dir / f"{_safe(slot)}.tts.json"
        request_key = hashlib.sha256(json.dumps(
            [self._base, self.model, voice, text, "pcm"] + ([job.style] if job.style else []), ensure_ascii=False,  # no style: same key as before
        ).encode("utf-8")).hexdigest()
        try:
            if not text:
                self._fail(slot, 1, 0.0, 0.0, "EmptyText", "")
                raise TtsCallError("empty verbatim")
            if self._cached(sidecar, request_key):
                with self._lock_stats:
                    self.cached += 1
                return
            raw, content_type, cost = self._synthesize(text, slot, voice, job.style)
            with self._lock_stats:
                if isinstance(cost, (int, float)):
                    self.spent += float(cost)
                else:
                    self.unknown_cost_calls += 1
            note = store_audio(raw, content_type, audio_dir / _safe(slot))
            audio_path = audio_dir / note["path"]
            note.update(request_key=request_key, audio_sha256=hashlib.sha256(audio_path.read_bytes()).hexdigest(),
                        model=self.model, voice=voice, style=job.style, cost=cost)
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            temporary = sidecar.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(note, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
            temporary.replace(sidecar)
        except Exception:
            with self._lock_stats:
                self.failures += 1
            raise
        with self._lock_stats:
            self.written += 1
            if note.get("status") == "format_mismatch":
                self.format_mismatches += 1

    @staticmethod
    def _cached(sidecar: Path, request_key: str) -> bool:
        try:
            note = json.loads(sidecar.read_text(encoding="utf-8"))
            if not isinstance(note, dict):
                return False
            name = note["path"]
            if not isinstance(name, str) or Path(name).name != name:
                return False
            return (note.get("request_key") == request_key and note.get("status") == "ok"
                    and hashlib.sha256((sidecar.parent / name).read_bytes()).hexdigest() == note.get("audio_sha256"))
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def _synthesize(self, text: str, slot: str, voice: str | None = None, style: str = "") -> tuple[bytes, str, float | None]:
        payload = {
            "model": self.model,
            "input": text,
            "voice": voice or self._voice,
            "response_format": "pcm",
        }
        if style:
            payload["speech_metadata"] = {"style": style}  # Gemini 3.8 TTS style field; whether OpenRouter passes it on is checked by a probe
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        for attempt in range(1, MAX_TRIES + 1):
            waited = self._limiter.wait()
            started = time.perf_counter()
            request = urllib.request.Request(
                f"{self._base}/audio/speech", data=body, method="POST",
                headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    raw = response.read()
                    content_type = response.headers.get("Content-Type", "")
                    cost = _header_cost(response.headers)
                latency = (time.perf_counter() - started) * 1000.0
            except urllib.error.HTTPError as error:
                latency = (time.perf_counter() - started) * 1000.0
                self._fail(slot, attempt, latency, waited, type(error).__name__, error.code)
                if error.code not in RETRY_CODES or attempt == MAX_TRIES:
                    raise TtsCallError(f"HTTP {error.code}") from None
                if error.code == 429:
                    self._limiter.back_off(min(60.0, 2.0 ** attempt))
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, IncompleteRead) as exc:
                latency = (time.perf_counter() - started) * 1000.0
                self._fail(slot, attempt, latency, waited, type(exc).__name__, "")
                if attempt == MAX_TRIES:
                    raise TtsCallError(type(exc).__name__) from None
            else:
                if not raw or _looks_like_error_json(raw, content_type):
                    self._fail(slot, attempt, latency, waited, "EmptyAudio" if not raw else "TtsBadResponse", "")
                    raise TtsCallError("empty or non-audio body")
                self._ok(slot, attempt, latency, waited)
                with self._lock_stats:
                    self.calls += 1
                return raw, content_type, cost
            with self._lock_stats:
                self.retries += 1
            time.sleep(min(60.0, 2.0 ** attempt) * (0.5 + random.random()))
        raise TtsCallError("speech tries exhausted")

    def _ok(self, slot: str, attempt: int, latency: float, waited: float) -> None:
        if self._marks is not None:
            self._marks.ok(
                role="tts", slot=slot, attempt=attempt, latency_ms=latency, limiter_wait_ms=waited)

    def _fail(self, slot: str, attempt: int, latency: float, waited: float, error: str, http) -> None:
        if self._marks is not None:
            self._marks.error(
                role="tts", slot=slot, attempt=attempt, latency_ms=latency, limiter_wait_ms=waited,
                error=error, http="" if http == "" else http, retry=attempt - 1)


def store_audio(raw: bytes, content_type: str, stem: Path) -> dict:
    """Write mono 16-bit 24 kHz WAV, or keep the provider bytes when conversion cannot run."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    kind = _kind(raw, content_type)
    if kind == "unknown":
        raise TtsCallError("unrecognized audio format; refusing to interpret the body as PCM")
    if kind == "pcm":
        if not raw or len(raw) % 2:
            raise TtsCallError("empty or incomplete 16-bit PCM audio")
        rate = _pcm_rate(content_type)
        assumed = rate is None
        if rate is None:
            rate = PCM_RATE
        wav = _pcm_wav(raw, rate)
        dest = stem.with_suffix(".wav")
        dest.write_bytes(wav)
        return {
            "status": "ok", "format": "wav", "source_format": "pcm", "path": dest.name,
            "sample_rate": rate, "channels": 1, "sample_width": 2, "pcm_rate_assumed": assumed,
            "bytes": len(wav), "converted": True,
            "duration_s": len(raw) / (2 * rate),
        }
    converted = _convert_encoded(raw, stem.with_suffix(".wav"))
    if converted is not None:
        return converted
    ext = ".mp3" if kind == "mp3" else ".bin"
    dest = stem.with_suffix(ext)
    dest.write_bytes(raw)
    return {
        "status": "format_mismatch", "format": kind, "source_format": kind, "path": dest.name,
        "bytes": len(raw), "converted": False, "content_type": content_type.split(";")[0].strip(),
    }


def _kind(raw: bytes, content_type: str) -> str:
    ctype = content_type.split(";")[0].strip().lower()
    if raw.startswith(b"RIFF"):
        return "wav"
    if ctype in {"audio/mpeg", "audio/mp3"} or raw.startswith(b"ID3") or raw[:2] == b"\xff\xfb":
        return "mp3"
    if ctype in {"audio/wav", "audio/x-wav", "audio/wave"}:
        return "wav"
    if ctype in {"audio/pcm", "audio/x-pcm"}:
        return "pcm"
    return "unknown"


def _pcm_rate(content_type: str) -> int | None:
    match = _RATE.search(content_type)
    if match is None:
        return None
    rate = int(match.group(1))
    return rate if rate > 0 else None


def _pcm_wav(pcm: bytes, rate: int) -> bytes:
    if len(pcm) % 2:
        pcm = pcm[:-1]
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm)
    return buffer.getvalue()


def _convert_encoded(raw: bytes, dest: Path) -> dict | None:
    try:
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample
    except ImportError:
        return None
    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception:
        return None
    mono = data.mean(axis=1)
    if sr != PCM_RATE and len(mono):
        count = max(1, int(round(len(mono) * PCM_RATE / sr)))
        mono = np.asarray(resample(mono, count), dtype="float32")
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), mono, PCM_RATE, subtype="PCM_16")
    return {
        "status": "ok", "format": "wav", "source_format": "encoded", "path": dest.name,
        "sample_rate": PCM_RATE, "channels": 1, "sample_width": 2, "bytes": dest.stat().st_size,
        "converted": True, "pcm_rate_assumed": False,
        "duration_s": len(mono) / PCM_RATE,
    }


def _looks_like_error_json(raw: bytes, content_type: str) -> bool:
    ctype = content_type.split(";")[0].strip().lower()
    if ctype.startswith("audio/"):
        return False
    if ctype not in {"application/json", "text/json", ""}:
        return False
    if not raw.lstrip().startswith(b"{"):
        return False
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(parsed, dict) and ("error" in parsed or "message" in parsed)


def _header_cost(headers) -> float | None:
    for name in ("x-openrouter-cost", "x-generation-cost"):
        raw = headers.get(name)
        if raw is None:
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return None


def _safe(script_id: str) -> str:
    return redact(script_id).replace("\\", "_").replace("/", "_").replace(":", "_")
