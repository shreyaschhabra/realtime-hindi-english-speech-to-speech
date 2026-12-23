"""Finished transcripts wait here for speech.

Writing a transcript is one model call. Speaking it is slower, so accepted scripts are put on a queue and a pool
of workers takes them off. When a speaker is passed, accepted scripts are spoken with
``scripts/tts_openrouter.py`` (``google/gemini-3.8-flash-lite-tts``, mono 16-bit 24 kHz WAV).
``RecordingRenderer`` still writes every job and is the stand-in when no speaker is passed.
``review`` rows are recorded and left unspoken.
"""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TtsJob:
    """One transcript ready to be spoken."""

    script_id: str
    domain: str
    status: str
    verbatim: str
    chunks: tuple[tuple[str, int], ...]  # spoken text, then the pause after it in milliseconds
    expected_words: int
    expected_s_range: tuple[float, float]
    spoken: str = ""  # speech-model input: verbatim plus delivery tags and pause tags
    voice: str = ""  # speech voice for this clip (see sdg.voices); empty means the speaker's own default voice
    style: str = ""  # whole-turn delivery phrase for the speech model's style field (see sdg.voices.style_for_row); empty = not sent


class TtsQueue:
    """Thread-safe queue of :class:`TtsJob`. ``None`` is the stop mark, one per worker."""

    def __init__(self) -> None:
        self._queue: queue.Queue[TtsJob | None] = queue.Queue()
        self._lock = threading.Lock()
        self.submitted = 0

    def put(self, job: TtsJob) -> None:
        with self._lock:
            self.submitted += 1
        self._queue.put(job)

    def get(self) -> TtsJob | None:
        return self._queue.get()

    def task_done(self) -> None:
        self._queue.task_done()

    def close(self, workers: int) -> None:
        for _ in range(max(0, workers)):
            self._queue.put(None)


class RecordingRenderer:
    """Writes each job as one JSON line. This is the stand-in when no speaker is passed."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self.rendered = 0

    def render(self, job: TtsJob) -> None:
        line = json.dumps(
            {
                "script_id": job.script_id,
                "domain": job.domain,
                "status": job.status,
                "verbatim": job.verbatim,
                "spoken": job.spoken,
                "chunks": [{"text": text, "pause_after_ms": pause} for text, pause in job.chunks],
                "expected_words": job.expected_words,
                "expected_s_range": list(job.expected_s_range),
            },
            ensure_ascii=False,
        )
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
            self.rendered += 1


def deliver(job: TtsJob, record: Callable[[TtsJob], None], speak: Callable[[TtsJob], None] | None) -> None:
    """Record every queued transcript. Speak only an accepted one."""
    record(job)
    if speak is not None and job.status == "accept":
        speak(job)


class TtsPool:
    """``workers`` threads pulling jobs until each has seen the stop mark."""

    def __init__(self, jobs: TtsQueue, render: Callable[[TtsJob], None], workers: int) -> None:
        if workers < 1:
            raise ValueError("tts workers must be at least 1")
        self._jobs = jobs
        self._render = render
        self._workers = workers
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self.errors: list[str] = []

    def start(self) -> None:
        for index in range(self._workers):
            thread = threading.Thread(target=self._run, name=f"tts-{index}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            try:
                if job is None:
                    return
                self._render(job)
            except Exception as exc:  # noqa: BLE001 - one bad job must not stop the other workers
                with self._lock:
                    self.errors.append(f"{getattr(job, 'script_id', '?')}: {type(exc).__name__}: {exc}")
            finally:
                self._jobs.task_done()

    def finish(self) -> None:
        """Stop the workers and wait until every job already queued has been rendered."""
        self._jobs.close(len(self._threads))
        for thread in self._threads:
            thread.join()
