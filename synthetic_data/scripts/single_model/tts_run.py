"""Speak a finished run through the interactive path (OpenRouter), one voice per clip.

    python tts_run.py --run-dir RUN --out-dir OUT [--workers 4] [--limit N] [--model google/gemini-3.8-flash-lite-tts] [--voice auto|NAME] [--dry-run]

Reads RUN/handoff.jsonl (the accepted clips). For each clip the voice comes from the speaker's gender and age band
(data/resources/voice_map.json, src/sdg/voices.py; ``--voice NAME`` forces one voice, a row with no profile gets Kore), and the speech input is
``views.tts_spoken`` (the line with the delivery tags). Audio goes to OUT/audio/<script_id>.wav (mono 16-bit 24 kHz) with a <script_id>.tts.json
sidecar that records the voice, model, checksum and cost. A clip already spoken with the same text and voice is skipped, so a stopped run can be
started again. The jobs go through the repo's own speech stage: TtsQueue, TtsPool and deliver(), then OpenRouterSpeaker.
``--dry-run`` writes OUT/voices.json and prints the voice counts without calling anything. Needs OPENROUTER_API_KEY (environment or .env).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import threading
import time
import wave
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parent), str(_HERE.parents[1] / "src")]

from llm_provider import RateLimiter  # noqa: E402
from sdg.tts_queue import RecordingRenderer, TtsJob, TtsPool, TtsQueue, deliver  # noqa: E402
from sdg.voices import style_for_row, voice_for_row  # noqa: E402
from tts_openrouter import TTS_MODEL, OpenRouterSpeaker  # noqa: E402

BASE = "https://openrouter.ai/api/v1"


def read_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    env = Path(".env")
    if not key and env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("set OPENROUTER_API_KEY in the environment or in .env")
    return key


def load_rows(run_dir: Path, limit: int = 0) -> list[dict]:
    rows = [json.loads(line) for line in (run_dir / "handoff.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def job_for(row: dict, voice: str, style: str = "") -> TtsJob:
    views = row["views"]
    text = (views.get("tts_spoken") or views["verbatim_l1"]).strip()
    return TtsJob(
        script_id=row["script_id"], domain=row.get("domain", ""), status=row.get("status", "accept"), verbatim=views["verbatim_l1"],
        chunks=((text, 0),), expected_words=len(views["verbatim_l1"].split()), expected_s_range=(0.0, 0.0), spoken=text, voice=voice, style=style)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="speak only the first N clips (smoke test)")
    ap.add_argument("--model", default=TTS_MODEL)
    ap.add_argument("--voice", default="auto", help="auto = per clip from the speaker profile; or one voice name for every clip")
    ap.add_argument("--style", choices=("off", "auto"), default="off", help="auto = send a style phrase (mode + register) in the speech style field; off until the endpoint is checked")
    ap.add_argument("--calls-per-minute", type=int, default=0, help="0 = no limit")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(Path(a.run_dir), a.limit)
    voices = {r["script_id"]: (voice_for_row(r) if a.voice == "auto" else a.voice) for r in rows}
    (out / "voices.json").write_text(json.dumps(voices, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(rows)} clips; voices: {dict(collections.Counter(voices.values()).most_common())}", flush=True)
    if a.dry_run:
        print("dry run: nothing was called", flush=True)
        return 0

    speaker = OpenRouterSpeaker(read_key(), base=BASE, limiter=RateLimiter(a.calls_per_minute), model=a.model)
    renderer = RecordingRenderer(out / "jobs_recorded.jsonl")
    audio_dir = out / "audio"
    jobs = TtsQueue()
    pool = TtsPool(jobs, lambda job: deliver(job, renderer.render, lambda j: speaker.speak(j, audio_dir)), max(1, a.workers))
    started = time.time()
    pool.start()
    for r in rows:
        jobs.put(job_for(r, voices[r["script_id"]], style_for_row(r) if a.style == "auto" else ""))
    pool.finish()

    seconds = 0.0
    spoken = 0
    for r in rows:
        wav = audio_dir / f"{r['script_id']}.wav"
        if wav.exists():
            with wave.open(str(wav)) as w:
                seconds += w.getnframes() / w.getframerate()
            spoken += 1
    print(f"{spoken}/{len(rows)} clips have audio ({seconds / 60:.1f} min) in {time.time() - started:.0f}s; "
          f"calls {speaker.calls}, cached {speaker.cached}, retries {speaker.retries}, failures {speaker.failures}", flush=True)
    for e in pool.errors[:10]:
        print("error:", e, flush=True)
    return 0 if spoken == len(rows) and not pool.errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
