"""Speak a single-model run with the Gemini API BATCH tier (half the interactive price).

    python tts_batch.py submit --run-dir RUN --out-dir OUT [--model gemini-3.8-flash-lite-tts] [--voice auto|NAME] [--chunk 400] [--dry-run]
    python tts_batch.py collect --out-dir OUT          # poll the submitted batches, write OUT/audio/<script_id>.wav (mono 16-bit 24 kHz)

Input is RUN/handoff.jsonl: each row's ``views.tts_input[0].text`` (the tagged line, angle-bracket tags kept). Needs GEMINI_API_KEY (env or .env).
Voice: ``--voice auto`` (the default) gives each clip the voice for its speaker's gender and age band from data/resources/voice_map.json
(src/sdg/voices.py); a row with no profile gets Kore. ``--voice NAME`` forces one voice for every clip. The voice per clip is written to OUT/voices.json.
Requests go inline in chunks (the API limit is 20 MB per batch); a chunk is one batch job and its name is saved in OUT/batches.json, so ``collect`` can
run later (the target turnaround is 24 h). ``--dry-run`` writes the request bodies to OUT/dry_run_*.json and sends nothing.

Not verified live: the model id above and that the batch tier serves the speech model. The request shape follows
https://ai.google.dev/gemini-api/docs/batch-api (inline ``metadata.key``, state ``JOB_STATE_*``); the speech config follows the interactive TTS API.
Interactive path (OpenRouter, full price): scripts/tts_openrouter.py.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from sdg.voices import voice_for_row  # noqa: E402

API = "https://generativelanguage.googleapis.com/v1beta"
DONE = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED",
        "BATCH_STATE_SUCCEEDED", "BATCH_STATE_FAILED", "BATCH_STATE_CANCELLED", "BATCH_STATE_EXPIRED"}


def read_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    env = Path(".env")
    if not key and env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("set GEMINI_API_KEY in the environment or in .env")
    return key


def call(method: str, url: str, key: str, body: dict | None = None, raw: bool = False):
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode("utf-8"),
                                 headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}") from None
    return data if raw else json.loads(data)


def request_for(text: str, voice: str) -> dict:
    return {"contents": [{"parts": [{"text": text}]}],
            "generationConfig": {"responseModalities": ["AUDIO"],
                                 "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}}}


def rows(run_dir: Path, voice: str = "auto") -> list[tuple[str, str, str]]:
    """(script_id, tagged text, voice) per accepted clip. ``voice`` is ``auto`` (from the speaker profile) or one fixed voice name."""
    out = []
    for line in (run_dir / "handoff.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out.append((r["script_id"], r["views"]["tts_input"][0]["text"], voice_for_row(r) if voice == "auto" else voice))
    return out


def submit(a) -> None:
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = rows(Path(a.run_dir), a.voice)
    (out / "voices.json").write_text(json.dumps({sid: v for sid, _t, v in items}, ensure_ascii=False, indent=0), encoding="utf-8")
    chunks = [items[i:i + a.chunk] for i in range(0, len(items), a.chunk)]
    key = None if a.dry_run else read_key()
    names = []
    for n, chunk in enumerate(chunks, 1):
        body = {"batch": {"display_name": f"{Path(a.run_dir).name}-{n}", "input_config": {"requests": {"requests": [
            {"request": request_for(text, voice), "metadata": {"key": sid}} for sid, text, voice in chunk]}}}}
        if a.dry_run:
            (out / f"dry_run_{n}.json").write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
            continue
        resp = call("POST", f"{API}/models/{a.model}:batchGenerateContent", key, body)
        names.append(resp.get("name") or resp.get("batch", {}).get("name"))
        print(f"chunk {n}/{len(chunks)}: {len(chunk)} scripts -> {names[-1]}")
    if not a.dry_run:
        (out / "batches.json").write_text(json.dumps({"model": a.model, "voice": a.voice, "batches": names}, indent=1), encoding="utf-8")
    print(f"{len(items)} scripts in {len(chunks)} chunk(s)" + (" (dry run, nothing sent)" if a.dry_run else ""))


def state_of(job: dict) -> str:
    return job.get("state") or job.get("metadata", {}).get("state") or ""


def collect(a) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tts_openrouter import _pcm_wav  # one PCM->WAV writer for both speech paths (needs `sdg` importable)

    out = Path(a.out_dir)
    key = read_key()
    meta = json.loads((out / "batches.json").read_text(encoding="utf-8"))
    audio = out / "audio"
    audio.mkdir(exist_ok=True)
    written = failed = 0
    for name in meta["batches"]:
        while True:
            job = call("GET", f"{API}/{name}", key)
            st = state_of(job)
            if st in DONE or not a.wait:
                break
            print(f"{name}: {st}; checking again in {a.poll_s}s", flush=True)
            time.sleep(a.poll_s)
        if not st.endswith("SUCCEEDED"):
            print(f"{name}: {st or 'unknown'}; not collected")
            continue
        resp = job.get("response") or job.get("dest") or {}
        inlined = (resp.get("inlinedResponses") or {})
        inlined = inlined.get("inlinedResponses", inlined) if isinstance(inlined, dict) else inlined
        for item in inlined:
            sid = (item.get("metadata") or {}).get("key")
            try:
                part = item["response"]["candidates"][0]["content"]["parts"][0]["inlineData"]
                rate = int(part["mimeType"].split("rate=")[1].split(";")[0]) if "rate=" in part.get("mimeType", "") else 24000
                (audio / f"{sid}.wav").write_bytes(_pcm_wav(base64.b64decode(part["data"]), rate))
                written += 1
            except (KeyError, IndexError, ValueError):
                failed += 1
                print(f"{sid}: no audio ({str(item.get('error') or item)[:160]})")
    print(f"wrote {written} wav files to {audio}; {failed} failed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--model", default="gemini-3.8-flash-lite-tts")
    s.add_argument("--voice", default="auto", help="auto = per clip from the speaker profile (voice_map.json); or one voice name for every clip")
    s.add_argument("--chunk", type=int, default=400)
    s.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("collect")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--wait", action="store_true", help="keep polling until each batch finishes")
    c.add_argument("--poll-s", type=int, default=300)
    a = ap.parse_args()
    submit(a) if a.cmd == "submit" else collect(a)


if __name__ == "__main__":
    main()
