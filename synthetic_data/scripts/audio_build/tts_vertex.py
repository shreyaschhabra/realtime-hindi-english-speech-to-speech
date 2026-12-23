#!/usr/bin/env python3
"""Generate Hindi speech with Gemini 3.8 Flash-Lite TTS on Google Vertex AI.

Usage:
  python3 tts_vertex.py INPUT OUTDIR [--voice Puck|rotate] [--workers 8] [--model M] [--location global]

INPUT is a .txt (one script per line) or a .jsonl with {"id": ..., "text": ..., "voice": ...(optional)}.
Output: OUTDIR/<id>_<voice>.wav (clean 24 kHz mono WAV) and OUTDIR/manifest.csv.
Re-running skips clips that already exist (resume) and retries 429/5xx with backoff.
Setup: see README.md. Uses your Google login (ADC); no API key is stored anywhere.
"""
import argparse, csv, json, os, sys, time, wave
from concurrent.futures import ThreadPoolExecutor
from google import genai
from google.genai import types

PROJECT = os.environ.get("GCP_PROJECT", "gen-lang-client-0452561608")
VOICES = ["Kore", "Puck", "Leda", "Fenrir", "Aoede", "Achird", "Sulafat", "Rasalgethi", "Zephyr", "Gacrux"]

def load(path):
    rows = []
    for i, line in enumerate(open(path, encoding="utf-8"), 1):
        line = line.strip()
        if not line:
            continue
        if path.endswith(".jsonl"):
            d = json.loads(line); rows.append((str(d.get("id", i)), d["text"], d.get("voice")))
        else:
            rows.append((f"{len(rows)+1:04d}", line, None))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("outdir")
    ap.add_argument("--voice", default="Kore", help="a voice name, or 'rotate' through 10 voices")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="gemini-3.8-flash-lite-tts")
    ap.add_argument("--location", default="global")  # us-central1 returns 404 for this model
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    client = genai.Client(vertexai=True, project=PROJECT, location=a.location, http_options=types.HttpOptions(timeout=120_000))  # ms; a hung call now fails and retries
    rows = load(a.input)

    def one(idx_row):
        idx, (cid, text, v) = idx_row
        voice = v or (VOICES[idx % len(VOICES)] if a.voice == "rotate" else a.voice)
        out = os.path.join(a.outdir, f"{cid}_{voice}.wav")
        if os.path.exists(out) and os.path.getsize(out) > 1000:
            return (cid, voice, "skipped", "", "", "")
        for attempt in range(6):
            try:
                r = client.models.generate_content(model=a.model, contents=text, config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)))))
                d = r.candidates[0].content.parts[0].inline_data.data
                if d[:4] != b"RIFF":  # raw PCM -> wrap
                    with wave.open(out, "wb") as w:
                        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(d)
                else:
                    open(out, "wb").write(d)
                w = wave.open(out); sec = w.getnframes() / w.getframerate()
                u = r.usage_metadata
                return (cid, voice, "ok", round(sec, 2), u.prompt_token_count, u.candidates_token_count)
            except Exception as e:
                m = str(e)
                if attempt < 5 and (any(c in m[:12] for c in ("429", "500", "503", "504")) or any(k in m.lower() for k in ("timed out", "timeout", "connection", "disconnected", "temporarily", "deadline"))):
                    time.sleep(2 ** attempt * 2); continue
                return (cid, voice, "error", "", "", m[:200].replace("\n", " "))

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, enumerate(rows)))
    mf = os.path.join(a.outdir, "manifest.csv")
    new = not os.path.exists(mf)
    with open(mf, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new: w.writerow(["id", "voice", "status", "seconds", "tok_in", "tok_out_or_error"])
        w.writerows(res)
    ok = sum(r[2] == "ok" for r in res); err = [r for r in res if r[2] == "error"]
    print(f"done: {ok} ok, {sum(r[2]=='skipped' for r in res)} skipped, {len(err)} errors -> {a.outdir}")
    for r in err[:5]: print("  ", r)

if __name__ == "__main__":
    main()
