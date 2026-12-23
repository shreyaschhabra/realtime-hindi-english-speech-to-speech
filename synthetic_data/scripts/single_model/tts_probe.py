"""Two small probes of the speech model (google/gemini-3.8-flash-lite-tts via OpenRouter), costing a few cents in all.

  tags    does a tag's syntax change the audio?  Same sentence, same voice; plain vs <long pause> vs [long pause] vs <sigh> vs [sigh] ...
          Measured: duration and the longest silent gap (a real pause tag lengthens the longest gap; a spoken word does not).
  voices  which of the 30 prebuilt voices sound male or female?  Same sentence per voice; median pitch (F0) of the voiced frames.
          F0 is a rough proxy (female speech usually 165-255 Hz, male 85-155 Hz), so this is a screen, not a verdict.

Usage:  OPENROUTER_API_KEY=... python tts_probe.py tags|voices OUT_DIR
Writes OUT_DIR/<name>.wav and OUT_DIR/probe_<mode>.json. The key is read from the environment only and never written.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

URL = "https://openrouter.ai/api/v1/audio/speech"
MODEL = "google/gemini-3.8-flash-lite-tts"
RATE = 24000
SENT_A = "जी मैं वही बात कर रही थी।"
SENT_B = "पैसे आज ही भेज दीजिए।"
VOICES = ["Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda", "Orus", "Aoede", "Callirrhoe", "Autonoe", "Enceladus", "Iapetus",
          "Umbriel", "Algieba", "Despina", "Erinome", "Algenib", "Rasalgethi", "Laomedeia", "Achernar", "Alnilam", "Schedar", "Gacrux",
          "Pulcherrima", "Achird", "Zubenelgenubi", "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat"]
# the repo's draft pools (src/sdg/tts.py on branch tts-pilot); Google's page lists no gender
DRAFT = {"female": ["Kore", "Zephyr", "Leda", "Aoede", "Callirrhoe", "Autonoe", "Despina", "Erinome", "Laomedeia", "Achernar", "Gacrux",
                    "Pulcherrima", "Vindemiatrix", "Sulafat"],
         "male": ["Puck", "Charon", "Fenrir", "Orus", "Enceladus", "Iapetus", "Umbriel", "Algieba", "Algenib", "Rasalgethi", "Alnilam",
                  "Schedar", "Achird", "Zubenelgenubi", "Sadachbia", "Sadaltager"]}
TAG_CASES = {
    "plain": f"{SENT_A} {SENT_B}",
    "angle_long_pause": f"{SENT_A} <long pause> {SENT_B}",
    "square_long_pause": f"{SENT_A} [long pause] {SENT_B}",
    "angle_short_pause": f"{SENT_A} <short pause> {SENT_B}",
    "square_medium_pause": f"{SENT_A} [medium pause] {SENT_B}",
    "angle_sigh": f"<sigh> {SENT_A} {SENT_B}",
    "square_sigh": f"[sigh] {SENT_A} {SENT_B}",
    "square_uhm": f"[uhm] {SENT_A} {SENT_B}",
    "angle_laugh": f"{SENT_A} <laugh> {SENT_B}",
    "square_laughing": f"{SENT_A} [laughing] {SENT_B}",
}


def speak(text: str, voice: str, key: str) -> bytes:
    body = json.dumps({"model": MODEL, "input": text, "voice": voice, "response_format": "pcm"}, ensure_ascii=False).encode("utf-8")
    for attempt in range(4):
        req = urllib.request.Request(URL, data=body, method="POST", headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (402, 429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(6 * (attempt + 1))
                continue
            raise
    raise RuntimeError("unreachable")


def save(pcm: bytes, path: Path) -> np.ndarray:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def longest_silence_s(x: np.ndarray) -> float:
    hop = int(RATE * 0.02)
    n = len(x) // hop
    if n == 0:
        return 0.0
    rms = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    quiet = rms < max(0.01, 0.12 * np.percentile(rms, 90))
    best = run = 0
    for q in quiet[2:-2] if n > 6 else quiet:  # ignore the clip's own head and tail
        run = run + 1 if q else 0
        best = max(best, run)
    return round(best * 0.02, 2)


def median_f0(x: np.ndarray) -> float | None:
    """Autocorrelation pitch on 40 ms frames of voiced speech, median over frames. Rough."""
    frame, hop = int(RATE * 0.04), int(RATE * 0.02)
    lo, hi = int(RATE / 400), int(RATE / 70)
    f0s = []
    for i in range(0, len(x) - frame, hop):
        f = x[i:i + frame]
        if np.sqrt((f ** 2).mean()) < 0.02:
            continue
        f = f - f.mean()
        ac = np.correlate(f, f, mode="full")[frame - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] > 0.45:
            f0s.append(RATE / k)
    return round(float(np.median(f0s)), 1) if len(f0s) >= 10 else None


def main(mode: str, out: Path) -> None:
    key = os.environ["OPENROUTER_API_KEY"]
    out.mkdir(parents=True, exist_ok=True)
    if mode == "tags":
        def one(item):
            name, text = item
            x = save(speak(text, "Kore", key), out / f"{name}.wav")
            return {"case": name, "text": text, "duration_s": round(len(x) / RATE, 2), "longest_silence_s": longest_silence_s(x)}
        with ThreadPoolExecutor(2) as pool:
            rows = list(pool.map(one, TAG_CASES.items()))
        base = next(r for r in rows if r["case"] == "plain")
        for r in rows:
            r["extra_s_vs_plain"] = round(r["duration_s"] - base["duration_s"], 2)
    else:
        def one(v):
            x = save(speak(f"{SENT_A} {SENT_B}", v, key), out / f"{v}.wav")
            f0 = median_f0(x)
            guess = None if f0 is None else ("female" if f0 >= 160 else "male" if f0 <= 145 else "unclear")
            draft = "female" if v in DRAFT["female"] else "male"
            return {"voice": v, "duration_s": round(len(x) / RATE, 2), "median_f0_hz": f0, "f0_guess": guess, "repo_draft": draft,
                    "agrees": None if guess in (None, "unclear") else guess == draft}
        with ThreadPoolExecutor(2) as pool:
            rows = list(pool.map(one, VOICES))
    (out / f"probe_{mode}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
