"""Acoustic and channel realism for stress-testing a speech model (Hindi -> English streaming).

One input clip (24 kHz mono) goes through a seeded chain of physically motivated steps and comes out at 24 kHz with the SAME
length, so word times stay valid. The order follows a real call:
    room -> acoustic noise -> mic compression / hot-mic clipping -> [narrowband: sample down to 8 kHz -> band-pass -> codec -> packet loss -> line noise -> gain -> sample up]
    -> fitted handset tilt -> 16-bit storage.
Everything random comes from one numpy Generator, so (clip, condition, severity, seed) always gives the same file.

Built from, and checked against, the org's research (see pipeline/CHANNEL_REALISM_RESEARCH.md):
- sarvam-data-engine natural_data telsim/simulate.py (Mayookh, issue #52): sharp resampler, matched IndicVoices channel (plain 8 kHz,
  cut-offs 4.0-4.3 kHz, fitted spectral tilt EQ_DB, level jitter), room, noise kinds, dropouts, ffmpeg codecs, active-speech SNR.
- sooraj-claude phone401: 300-3400 Hz band-pass, 8 kHz, G.711 mu-law or AMR-NB 5.15/7.95/12.2 kbps (real libopencore codec).
- French lab g1_proxy_bench telephone.py (G.711 chain), Parth channel.py (10 dB noisy call).
Codecs run through ffmpeg (env CHAN_FFMPEG, else `ffmpeg` on PATH, else ~/sooraj-claude/tools/ffmpeg); a missing codec raises, it is never silently skipped.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass, asdict

import numpy as np
from scipy import signal

SR = 24000

# Mean real-minus-simulated long-term spectrum of real IndicVoices narrowband clips, dB per 200 Hz bin (0 to 4.6 kHz); fitted on half of the
# speakers in data-engine issue #52, it took in-band classifier accuracy from ~0.80 to ~0.57 on the other half.
EQ_DB = (-1.3, -1.1, 0.2, 2.3, 3.9, 4.7, 4.8, 2.8, 0.4, -1.4, -1.8, -2.8, -4.3, -5.7, -6.9, -7.8, -8.7, -9.1, -11.4, -14.6, -21.7, -12.6, -2.4)

# No babble (other voices in the background): removed on purpose, background voices would confuse a speech-to-speech model about WHO is speaking
NOISES = ("white", "pink", "brown", "hum", "street", "ar1")


# ------------------------------------------------------------------------------------------------ codecs (ffmpeg)
def ffmpeg_path():
    for c in (os.environ.get("CHAN_FFMPEG"), shutil.which("ffmpeg"), os.path.expanduser("~/sooraj-claude/tools/ffmpeg")):
        if c and os.path.exists(c):
            return c
    return None


def _g726(bits):
    return dict(enc=["-c:a", "g726", "-b:a", f"{bits * 8}k"], cont="g726",
                dec_in=["-f", "g726", "-code_size", str(bits), "-ar", "8000", "-ac", "1"])


CODEC_SPECS = {
    "g711u": dict(enc=["-c:a", "pcm_mulaw"], cont="wav", dec_in=[]),
    "g711a": dict(enc=["-c:a", "pcm_alaw"], cont="wav", dec_in=[]),
    **{f"g726-{b * 8}": _g726(b) for b in (2, 3, 4, 5)},
    **{f"opus-{k}": dict(enc=["-c:a", "libopus", "-application", "voip", "-b:a", f"{k}k"], cont="ogg", dec_in=[]) for k in (6, 8, 12)},
    **{f"amr-{r}": dict(enc=["-c:a", "libopencore_amrnb", "-b:a", f"{r}k"], cont="amr", dec_in=[]) for r in ("4.75", "5.15", "5.9", "6.7", "7.4", "7.95", "10.2", "12.2")},
    "gsm": dict(enc=["-c:a", "libgsm"], cont="gsm", dec_in=["-f", "gsm", "-ar", "8000", "-ac", "1"]),
}


def _run(args, data):
    return subprocess.run(args, input=data, capture_output=True, check=True).stdout


def codec_available(name):
    ff = ffmpeg_path()
    if ff is None or name not in CODEC_SPECS:
        return False
    try:
        codec_roundtrip(np.zeros(800, np.float32) + 0.01 * np.sin(np.arange(800)), name)
        return True
    except Exception:
        return False


_DELAY = {}


def _calibrated_delay(name):
    """Algorithmic delay of a codec in 8 kHz samples, measured ONCE on a seeded band-limited noise burst (no periodic ambiguity, unlike speech
    or harmonic test tones). The delay is a property of the codec, constant across clips."""
    if name not in _DELAY:
        rng = np.random.default_rng(12345)
        n = rng.standard_normal(8000 * 3).astype(np.float32)
        n = signal.sosfilt(signal.butter(4, [300, 3400], "bandpass", fs=8000, output="sos"), n).astype(np.float32)
        n = n / np.abs(n).max() * 0.5
        y = _raw_roundtrip(n, name)
        m = min(len(n), len(y))
        c = signal.correlate(y[:m], n[:m], mode="full", method="fft")
        _DELAY[name] = int(np.argmax(c[m - 1 - 400: m + 400])) - 400      # y is delayed by this many samples (negative = early)
    return _DELAY[name]


def _raw_roundtrip(x8, name):
    ff = ffmpeg_path()
    if ff is None:
        raise RuntimeError("ffmpeg not found (set CHAN_FFMPEG)")
    spec = CODEC_SPECS[name]
    pcm = (np.clip(x8, -1, 1) * 32767).astype("<i2").tobytes()
    enc = _run([ff, "-nostdin", "-v", "error", "-f", "s16le", "-ar", "8000", "-ac", "1", "-i", "-", *spec["enc"], "-f", spec["cont"], "-"], pcm)
    dec = _run([ff, "-nostdin", "-v", "error", *spec["dec_in"], "-i", "-", "-f", "s16le", "-ar", "8000", "-ac", "1", "-"], enc)
    return np.frombuffer(dec, dtype="<i2").astype(np.float32) / 32768.0


def codec_roundtrip(x8, name):
    """Encode and decode 8 kHz mono float audio through a real codec. Returns the same length with the codec's measured delay removed,
    so word times stay valid (Opus and AMR add 5-20 ms)."""
    y = _raw_roundtrip(x8, name)
    d = _calibrated_delay(name)
    if d > 0:
        y = y[d:]
    elif d < 0:
        y = np.pad(y, (-d, 0))
    if len(y) < len(x8):
        y = np.pad(y, (0, len(x8) - len(y)))
    return y[: len(x8)].astype(np.float32)


# ------------------------------------------------------------------------------------------------ pieces
def _sharp_lowpass(cutoff_hz, fs_hz, taps=1201, beta=10.0):
    return signal.firwin(taps, cutoff_hz / (fs_hz / 2), window=("kaiser", beta))


def resample(x, sr_in, sr_out, cutoff_hz=None):
    """Polyphase resampling with a long sharp filter (stopband below -90 dB). Real 8 kHz-sourced files are almost empty above ~4.4 kHz,
    so a soft filter would itself give the simulation away (data-engine #52)."""
    if sr_in == sr_out:
        return x.astype(np.float32)
    g = np.gcd(sr_in, sr_out)
    up, down = sr_out // g, sr_in // g
    cut = cutoff_hz if cutoff_hz else 0.4875 * min(sr_in, sr_out)
    return signal.resample_poly(x, up, down, window=_sharp_lowpass(cut, sr_in * up)).astype(np.float32)


def bandpass(x, sr, lo, hi, order=4):
    sos = signal.butter(order, [lo, min(hi, 0.49 * sr)], btype="bandpass", fs=sr, output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def eq_filter(x, gains_db, sr):
    """Smooth spectral tilt, per 200 Hz bin from 0 to 4.6 kHz; works at any sample rate (the data-engine code only called it at 16 kHz)."""
    nb = len(gains_db)
    f = np.r_[0, (np.arange(nb) + 0.5) * 200.0, 4800.0, sr / 2]
    g = 10 ** (np.r_[gains_db[0], gains_db, gains_db[-1], gains_db[-1]] / 20)
    h = signal.firwin2(513, f, g, fs=sr)
    return signal.fftconvolve(x, h, mode="same").astype(np.float32)


def room(x, sr, t60, rng):
    """Synthetic room: exponentially decaying noise impulse response with the given T60 (seconds), unit direct path, energy-normalised."""
    n = int(sr * min(t60 * 1.2, 1.5))
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / t60)
    ir[0] = 1.0
    ir /= np.sqrt((ir ** 2).sum())
    rms0 = float(np.sqrt((x ** 2).mean())) + 1e-9
    y = signal.fftconvolve(x, ir)[: len(x)].astype(np.float32)
    return y * (rms0 / (float(np.sqrt((y ** 2).mean())) + 1e-9))


def make_noise(kind, n, sr, rng, pool=None):   # pool is unused now; kept so callers do not break
    w = rng.standard_normal(n).astype(np.float32)
    if kind == "white":
        return w
    if kind == "ar1":         # Parth channel.py held-out noise: first-order low-passed uniform noise (acc = 0.85 acc + 0.15 u), no fixed seed here
        return signal.lfilter([0.15], [1.0, -0.85], rng.uniform(-1.0, 1.0, n)).astype(np.float32)
    if kind == "pink":
        b, a = [0.049922035, -0.095993537, 0.050612699, -0.004408786], [1, -2.494956002, 2.017265875, -0.522189400]
        return signal.lfilter(b, a, w).astype(np.float32)
    if kind == "brown":
        c = np.cumsum(w)
        return (c - c.mean()).astype(np.float32)
    if kind == "hum":
        t = np.arange(n) / sr
        return (sum(np.sin(2 * np.pi * 50 * k * t + rng.uniform(0, 6.28)) / k for k in (1, 2, 3, 5)) + 0.05 * w).astype(np.float32)
    if kind == "street":      # rumble + broadband hiss with slow level changes and occasional bursts (traffic, horns)
        slow = np.interp(np.arange(n), np.linspace(0, n, max(2, n // sr + 2)), rng.uniform(0.4, 1.0, max(2, n // sr + 2)))
        low = signal.sosfilt(signal.butter(2, 600, "lowpass", fs=sr, output="sos"), make_noise("brown", n, sr, rng))
        low = low / (np.abs(low).max() + 1e-9)
        hiss = signal.sosfilt(signal.butter(2, [800, 6000], "bandpass", fs=sr, output="sos"), w)
        hiss = hiss / (np.abs(hiss).max() + 1e-9) * 0.4
        y = (low + hiss) * slow
        for _ in range(rng.poisson(0.3 * n / sr)):
            d = int(sr * rng.uniform(0.15, 0.6)); s0 = int(rng.integers(0, max(1, n - d)))
            y[s0:s0 + d] += np.hanning(d) * rng.standard_normal(d) * 1.5
        return y.astype(np.float32)
    raise ValueError(kind)


def active_power(x, sr=SR):
    """Speech power over active 20 ms frames (energy above the 30th percentile), the SNR reference used by data-engine #52."""
    f = sr // 50
    fr = x[: len(x) // f * f].reshape(-1, f)
    e = (fr ** 2).mean(axis=1)
    return float(e[e >= np.percentile(e, 30)].mean()) if len(e) else float((x ** 2).mean())


def add_noise(x, snr_db, noise, sr=SR):
    p_n = float((noise ** 2).mean()) + 1e-12
    return (x + noise * np.sqrt(active_power(x, sr) / p_n / 10 ** (snr_db / 10))).astype(np.float32)


def dropouts(x, sr, rate, rng, plc="zero"):
    """Packet loss: `rate` bursts per second of 20-60 ms. plc='zero' leaves silence; 'repeat' replays the last good 20 ms with a fade (G.711 PLC-like)."""
    y = x.copy()
    f = int(0.02 * sr)
    for _ in range(rng.poisson(rate * len(x) / sr)):
        d = int(sr * rng.uniform(0.02, 0.06)); s0 = int(rng.integers(f, max(f + 1, len(x) - d)))
        if plc == "repeat":
            seg = np.tile(x[s0 - f:s0], d // f + 1)[:d] * np.linspace(1.0, 0.3, d)
            y[s0:s0 + d] = seg
        else:
            y[s0:s0 + d] = 0.0
    return y


def measured_rolloff_hz(x, sr=SR, frac=0.999):
    """Frequency below which `frac` of the energy lies (D-017 of the French lab); about 3.6 kHz for phone-mic speech, 7+ kHz for wideband."""
    if len(x) < 2:
        return 0.0
    spec = np.abs(np.fft.rfft(x.astype(np.float64))) ** 2
    if spec.sum() <= 0:                                  # a silent clip has no roll-off
        return 0.0
    c = np.cumsum(spec) / spec.sum()
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float(f[min(int(np.searchsorted(c, frac)), len(f) - 1)])


# ------------------------------------------------------------------------------------------------ chain
@dataclass
class Chain:
    t60: float | None = None            # room reverb time, seconds
    noise: str | None = None            # acoustic noise kind (one of NOISES)
    snr_db: float | None = None         # active-speech SNR of that noise
    nb: bool = False                    # narrowband telephone stage
    down_cutoff: float = 3900.0         # Hz, anti-alias filter before sampling to 8 kHz (matched IndicVoices: 4000-4300)
    up_cutoff: float = 4100.0
    band: tuple | None = None           # (lo, hi) Hz band-pass at 8 kHz; None = plain 8 kHz sampling like real IndicVoices phone speech
    codec: str | None = None            # key of CODEC_SPECS
    dropout_per_s: float = 0.0
    plc: str = "zero"
    line_snr_db: float | None = None    # extra noise added after the codec, at 8 kHz
    line_noise: str = "white"           # kind of that line noise ("ar1" = Parth's noisy-call noise)
    gain_db: float = 0.0
    tilt_scale: float = 0.0             # strength of the fitted IndicVoices handset tilt (1.0 = the fit)
    drive_db: float = 0.0               # hot-mic gain before hard clipping at 0.98 (0 = no clipping)
    compress: float = 0.0               # tanh drive; 0 = none

    def describe(self):
        return asdict(self)


def apply(x, sr, chain, rng, pool=None):
    """x: mono float32 at sr (24000). Returns (y, info) with len(y) == len(x)."""
    assert sr == SR, "chain is built for 24 kHz audio"
    n = len(x)
    peak_in = float(np.abs(x).max()) + 1e-9
    y = x.astype(np.float32)
    info = {}
    if chain.t60:
        y = room(y, sr, chain.t60, rng)
    if chain.noise and chain.snr_db is not None:
        y = add_noise(y, chain.snr_db, make_noise(chain.noise, n, sr, rng, pool), sr)
    if chain.compress:                                  # mic preamp / AGC and hot-mic clipping happen BEFORE the phone path: a nonlinearity after
        k = chain.compress                              # band-limiting would put harmonics above 4.4 kHz that no real phone clip has
        y = (np.tanh(k * y) / np.tanh(k)).astype(np.float32)
    if chain.drive_db:
        y = np.clip(y * 10 ** (chain.drive_db / 20), -0.98, 0.98)
    if chain.nb:
        y8 = resample(y, sr, 8000, cutoff_hz=chain.down_cutoff)
        if chain.band:
            y8 = bandpass(y8, 8000, *chain.band)
        y8 = y8 / (np.abs(y8).max() + 1e-9) * min(peak_in, 0.95)
        if chain.codec:
            y8 = codec_roundtrip(y8, chain.codec)
        if chain.dropout_per_s:
            y8 = dropouts(y8, 8000, chain.dropout_per_s, rng, chain.plc)
        if chain.line_snr_db is not None:
            y8 = add_noise(y8, chain.line_snr_db, make_noise(chain.line_noise, len(y8), 8000, rng), 8000)
        y8 = y8 * 10 ** (chain.gain_db / 20)
        y = resample(y8, 8000, sr, cutoff_hz=chain.up_cutoff)
    else:
        y = y * 10 ** (chain.gain_db / 20)
        if chain.dropout_per_s:
            y = dropouts(y, sr, chain.dropout_per_s, rng, chain.plc)
    if chain.tilt_scale:
        rms0 = float(np.sqrt((y ** 2).mean())) + 1e-9
        y = eq_filter(y, np.asarray(EQ_DB) * chain.tilt_scale, sr)
        if chain.nb:   # the 513-tap tilt filter leaks about -40 dB above the band (found by verify.py); re-apply a sharp edge just above the phone band
            y = signal.fftconvolve(y, _sharp_lowpass(chain.up_cutoff + 100.0, sr), mode="same").astype(np.float32)
        y = y * (rms0 / (float(np.sqrt((y ** 2).mean())) + 1e-9))
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    y = y[:n]
    pk = float(np.abs(y).max())
    if pk > 0.99:                                       # level jitter must not clip after the phone path: scale down, never hard-clip here
        y = y * np.float32(0.99 / pk)
    y = (np.round(y * 32768.0).clip(-32768, 32767) / 32768.0).astype(np.float32)     # the 16-bit grid soundfile reads, so a clean clip is bit-exact
    info["rolloff_999_hz"] = measured_rolloff_hz(y, sr)
    info["peak"] = float(np.abs(y).max())
    return y, info


def seed_for(global_seed, clip_id, condition, severity):
    h = hashlib.blake2b(f"{global_seed}:{clip_id}:{condition}:{severity}".encode("utf-8"), digest_size=8).hexdigest()
    return int(h, 16)


def sooraj_phone(x, cid):
    """Sooraj's phone401 chain, command for command (sooraj-claude/phone401/build_phone401.py): ffmpeg 24k -> 8k with highpass 300 + lowpass 3400, then G.711 mu-law
    (md5(id) even) or AMR-NB 5.15/7.95/12.2 kbps ((md5//2) % 3), decode back to 24 kHz, trim or zero-pad to the source length. Needs his ffmpeg (libopencore_amrnb).
    Used as a PARITY condition so our stress sets are comparable with the phone401 numbers; returns (y, condition name)."""
    import tempfile
    import wave
    ff = ffmpeg_path()
    if ff is None:
        raise RuntimeError("ffmpeg not found (set CHAN_FFMPEG)")
    h = int(hashlib.md5(cid.encode()).hexdigest(), 16)
    if h % 2 == 0:
        name, enc, ext = "g711", ["-c:a", "pcm_mulaw"], "wav"
    else:
        br = ["5.15k", "7.95k", "12.2k"][(h // 2) % 3]
        name, enc, ext = f"amr-{br}", ["-c:a", "libopencore_amrnb", "-b:a", br], "amr"
    pcm = np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2")
    with tempfile.TemporaryDirectory() as td:
        src, mid, back = f"{td}/s.wav", f"{td}/m.{ext}", f"{td}/b.wav"
        with wave.open(src, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
            w.writeframes(pcm.tobytes())
        subprocess.run([ff, "-v", "error", "-y", "-i", src, "-ac", "1", "-ar", "8000", "-af", "highpass=f=300,lowpass=f=3400", *enc, mid], check=True)
        subprocess.run([ff, "-v", "error", "-y", "-i", mid, "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", back], check=True)
        with wave.open(back) as w:
            data = w.readframes(w.getnframes())
    n = len(x)
    data = data[: n * 2] if len(data) >= n * 2 else data + b"\0" * (n * 2 - len(data))
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0, name
