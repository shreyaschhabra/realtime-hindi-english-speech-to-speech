"""Round-2 Hibiki SFT batched audio loader with input-only acoustic augmentations.

Based directly on joint_audio.py, adding:
1. Input-only (hi_wav ONLY) channel augmentations with zero timing warp
   and zero time-masking:
   - Telephony narrowband (300-3400 Hz Butterworth + 8 kHz polyphase + optional u-law)
   - Loudness / gain jitter (-10 dB to +6 dB, peak <= 0.95)
   - Gentle 1/f pink background noise (SNR 18-30 dB relative to active speech RMS)
   - Mild 1-tap mic spectral tilt (a in [-0.35, +0.35], RMS-matched)
   The original recipe chooses probability by the clip ID's source pattern.
2. Attenuation of loud English targets to a -3.0 dBFS peak.
"""
import hashlib
from pathlib import Path
import numpy as np
from scipy.signal import butter, resample_poly, sosfilt
import torch
SR = 24000
SAMPLES_PER_FRAME = 1920
TEXT_PAD = 3
TEXT_EPAD = 0
TEXT_EOS = 2
TARGET_EN_PEAK = 10.0 ** (-3.0 / 20.0)  # -3.0 dBFS (~0.70795)

# Precompute 4th-order 300-3400 Hz telephony bandpass at 24 kHz once.
_TELE_SOS = butter(4, [300.0, 3400.0], btype="bandpass", fs=SR, output="sos")


def _active_rms(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    p = x.astype(np.float64) ** 2
    thr = np.percentile(p, 70) * 0.1
    sel = p[p >= thr]
    return float(np.sqrt(np.mean(sel))) if len(sel) else float(np.sqrt(np.mean(p)))


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Fast FFT 1/f pink noise of exact length n, unit RMS."""
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    scale = np.where(freqs > 20.0, 1.0 / np.sqrt(np.maximum(freqs, 20.0)), 0.0)
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    rms = float(np.sqrt(np.mean(pink.astype(np.float64) ** 2))) + 1e-8
    return pink / rms


def _mu_law_8bit(x: np.ndarray, mu: float = 255.0) -> np.ndarray:
    xc = np.clip(x, -1.0, 1.0)
    comp = np.sign(xc) * np.log1p(mu * np.abs(xc)) / np.log1p(mu)
    q = np.round((comp + 1.0) * 127.5) / 127.5 - 1.0
    exp = np.sign(q) * (1.0 / mu) * ((1.0 + mu) ** np.abs(q) - 1.0)
    return exp.astype(np.float32)


def _is_vaani(cid: str) -> bool:
    low = cid.lower()
    return low.startswith("vaani") or low.startswith("gv_") or "vaani" in low


def _is_clean_studio_or_synth(cid: str) -> bool:
    if cid.startswith("vol-"):
        return True
    if not cid.startswith("rec-") and not _is_vaani(cid) and "-" in cid:
        return True
    return False


def augment_hindi_input(wav: np.ndarray, cid: str, rng: np.random.Generator) -> np.ndarray:
    """Apply conservative, timing-preserving input-only augmentations to hi_wav."""
    n = len(wav)
    if n < 240:
        return wav

    vaani = _is_vaani(cid)
    clean_src = _is_clean_studio_or_synth(cid)
    # Keep ~45-50% overall clean: apply less on already-noisy Vaani, more on clean studio/synth.
    p_aug = 0.25 if vaani else (0.60 if clean_src else 0.45)
    if rng.random() >= p_aug:
        return wav

    y = wav.astype(np.float32, copy=True)
    applied = False

    # 1. Telephony narrowband (skip on already-narrowband Vaani)
    if not vaani and rng.random() < 0.38:
        # 24k -> 8k -> 24k exact length preservation + 300-3400 Hz bandpass
        y8 = resample_poly(y, 1, 3)
        y24 = resample_poly(y8, 3, 1)
        if len(y24) >= n:
            y = y24[:n].astype(np.float32)
        else:
            y = np.pad(y24, (0, n - len(y24))).astype(np.float32)
        y = sosfilt(_TELE_SOS, y).astype(np.float32)
        if rng.random() < 0.50:
            pk = float(np.max(np.abs(y))) + 1e-8
            y = _mu_law_8bit(y / max(pk, 1e-4)) * pk
        applied = True

    # 2. Mild 1-tap mic spectral tilt (zero timing shift, RMS-matched)
    if rng.random() < 0.30:
        a = float(rng.uniform(-0.35, 0.35))
        r0 = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) + 1e-8
        yt = y.copy()
        yt[1:] = y[1:] - a * y[:-1]
        r1 = float(np.sqrt(np.mean(yt.astype(np.float64) ** 2))) + 1e-8
        y = (yt * (r0 / r1)).astype(np.float32)
        applied = True

    # 3. Gentle 1/f pink background noise at high SNR (18-30 dB)
    if rng.random() < 0.50:
        snr_db = float(rng.uniform(18.0, 30.0))
        sig_rms = _active_rms(y)
        if sig_rms > 1e-5:
            noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
            y = y + _pink_noise(n, rng) * np.float32(noise_rms)
            applied = True

    # 4. Loudness / gain jitter (-10 dB to +6 dB, peak <= 0.95)
    if (not applied) or (rng.random() < 0.65):
        gain_db = float(rng.uniform(-10.0, 6.0))
        y = y * np.float32(10.0 ** (gain_db / 20.0))

    pk = float(np.max(np.abs(y)))
    if pk > 0.95:
        y = y * np.float32(0.95 / pk)
    assert len(y) == n, (len(y), n)
    return np.ascontiguousarray(y, dtype=np.float32)


def _read_mono_24k(path: Path) -> np.ndarray:
    import sphn

    waveform, rate = sphn.read(str(path))
    if rate != SR:
        waveform = sphn.resample(waveform, rate, SR)
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0)
    elif arr.ndim != 1:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _normalize_target_peak(en_wav: np.ndarray, target_peak: float = TARGET_EN_PEAK) -> np.ndarray:
    """Bring un-normalized replay clips (~0.987 peak) cleanly down to -3.0 dBFS."""
    if len(en_wav) == 0:
        return en_wav
    pk = float(np.max(np.abs(en_wav)))
    if pk > target_peak * 1.03:
        en_wav = np.ascontiguousarray(en_wav * np.float32(target_peak / pk), dtype=np.float32)
    return en_wav


def _load_clip_pair(r: dict, root: Path, augment: bool, seed: int, norm_target_en: bool, channel_augmenter=None):
    frames = r["earliest_output_eos_frame"] + 1
    cap = frames * SAMPLES_PER_FRAME

    hi_path = Path(r["Hindi_audio"])
    if not hi_path.is_file():
        hi_path = root / "hindi" / hi_path.name
    en_path = Path(r["scheduled_audio"])
    if not en_path.is_file():
        en_path = root / "english" / en_path.name

    hi_wav = _read_mono_24k(hi_path)
    en_wav = _read_mono_24k(en_path)
    if len(hi_wav) > cap or len(en_wav) > cap:
        raise ValueError(f"Plan truncates audio for {r['id']}")
    t_ids = r["text_ids"]
    if len(t_ids) != frames:
        raise ValueError(f"text_ids length mismatch for {r['id']}")

    if channel_augmenter is not None:
        hi_wav = channel_augmenter(hi_wav, r["id"])
    elif augment:
        h = int(hashlib.blake2b(f"{seed}:{r['id']}".encode("utf-8"), digest_size=8).hexdigest(), 16)
        hi_wav = augment_hindi_input(hi_wav, r["id"], np.random.default_rng(h))
    if norm_target_en:
        en_wav = _normalize_target_peak(en_wav)

    return hi_wav, en_wav, frames, t_ids, r["id"]


def load_batch_waveforms(batch_rows, root, io_pool=None, augment=True, seed=0, norm_target_en=True,
                         channel_augmenter=None):
    """Load, optionally augment Hindi input, normalize target peak, and pad a batch on CPU."""
    root = Path(root)
    if io_pool is not None and len(batch_rows) > 1:
        futs = [
            io_pool.submit(_load_clip_pair, r, root, augment, seed, norm_target_en, channel_augmenter)
            for r in batch_rows
        ]
        loaded = [f.result() for f in futs]
    else:
        loaded = [_load_clip_pair(r, root, augment, seed, norm_target_en, channel_augmenter) for r in batch_rows]

    lengths = [x[2] for x in loaded]
    max_frames = max(lengths)
    max_samples = max_frames * SAMPLES_PER_FRAME
    bsz = len(loaded)

    hi_buf = np.zeros((bsz, 1, max_samples), dtype=np.float32)
    en_buf = np.zeros((bsz, 1, max_samples), dtype=np.float32)
    text_buf = np.full((bsz, 1, max_frames), -1, dtype=np.int64)
    hi_samples = []
    ids = []

    for i, (hi_wav, en_wav, frames, t_ids, cid) in enumerate(loaded):
        hi_buf[i, 0, : len(hi_wav)] = hi_wav
        en_buf[i, 0, : len(en_wav)] = en_wav
        hi_samples.append(len(hi_wav))
        text_buf[i, 0, :frames] = t_ids
        ids.append(cid)

    return {
        "hi_wav": torch.from_numpy(hi_buf),
        "en_wav": torch.from_numpy(en_buf),
        "text": torch.from_numpy(text_buf),
        "lengths": lengths,
        "hi_samples": hi_samples,
        "max_frames": max_frames,
        "ids": ids,
    }


@torch.no_grad()
def encode_batch_codes(batch, mimi, device, zero_token_id=-1):
    """Batch-encode Hindi + English waveforms with Mimi and apply per-clip EOS and right-padding."""
    max_frames = batch["max_frames"]
    lengths = batch["lengths"]
    bsz = len(lengths)

    if mimi.frame_rate != 12.5 or mimi.cardinality != 2048:
        raise ValueError("Expected the pinned 12.5 Hz Mimi codec with 2,048 entries")
    eos_frames = [(samples + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME for samples in batch["hi_samples"]]
    for clip_id, samples, eos, length in zip(batch["ids"], batch["hi_samples"], eos_frames, lengths, strict=True):
        if samples <= 0 or eos >= length:
            raise ValueError(f"{clip_id}: source EOS does not fit after the last input frame")

    hi_wav = batch["hi_wav"].to(device, non_blocking=True)
    en_wav = batch["en_wav"].to(device, non_blocking=True)
    hi_codes = mimi.encode(hi_wav)
    en_codes = mimi.encode(en_wav)
    if tuple(hi_codes.shape) != (bsz, 16, max_frames) or tuple(en_codes.shape) != (bsz, 16, max_frames):
        raise ValueError(f"Unexpected batched Mimi shape: {tuple(hi_codes.shape)}, {tuple(en_codes.shape)}")

    pos = torch.arange(max_frames, device=device)[None, None, :]
    eos_idx = torch.tensor(eos_frames, device=device)[:, None, None]
    hi_codes = torch.where(pos == eos_idx, torch.full_like(hi_codes, mimi.cardinality), hi_codes)

    lens_t = torch.tensor(lengths, device=device)[:, None, None]
    pad_mask = pos >= lens_t
    if pad_mask.any():
        hi_codes = hi_codes.masked_fill(pad_mask, zero_token_id)
        en_codes = en_codes.masked_fill(pad_mask, zero_token_id)

    text = batch["text"].to(device, non_blocking=True)
    return text, en_codes, hi_codes, lens_t


def joint_loss(
    model, conditions, text, english, hindi, lengths=None, *,
    pad_weight=1.0, semantic_weight=1.0, diagnostics=None,
):
    """Moshi applies checkpoint delays and temporal shift internally. Supports batch size >= 1."""
    if (
        text.shape[0] != english.shape[0]
        or text.shape[1] != 1
        or text.shape[2] != english.shape[2]
        or english.shape != hindi.shape
    ):
        raise ValueError("Expected aligned full-clip streams")
    output = model(torch.cat((text, english, hindi), dim=1).long(), conditions)
    text_mask = output.text_mask
    audio_mask = output.mask
    if lengths is not None:
        t_max = english.shape[-1]
        pos = torch.arange(t_max, device=english.device)[None, None, :]
        text_delay = model.delays[0]
        audio_delays = torch.tensor(
            model.delays[model.audio_offset : model.audio_offset + model.dep_q],
            device=english.device,
        )[None, :, None]
        text_mask = text_mask & (pos < (lengths - text_delay))
        audio_mask = audio_mask & (pos < (lengths - audio_delays))
    text_logits = output.text_logits[text_mask].float()
    text_targets = text[text_mask].long()
    audio_logits = output.logits[audio_mask].float()
    audio_targets = english[audio_mask].long()
    ce = torch.nn.functional.cross_entropy

    if pad_weight == 1.0:
        text_loss = ce(text_logits, text_targets)
    else:
        text_ce = ce(text_logits, text_targets, reduction="none")
        # A fixed token denominator keeps every non-PAD gradient unchanged
        # in this ablation, including EPAD and EOS.
        text_loss = torch.where(text_targets == TEXT_PAD, pad_weight * text_ce, text_ce).mean()

    if semantic_weight != 1.0 or diagnostics is not None:
        audio_books = torch.arange(english.shape[1], device=english.device)[None, :, None]
        audio_groups = audio_books.expand_as(audio_mask)[audio_mask]
    if semantic_weight == 1.0:
        audio_loss = ce(audio_logits, audio_targets)
    else:
        audio_ce = ce(audio_logits, audio_targets, reduction="none")
        weights = torch.where(audio_groups == 0, semantic_weight, 1.0)
        audio_loss = (weights * audio_ce).sum() / weights.sum()

    if diagnostics is not None:
        with torch.no_grad():
            text_groups = torch.where(
                text_targets == TEXT_PAD, 0, torch.where(
                    text_targets == TEXT_EPAD, 1, torch.where(text_targets == TEXT_EOS, 2, 3)
                )
            )
            diagnostics["text"] = _group_metrics(
                text_logits, text_targets, text_groups, ["pad", "epad", "eos", "lexical"],
            )
            diagnostics["audio"] = _group_metrics(
                audio_logits, audio_targets, audio_groups, [f"cb{i}" for i in range(english.shape[1])],
            )
    return text_loss, audio_loss


def _group_metrics(logits, targets, groups, names):
    ce = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    correct = (logits.argmax(dim=-1) == targets).float()
    n = len(names)
    counts = logits.new_zeros(n).scatter_add_(0, groups, torch.ones_like(ce))
    total_ce = logits.new_zeros(n).scatter_add_(0, groups, ce)
    hits = logits.new_zeros(n).scatter_add_(0, groups, correct)
    return {
        name: {"tokens": int(count), "ce": loss / count if count else None,
               "accuracy": hit / count if count else None}
        for name, (count, loss, hit) in zip(names, torch.stack((counts, total_ce, hits), dim=1).tolist(), strict=True)
    }
