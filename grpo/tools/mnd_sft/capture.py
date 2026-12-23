"""Greedy PAD-2 generation that keeps text tokens, audio codes and output audio.

Same decode as evaluate.generate (greedy, cfg 1, PAD logit lowered by 2, eager
graphs); the only addition is that the generator's returned frames are kept.
"""
import wave

import torch

from .replay import Eager

FRAME_RATE = 12.5


@torch.no_grad()
def generate_capture(lm, ci, conditions, user, pad, penalty=2.):
    """Return (raw_text, frames).

    raw_text: every sampled text token, indexed by raw input step (warmup
        included), identical to evaluate.generate.
    frames: [1, 1+dep_q, N] on the output clock, or None if nothing came out.
        Channel 0 is text, the rest are audio codes. Output frame 0 is the
        first frame after the codec delays have filled.
    """
    from moshi.models import LMGen
    import moshi.models.lm as module
    original = module.CUDAGraphed
    raw, frames = [], []

    def hook(logits):
        logits[..., pad] -= penalty

    try:
        module.CUDAGraphed = Eager
        settings = dict(ci.lm_gen_config)
        settings.update(use_sampling=False, cfg_coef=1, on_text_logits_hook=hook,
                        on_text_hook=lambda x: raw.append(int(x.item())))
        gen = LMGen(lm, condition_tensors=conditions, **settings)
        with gen.streaming(1):
            for s in range(user.shape[-1]):
                out = gen.step(user[..., s:s + 1])
                if out is not None:
                    frames.append(out.detach().cpu())
    finally:
        module.CUDAGraphed = original
    if not frames:
        return raw, None
    joined = torch.cat(frames, -1)
    if joined.shape[1] != 1 + lm.dep_q or bool((joined[:, 1:] < 0).any()):
        raise ValueError('invalid generated audio codes')
    return raw, joined


def output_frames(frames, pad, eos):
    """Text on the output clock: non-PAD tokens before the first end token."""
    text = [] if frames is None else frames[0, 0].tolist()
    end = next((i for i, t in enumerate(text) if t == eos), None)
    stop = len(text) if end is None else end
    return {'frame_count': len(text), 'eos_output_frame': end,
            'content_frames': [[i, t] for i, t in enumerate(text[:stop]) if t > pad]}


@torch.no_grad()
def decode_audio(mimi, frames, end_frame, device):
    """Decode all audio codes, then cut at the end token's frame if there is one.

    Returns (float32 mono tensor on CPU, sample rate). Audio after the end
    token is dropped from the waveform; the codes are saved in full by caller.
    """
    if frames is None:
        return torch.zeros(0), int(mimi.sample_rate)
    pcm = mimi.decode(frames[:, 1:].to(device))[0, 0].float().cpu()
    if end_frame is not None:
        pcm = pcm[:end_frame * int(mimi.sample_rate / FRAME_RATE)]
    if not torch.isfinite(pcm).all():
        raise ValueError('nonfinite output audio')
    return pcm, int(mimi.sample_rate)


def write_wav(path, pcm, rate):
    """16-bit mono PCM; returns the share of samples that had to be clipped."""
    clipped = float((pcm.abs() > 1).float().mean()) if pcm.numel() else 0.
    data = (pcm.clamp(-1, 1) * 32767).round().to(torch.int16).numpy().tobytes()
    tmp = path.with_suffix('.wav.tmp')
    with wave.open(str(tmp), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(data)
    tmp.replace(path)
    return clipped
