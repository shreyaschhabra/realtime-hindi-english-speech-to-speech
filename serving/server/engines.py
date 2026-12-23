"""Streaming engines used by server.py. One call per 80 ms frame.

Engine interface:
  start()                 new session (reset state, warm up)
  step(pcm | None)        pcm: float32 [FRAME] input, or None to feed the input end marker.
                          Returns (output pcm float32 [FRAME], is_output_end_token) or None if no output yet.
"""
import numpy as np

SAMPLE_RATE = 24000
FRAME = 1920  # 80 ms


class FakeEngine:
    """No model. Echoes a tone; ends `tail` frames after the input end marker (never, if tail is None). After the
    first end token the tone lasts `audible_tail` more frames, then silence."""

    def __init__(self, tail=5, delay=2, early_end_at=None, audible_tail=0):
        self.tail, self.delay, self.early_end_at, self.log = tail, delay, early_end_at, []
        self.audible_tail = audible_tail

    def start(self):
        self.n, self.since, self.log, self.ended_at = 0, None, [], None

    def step(self, pcm):
        self.log.append("marker" if pcm is None else "audio")
        self.n += 1
        if pcm is None:
            self.since = 0
        elif self.since is not None:
            self.since += 1
        if self.n <= self.delay:
            return None
        end = (self.tail is not None and self.since is not None and self.since >= self.tail) or self.n == self.early_end_at
        if end and self.ended_at is None:
            self.ended_at = self.n
        quiet = self.ended_at is not None and self.n > self.ended_at + self.audible_tail
        return np.full(FRAME, 0.0 if quiet else 0.2, np.float32), end


class HibikiEngine:
    """Hibiki-Zero with the fine-tuned weights. Session start matches the batch evaluation engine: the language model
    is warmed with `max_delay` frames of encoded silence, then fed the codes of each input frame in order. The input
    end marker is one step with every codebook set to the codec cardinality, as in hibiki_zero.add_input_eos."""

    def __init__(self, model_path, mimi_path, tokenizer_path, config_path, device="cuda", pad_penalty=0.0,
                 sampling=None, seed=42, min_conf=0.05, max_hold=12, block_early_end=True,
                 lora_path=None, lora_scale=1.0):
        import torch
        from guards import Guard
        from moshi.models import LMGen, loaders
        from moshi.run_inference import get_condition_tensors
        self.torch, self.device, self.seed, self.pad_penalty = torch, device, seed, float(pad_penalty)
        info = loaders.CheckpointInfo.from_hf_repo(
            "kyutai/hibiki-zero-3b-pytorch-bf16", model_path, mimi_path, tokenizer_path,
            lora_weights=None, config_path=config_path, revision=None)  # every file is local: nothing is downloaded
        self.mimi = info.get_mimi(device=device)
        self.tok = info.get_text_tokenizer()
        lm = info.get_moshi(device=device, dtype=torch.bfloat16, fuse_lora=True)
        self.lora = None
        if lora_path:  # RL adapter: applied at run time in fp32, never merged into the bf16 weights
            from grpo_lora_apply import attach_grpo_lora
            lm.eval()
            self.lora = attach_grpo_lora(lm, lora_path, scale=lora_scale)
        cond = get_condition_tensors(info.model_type, lm, batch_size=1, cfg_coef=1)
        self.guard = Guard(self.tok.pad_id(), self.tok.eos_id(), pad_penalty, min_conf, max_hold, block_early_end)
        hook = self.guard

        self.gen = LMGen(lm, cfg_coef=1, condition_tensors=cond, on_text_logits_hook=hook, **dict(info.lm_gen_config))
        for key, value in (sampling or {}).items():
            setattr(self.gen, key, value)
        with torch.no_grad():  # one-off warm-up codes, encoded outside the streaming state
            zeros = torch.zeros(1, 1, FRAME * self.gen.max_delay, device=device)
            self.warm = self.mimi.encode(zeros)
        self.gen.streaming_forever(1)
        self.mimi.streaming_forever(1)
        self.K = self.warm.shape[1]

    def start(self):
        torch = self.torch
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.text_ids = []  # text token of every output frame of this session (for parity checks)
        self.mimi.reset_streaming()
        self.gen.reset_streaming()
        self.guard.reset()
        with torch.no_grad():
            for s in range(self.warm.shape[-1]):
                self.gen.step(self.warm[:, :, s:s + 1])

    def step(self, pcm):
        torch = self.torch
        with torch.no_grad():
            if pcm is None:
                codes = torch.full((1, self.K, 1), self.mimi.cardinality, device=self.device, dtype=torch.long)
            else:
                codes = self.mimi.encode(torch.from_numpy(np.ascontiguousarray(pcm)).to(self.device)[None, None])
            out = None
            for c in range(codes.shape[-1]):
                tok = self.gen.step(codes[:, :, c:c + 1])
                if tok is None:
                    continue
                self.text_ids.append(tok[0, 0, 0].item())
                wav = self.mimi.decode(tok[:, 1:])[0, 0].float().cpu().numpy()
                out = (wav, tok[0, 0, 0].item() == self.tok.eos_id())
            if pcm is None:  # the model has now received the marker: it may finish
                self.guard.input_ended = True
            return out
