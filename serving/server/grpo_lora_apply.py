"""Attach a GRPO LoRA adapter (modal_grpo_pilot.py, e.g. full_v2/lora_step040.pt) to a loaded Hibiki-Zero LM.

The adapter was trained on top of SFT_FULL (ckpt_r2_100pct_step1001.safetensors). Load SFT_FULL exactly as
usual (bf16), then call attach_grpo_lora(lm, path) BEFORE creating LMGen / starting streaming:

    from grpo_lora_apply import attach_grpo_lora
    lm = ci.get_moshi(device="cuda", dtype=torch.bfloat16).eval()   # ci built with SFT_FULL weights
    meta = attach_grpo_lora(lm, ".../lora_step040.pt")                # prints and asserts 113 layers / 226 tensors
    gen = LMGen(lm, ...)                                                # decode as normal; use PAD -2 (meta["pad_penalty"])

The adapter is applied at RUNTIME: base weights stay bf16, A/B stay fp32, and the delta is added per forward.
Do NOT merge into bf16 weights: the per-weight update is far below bf16 resolution, so a bf16 merge rounds a large
part of it away. If you must merge, merge in fp32 and keep the fp32 weights.

Self-test (CPU-free check of key coverage, needs moshi + the base ckpt):
    python grpo_lora_apply.py --check <lora.pt>
"""
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Linear):
    """Identical to the trainer's adapter. Subclasses nn.Linear so moshi's streaming attention still recognises it."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        nn.Module.__init__(self)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        self.r, self.scale = r, alpha / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.zeros(r, base.in_features, device=dev, dtype=torch.float32), requires_grad=False)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        if self.scale == 0.0:
            return out
        return out + (F.linear(F.linear(x.float(), self.A), self.B) * self.scale).to(out.dtype)


def lora_targets(lm: nn.Module):
    """Temporal Transformer linears + text_linear; never the Depth Transformer, embeddings or cross-attention."""
    return [n for n, m in lm.named_modules() if isinstance(m, nn.Linear)
            and not any(k in n for k in ("depformer", "emb", "cross_attn"))
            and (n.startswith("transformer.") or n == "text_linear")]


def attach_grpo_lora(lm: nn.Module, path: str, scale: float = 1.0) -> dict:
    """Wrap the target linears and load A/B. scale=0 gives back plain SFT_FULL (handy for A/B parity)."""
    ck = torch.load(path, map_location="cpu")
    r, alpha = int(ck["rank"]), float(ck["alpha"])
    targets = lora_targets(lm)
    for n in targets:
        parent = lm
        for part in n.split(".")[:-1]:
            parent = getattr(parent, part)
        leaf = n.split(".")[-1]
        setattr(parent, leaf, LoRALinear(getattr(parent, leaf), r, alpha))
    missing, unexpected = lm.load_state_dict(ck["state"], strict=False)
    miss_lora = [k for k in missing if k.endswith(".A") or k.endswith(".B")]
    assert not miss_lora and not unexpected, f"adapter mismatch: missing {miss_lora[:3]} unexpected {unexpected[:3]}"
    assert len(ck["state"]) == 2 * len(targets), f"{len(ck['state'])} tensors for {len(targets)} layers"
    for m in lm.modules():
        if isinstance(m, LoRALinear):
            m.scale = scale * alpha / r
    print(f"[grpo-lora] step {ck['step']} rank {r} alpha {alpha}: {len(targets)} layers, {len(ck['state'])} tensors "
          f"loaded; decode with PAD penalty {ck.get('pad_penalty')}", flush=True)
    return {"step": ck["step"], "rank": r, "alpha": alpha, "pad_penalty": ck.get("pad_penalty"), "n_layers": len(targets)}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        ck = torch.load(sys.argv[2], map_location="cpu")
        st = ck["state"]
        norms = [float((st[k[:-2] + ".B"].float() @ st[k].float()).norm()) for k in st if k.endswith(".A")]
        print({k: v for k, v in ck.items() if k != "state"}, f"tensors={len(st)}",
              f"|BA| mean={sum(norms) / len(norms):.4f} max={max(norms):.4f}")
    else:
        print(__doc__)
