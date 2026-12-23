# Loss checks (synthetic tensors only)

`python3 tests/losses/run_checks.py` runs 20 checks on `grpo/losses.py` with random tensors: the sampled-distribution log-prob (temperature and top-k), the GRPO clipped surrogate (skip on no spread, ratio 1 at start, best attempt up and worst down, masked frames and event windows), the pair guard, DPO and CPO values at known points, and the lookahead KL with its 10-nat cap.

What it does not show: that the logits captured on the node are what the sampler sees, that the fixed top-k support is a good surrogate on the real model, or that any of these losses improves the model. No model output has been through this code.
