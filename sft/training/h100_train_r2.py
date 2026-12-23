"""Run a frozen Hibiki joint-SFT control or one loss ablation on H100."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import signal
import time

from preflight import read_ids, read_manifest, require_hash, sha256, validate_model_config
from parameter_scope import select_trainable, verify_frozen_export
from channel_aug_v31 import POLICY, SFT_POLICY, TrainingChannelMix, resolve_corpus_classes


LOSS_ARMS = {
    "plain": (1.0, 1.0),
    "pad_half": (0.5, 1.0),
    "semantic_5x": (1.0, 5.0),
    "pad_half_semantic_5x": (0.5, 5.0),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--manifest-sha256", required=True)
    ap.add_argument("--train-ids", required=True, type=Path, help="One approved training ID per line")
    ap.add_argument("--exclude-ids", required=True, action="append", type=Path, help="Held-out IDs, including recordings excluded by the split audit. Repeat for each list.")
    ap.add_argument("--init-ckpt", type=Path)
    ap.add_argument("--init-sha256")
    ap.add_argument("--upstream", type=Path, help="Local Mimi weights, tokenizer and config")
    ap.add_argument("--out", type=Path, help="New run directory")
    ap.add_argument("--final-checkpoint-only", action="store_true", help="Skip scheduled intermediate weight exports")
    ap.add_argument("--preflight-only", action="store_true", help="Check manifest and split inputs on CPU, then exit")
    ap.add_argument("--peak-lr", type=float, default=1.5e-6)
    ap.add_argument("--min-lr", type=float, default=2.0e-7)
    ap.add_argument("--warmup-steps", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-batch-frames", type=int, default=3840)
    ap.add_argument("--max-batch-size", type=int, default=12)
    ap.add_argument("--prefetch", type=int, default=8)
    ap.add_argument("--augmentation-policy", choices=(SFT_POLICY, POLICY, "round2", "off"), default=SFT_POLICY)
    ap.add_argument("--augmentation-source-manifest", type=Path, action="append", default=[],
                    help="Part A JSONL or ID-to-corpus_class JSONL for v3.1 profiles; repeat as needed")
    ap.add_argument("--augmentation-clean-ids", type=Path,
                    help="Keep these source clips clean in v3.1, for example verified native phone audio")
    ap.add_argument("--augmentation-wideband-ids", type=Path,
                    help="Verified wideband real clips eligible for the conservative SFT mix")
    ap.add_argument("--no-augment", action="store_true", help="Alias for disabling Hindi input augmentation")
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--loss-arm", choices=LOSS_ARMS, default="plain")
    ap.add_argument("--parameter-scope", choices=("full", "hindi_input_embeddings"), default="full")
    ap.add_argument("--scope-smoke", action="store_true", help="Verify the first real update and export, then exit")
    ap.add_argument("--stream-metrics-every", type=int, default=100, help="Log per-group CE and accuracy at this interval, 0 disables it")
    a = ap.parse_args()

    if min(a.epochs, a.max_batch_frames, a.max_batch_size, a.prefetch) < 1:
        ap.error("epoch, batch and prefetch limits must be positive")
    if a.warmup_steps < 0 or a.stream_metrics_every < 0:
        ap.error("warmup steps and metrics interval must be nonnegative")
    if not (0 <= a.min_lr <= a.peak_lr < math.inf and a.peak_lr > 0):
        ap.error("require 0 <= min-lr <= peak-lr, with a finite positive peak")
    if not a.preflight_only and not all((a.init_ckpt, a.init_sha256, a.upstream, a.out)):
        ap.error("training requires --init-ckpt, --init-sha256, --upstream and --out")
    if a.no_augment:
        a.augmentation_policy = "off"
    uses_channel_mix = a.augmentation_policy in (POLICY, SFT_POLICY)
    if a.augmentation_clean_ids and not uses_channel_mix:
        ap.error("--augmentation-clean-ids applies to the v3.1 channel policies")
    if a.augmentation_wideband_ids and a.augmentation_policy != SFT_POLICY:
        ap.error("--augmentation-wideband-ids applies to the conservative SFT mix")
    channel_mix = None
    try:
        rows, inputs = read_manifest(
            a.manifest, a.manifest_sha256, a.train_ids, a.exclude_ids, a.max_batch_frames,
        )
        if uses_channel_mix:
            labels, inputs["augmentation"] = resolve_corpus_classes(rows, a.augmentation_source_manifest)
            inputs["augmentation"]["policy"] = a.augmentation_policy
            clean_ids = set()
            wideband_ids = set()
            if a.augmentation_clean_ids:
                clean_ids, clean_hash = read_ids(a.augmentation_clean_ids)
                inputs["augmentation"]["explicit_clean_ids"] = {
                    "path": str(a.augmentation_clean_ids), "sha256": clean_hash, "matched": len(labels.keys() & clean_ids),
                }
            if a.augmentation_wideband_ids:
                wideband_ids, wideband_hash = read_ids(a.augmentation_wideband_ids)
                inputs["augmentation"]["verified_wideband_ids"] = {
                    "path": str(a.augmentation_wideband_ids), "sha256": wideband_hash,
                    "matched_eligible_real": sum(labels.get(cid) == "real" and cid not in clean_ids for cid in wideband_ids),
                }
        else:
            inputs["augmentation"] = {"policy": a.augmentation_policy}
        if a.preflight_only:
            print(json.dumps({"status": "PASS", **inputs}, indent=2))
            return
        inputs["init_sha256"] = require_hash(a.init_ckpt, a.init_sha256)
        validate_model_config(a.upstream / "config.json")
        inputs["upstream_sha256"] = {
            name: sha256(a.upstream / name)
            for name in ("mimi.safetensors", "tokenizer.model", "config.json")
        }
        if uses_channel_mix:
            channel_mix = TrainingChannelMix(labels, a.epochs, clean_ids,
                                             policy=a.augmentation_policy, wideband_ids=wideband_ids)
            inputs["augmentation"].update(channel_mix.receipt)
    except (OSError, ValueError) as error:
        ap.error(str(error))

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import bitsandbytes as bnb
    import numpy as np
    import torch
    from moshi.models import loaders
    from moshi.run_inference import get_condition_tensors
    from safetensors.torch import save_file
    from joint_audio_r2 import load_batch_waveforms, encode_batch_codes, joint_loss

    augment = a.augmentation_policy != "off"
    pad_weight, semantic_weight = LOSS_ARMS[a.loss_arm]
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    a.out.mkdir(parents=True, exist_ok=False)
    source_dir = Path(__file__).resolve().parent
    run_config = {
        "inputs": inputs,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()
                 if k not in ("exclude_ids", "augmentation_source_manifest")},
        "loss": {"pad": pad_weight, "epad": 1.0, "eos": 1.0, "semantic": semantic_weight},
        "code_sha256": {
            name: sha256(source_dir / name)
            for name in ("h100_train_r2.py", "joint_audio_r2.py", "preflight.py", "parameter_scope.py", "channel_aug_v31.py")
        },
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "scipy", "moshi", "sphn", "bitsandbytes", "safetensors")
        },
    }
    (a.out / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    start = time.monotonic()

    print(f"Verified init weights: {a.init_ckpt} (sha256={inputs['init_sha256']})", flush=True)

    ci = loaders.CheckpointInfo.from_hf_repo(
        "kyutai/hibiki-zero-3b-pytorch-bf16",
        str(a.init_ckpt),
        str(a.upstream / "mimi.safetensors"),
        str(a.upstream / "tokenizer.model"),
        lora_weights=None,
        config_path=str(a.upstream / "config.json"),
        revision=None,
    )
    mimi = ci.get_mimi(device="cuda").eval().requires_grad_(False)
    lm = ci.get_moshi(device="cuda", dtype=torch.bfloat16, fuse_lora=True).train()
    lm.transformer.checkpointing = False
    lm.depformer.checkpointing = False
    lm.float()

    trainable = select_trainable(lm, a.parameter_scope)
    trainable_params = list(trainable.values())
    subset = a.parameter_scope == "hindi_input_embeddings"
    scope_info = {"parameter_scope": a.parameter_scope,
                  "trainable_parameters": sum(p.numel() for p in trainable_params),
                  "trainable_names": list(trainable)}
    (a.out / "parameter_scope.json").write_text(json.dumps(scope_info, indent=2), encoding="utf-8")
    optimizer = bnb.optim.AdamW8bit(trainable_params, lr=a.peak_lr)
    # Canonicalize input order by id first so batching is independent of input file ordering
    rows.sort(key=lambda r: r["id"])

    all_batches = []
    for ep in range(a.epochs):
        ep_rng = random.Random(a.seed + 1009 * ep)
        # Shuffle within 16-frame (~1.28s) length strata so sources (IV/synth/vol/replay)
        # mix evenly inside every batch instead of clustering alphabetically by ID prefix!
        keyed = [((r["earliest_output_eos_frame"] + 1) // 16, ep_rng.random(), r) for r in rows]
        keyed.sort(key=lambda x: (x[0], x[1]))

        ep_batches = []
        cur = []
        cur_max = 0
        for _, _, r in keyed:
            f_len = r["earliest_output_eos_frame"] + 1
            nxt_max = max(cur_max, f_len)
            if cur and (len(cur) >= a.max_batch_size or (len(cur) + 1) * nxt_max > a.max_batch_frames):
                ep_batches.append(cur)
                cur = [r]
                cur_max = f_len
            else:
                cur.append(r)
                cur_max = nxt_max
        if cur:
            ep_batches.append(cur)

        ep_rng.shuffle(ep_batches)
        if ep == 0:
            # Put worst-case frame-count batch at step 1 to verify peak VRAM headroom immediately
            worst_idx = max(
                range(len(ep_batches)),
                key=lambda i: len(ep_batches[i]) * max(x["earliest_output_eos_frame"] + 1 for x in ep_batches[i]),
            )
            ep_batches[0], ep_batches[worst_idx] = ep_batches[worst_idx], ep_batches[0]
        all_batches.extend((ep, b) for b in ep_batches)

    # Persist exact deterministic batch order for reproducibility
    (a.out / "batch_order.json").write_text(
        json.dumps(
            dict(
                seed=a.seed,
                epochs=a.epochs,
                total_steps=len(all_batches),
                batches=[[r["id"] for r in b] for _, b in all_batches],
            )
        ),
        encoding="utf-8",
    )

    total_steps = len(all_batches)
    save_milestones = {}
    if not a.final_checkpoint_only:
        save_milestones = {max(1, total_steps // 3): "33pct", max(1, (2 * total_steps) // 3): "67pct"}
    save_milestones[total_steps] = "100pct"
    print(
        f"R2_H100_INIT clips={len(rows)} epochs={a.epochs} steps={total_steps} "
        f"avg_bs={len(rows)*a.epochs/total_steps:.2f} max_batch_frames={a.max_batch_frames} "
        f"peak_lr={a.peak_lr} min_lr={a.min_lr} warmup={a.warmup_steps} "
        f"augment={augment} augmentation_policy={a.augmentation_policy} "
        f"seed={a.seed} saves={save_milestones} load_s={time.monotonic()-start:.1f}",
        flush=True,
    )

    conditions_cache = {}
    with torch.no_grad():
        for bsz in sorted({len(b) for _, b in all_batches}):
            conditions_cache[bsz] = get_condition_tensors(ci.model_type, lm, batch_size=bsz, cfg_coef=1)

    def lr_for_step(step):
        if step <= a.warmup_steps:
            return a.peak_lr * (step / a.warmup_steps)
        progress = (step - a.warmup_steps) / max(1, total_steps - a.warmup_steps)
        return a.min_lr + 0.5 * (a.peak_lr - a.min_lr) * (1.0 + math.cos(math.pi * progress))

    def save_checkpoint(step, tag, clips_seen, avg_t, avg_a, lr_now, avg_ms):
        t0 = time.monotonic()
        stem = f"ckpt_r2_{tag}_step{step:04d}"
        tmp = a.out / f"{stem}.tmp.safetensors"
        dst = a.out / f"{stem}.safetensors"
        state = {
            k: (
                v.detach().to(device="cpu", dtype=torch.bfloat16).clone().contiguous()
                if v.is_floating_point()
                else v.detach().cpu().clone().contiguous()
            )
            for k, v in lm.state_dict().items()
        }
        save_file(state, str(tmp))
        del state
        scope_audit = verify_frozen_export(a.init_ckpt, tmp, trainable, model_type=ci.model_type) if subset else None
        if subset and tag == "100pct" and not scope_audit["changed_exported_tables"]:
            raise ValueError("No source embedding change survived checkpoint export")
        os.replace(tmp, dst)
        meta = dict(
            init_sha256=inputs["init_sha256"],
            loss_arm=a.loss_arm,
            parameter_scope=a.parameter_scope,
            scope_audit=scope_audit,
            seed=a.seed,
            step=step,
            total_steps=total_steps,
            tag=tag,
            clips_seen=clips_seen,
            lr=lr_now,
            augment=augment,
            augmentation_policy=a.augmentation_policy,
            avg_text_ce_window=avg_t,
            avg_audio_ce_window=avg_a,
            avg_ms_per_step=round(avg_ms, 1),
            elapsed_s=round(time.monotonic() - start, 1),
            peak_vram_gib=round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        )
        (a.out / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if channel_mix:
            (a.out / "augmentation_exposure.json").write_text(
                json.dumps(channel_mix.consumed_exposure(), indent=2), encoding="utf-8",
            )
        print(f"SAVED {dst.name} in {time.monotonic()-t0:.1f}s | {json.dumps(meta)}", flush=True)

    stop_requested = [False]

    def _on_term(signum, frame):
        stop_requested[0] = True
        print(f"SIGNAL {signum} received — saving checkpoint after current step.", flush=True)

    signal.signal(signal.SIGTERM, _on_term)

    clips_seen = 0
    win_t, win_a = deque(maxlen=50), deque(maxlen=50)
    step_ms_win = deque(maxlen=50)
    train_start = time.monotonic()
    log_f = (a.out / "train_log.jsonl").open("a", encoding="utf-8", buffering=1)

    with ThreadPoolExecutor(max_workers=6) as batch_pool, ThreadPoolExecutor(max_workers=16) as io_pool:
        queue = deque()
        next_submit = 0

        def fill_queue():
            nonlocal next_submit
            while len(queue) < a.prefetch and next_submit < total_steps:
                ep, b_rows = all_batches[next_submit]
                queue.append(
                    batch_pool.submit(
                        load_batch_waveforms,
                        b_rows,
                        a.manifest.parent,
                        io_pool,
                        augment=a.augmentation_policy == "round2",
                        seed=a.seed + ep * 100000 + next_submit,
                        norm_target_en=True,
                        channel_augmenter=partial(channel_mix.apply, epoch=ep) if channel_mix else None,
                    )
                )
                next_submit += 1

        fill_queue()
        for step in range(1, total_steps + 1):
            t_step0 = time.monotonic()
            batch = queue.popleft().result()
            io_wait_ms = (time.monotonic() - t_step0) * 1000.0
            fill_queue()

            bsz = len(batch["lengths"])
            lr_now = lr_for_step(step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            text, en, hi, lens_t = encode_batch_codes(batch, mimi, "cuda", zero_token_id=lm.zero_token_id)
            optimizer.zero_grad(set_to_none=True)
            diagnostics = (
                {} if a.stream_metrics_every and (step == 1 or step % a.stream_metrics_every == 0 or step == total_steps)
                else None
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t_loss, a_loss = joint_loss(
                    lm, conditions_cache[bsz], text, en, hi, lengths=lens_t,
                    pad_weight=pad_weight, semantic_weight=semantic_weight, diagnostics=diagnostics,
                )
            (t_loss + a_loss).backward()
            if step == 1 and subset:
                gradients = [name for name, p in trainable.items() if p.grad is not None and p.grad.count_nonzero().item()]
                leaked = [name for name, p in lm.named_parameters() if name not in trainable and p.grad is not None]
                if set(gradients) != set(trainable) or leaked:
                    raise ValueError(f"Unexpected gradients: active={gradients}, frozen={leaked}")
                before = {name: p.detach().cpu() for name, p in trainable.items()}
            norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            if step == 1 and subset:
                changed = [name for name, p in trainable.items() if not torch.equal(before[name], p.detach().cpu())]
                if not changed:
                    raise ValueError("No source embedding received an FP32 update at step 1")
                (a.out / "step1_scope.json").write_text(json.dumps({
                    "nonzero_gradient_tables": gradients, "fp32_updated_tables": changed,
                }, indent=2), encoding="utf-8")
                del before

            step_ms = (time.monotonic() - t_step0) * 1000.0
            if step > 1:
                step_ms_win.append(step_ms)
            avg_ms = (sum(step_ms_win) / len(step_ms_win)) if step_ms_win else step_ms

            t_val = float(t_loss.detach())
            a_val = float(a_loss.detach())
            n_val = float(norm.detach())
            clips_seen += bsz
            if channel_mix:
                channel_mix.record_update(all_batches[step - 1][0], batch["ids"], batch["hi_samples"])
            win_t.append(t_val)
            win_a.append(a_val)

            if step <= 10 or step % 25 == 0 or step == total_steps or diagnostics is not None:
                elapsed_train = max(1e-6, time.monotonic() - train_start)
                cps = clips_seen / elapsed_train
                eta_min = ((total_steps - step) * (avg_ms / 1000.0)) / 60.0
                vram_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
                rec = dict(
                    step=step,
                    total_steps=total_steps,
                    clips=clips_seen,
                    bs=bsz,
                    T=batch["max_frames"],
                    step_ms=round(step_ms, 1),
                    avg_ms=round(avg_ms, 1),
                    io_ms=round(io_wait_ms, 1),
                    clips_per_s=round(cps, 2),
                    eta_min=round(eta_min, 1),
                    text_ce=round(t_val, 4),
                    audio_ce=round(a_val, 4),
                    grad=round(n_val, 2),
                    lr=lr_now,
                    peak_vram_gib=round(vram_gib, 2),
                )
                if diagnostics is not None:
                    rec["stream_metrics"] = diagnostics
                log_f.write(json.dumps(rec) + "\n")
                print(
                    f"step={step}/{total_steps} clips={clips_seen}/{len(rows)*a.epochs} bs={bsz} T={batch['max_frames']} "
                    f"step_ms={step_ms:.0f} avg_ms={avg_ms:.0f} io_ms={io_wait_ms:.0f} clips/s={cps:.2f} eta={eta_min:.1f}m "
                    f"text={t_val:.4f} audio={a_val:.4f} grad={n_val:.2f} lr={lr_now:.2e} vram={vram_gib:.1f}GiB",
                    flush=True,
                )

            if a.scope_smoke:
                save_checkpoint(step, "scope_smoke", clips_seen, t_val, a_val, lr_now, avg_ms)
                log_f.close()
                print("== V10_SCOPE_SMOKE_DONE", flush=True)
                return

            if step in save_milestones:
                avg_t = sum(win_t) / len(win_t)
                avg_a = sum(win_a) / len(win_a)
                save_checkpoint(step, save_milestones[step], clips_seen, round(avg_t, 4), round(avg_a, 4), lr_now, avg_ms)

            if stop_requested[0] and step < total_steps:
                avg_t = sum(win_t) / len(win_t)
                avg_a = sum(win_a) / len(win_a)
                save_checkpoint(step, "interrupted", clips_seen, round(avg_t, 4), round(avg_a, 4), lr_now, avg_ms)
                break

    log_f.close()
    status = "R2_TRAIN_DONE" if clips_seen == len(rows) * a.epochs else "R2_TRAIN_INTERRUPTED"
    print(f"== {status} clips={clips_seen}/{len(rows)*a.epochs} elapsed={time.monotonic()-start:.1f}s", flush=True)
    if status == "R2_TRAIN_INTERRUPTED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
