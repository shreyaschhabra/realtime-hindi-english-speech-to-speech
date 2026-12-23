# Hibiki SFT control and loss experiments

## Train-time channel augmentation

The trainer defaults to `channel_aug_v3_1_sft`, the conservative SFT mix.
It uses the original locked `tools/channel_aug` transforms and a separate
training distribution. The CPU loader applies one draw from the matching mix to
each 24 kHz Hindi waveform before batching and Mimi encoding. Clean draws
return the original samples. Augmented waveforms live in memory and keep
the source sample count. English target timing, text IDs, and the existing
English peak attenuation follow the usual path.

| Hindi source | Untouched | Matched narrowband medium | G.711 mild | Wideband noise mild |
| --- | ---: | ---: | ---: | ---: |
| Synthetic | 70% | 12% | 8% | 10% |
| Verified wideband real | 85% | 5% | 4% | 6% |
| Native phone, narrowband, or unverified real | 100% | 0% | 0% | 0% |

For a mixed roster, label every clip with `source.corpus` or an explicit
`corpus_class` of `synthetic` or `real`. Older Round-2 rows store a string
such as `round2_new` in `source`. Join those rows by exact clip ID using
`--augmentation-source-manifest` once per Part A metadata JSONL. An approved
JSONL with `id` and `corpus_class` also works. A mixed-source clip that spans
both corpus classes needs an explicit label.

```bash
export CHAN_FFMPEG=/path/to/ffmpeg-with-amr-nb
python training/h100_train_r2.py \
  --manifest "$SFT_MANIFEST" --manifest-sha256 "$SFT_MANIFEST_SHA256" \
  --train-ids "$SFT_APPROVED_IDS" --exclude-ids "$SFT_HELDOUT_IDS" \
  --augmentation-source-manifest "$PART_A_SOURCE_MANIFEST" \
  --augmentation-wideband-ids "$VERIFIED_WIDEBAND_IDS" --preflight-only
```

Use the same metadata arguments for the training launch. A launch checks
the pipeline lock and probes the codecs used by the planned mix before
loading the GPU model. The first epoch uses the ZIP's seed `20261203`.
Following epochs increment that seed once, keeping assignments independent
of workers and batch order. `run_config.json` records the policy, lock and
metadata hashes, FFmpeg path/hash, and planned per-epoch clip counts by cell.
Completed epochs consume that plan.

Use `--augmentation-clean-ids` with one clip ID per line to keep selected
inputs clean, such as verified native-phone or already narrowband clips.
Their training rows remain eligible. The run receipt captures the ID file
hash and matched clip count. The wideband ID list is optional. Without it
the conservative mix leaves real clips untouched, because a corpus label
or a stored 24 kHz sample rate does not establish native bandwidth. The
trainer writes `augmentation_exposure.json` at checkpoints with consumed
clip counts and source seconds by epoch, group and cell.

Use `--augmentation-policy off` for an augmentation-disabled comparison.
Use `--augmentation-policy channel_aug_v3_1` to reproduce the original locked
stress-mix probabilities on the fly. That policy uses the original 20%
synthetic and 30% real untouched probabilities before explicit clean overrides.
Use `--augmentation-policy round2` for the older training policy. The
historical V05/V06 A100 launcher expressly selects `round2` to reproduce
that experiment. The evaluation CLI in `tools/channel_aug/augment.py`
continues to build disk-based stress sets from the same locked components.

The [A100 handoff](a100/README.md) describes staging, training, decoding, and scoring V05/V06.

This entry point carries forward Ajitesh’s H100 Round-2 trainer. It uses
the supplied base or continuation checkpoint, frozen Mimi, the original
33-stream layout, a padded-frame budget, FP32 trainable weights and BF16
autocast. The default `plain` arm is the historical text plus audio loss.

## Check the training inputs

Build the approved ID list from the actual Part A revision after checking
speaker, source-recording, interval, content and audio-hash exclusions.
Supply a held-out ID list for each evaluation set. The command checks exact ID
membership, unique rows, manifest hash, text EOS, frame limits and scheduled
word times. It records the split-list hashes. This check complements the
source-level audit and the required TTS and word-alignment provenance records.

```bash
python training/h100_train_r2.py \
  --manifest "$SFT_MANIFEST" --manifest-sha256 "$SFT_MANIFEST_SHA256" \
  --train-ids "$SFT_APPROVED_IDS" --exclude-ids "$SFT_HELDOUT_IDS" \
  --augmentation-source-manifest "$PART_A_SOURCE_MANIFEST" \
  --preflight-only
```

## Compare a single loss change

Use the same initialization, data SHA, seed, batch plan and checkpoint
selection rule for the control and the comparison. Use a new output
directory for each run. The node environment used Moshi 0.2.13, PyTorch
2.9.1, sphn 0.2.1 and bitsandbytes 0.49.2. Set the environment and stage the
local weights before running on the scheduled GPU.

```bash
python training/h100_train_r2.py \
  --manifest "$SFT_MANIFEST" --manifest-sha256 "$SFT_MANIFEST_SHA256" \
  --train-ids "$SFT_APPROVED_IDS" --exclude-ids "$SFT_HELDOUT_IDS" \
  --init-ckpt "$SFT_BASE_CKPT" --init-sha256 "$SFT_BASE_SHA256" \
  --upstream "$SFT_UPSTREAM_DIR" --out "$SFT_NEW_RUN_DIR" \
  --loss-arm plain --augmentation-policy round2
```

| Arm | Difference from the control |
| --- | --- |
| `pad_half` | Weight text PAD 3 at 0.5 with the same valid-token denominator. Keep EPAD 0, EOS 2 and lexical gradients at full weight. |
| `semantic_5x` | Weight English CB0 at 5 relative to each acoustic book and divide by the sum of the valid token weights. |
| `pad_half_semantic_5x` | Apply both weight changes from the same starting checkpoint. Compare with the single-change arms to assess the interaction. |

The 5× multiplier is a moderate experimental choice. The run logs text CE and
accuracy by PAD, EPAD, EOS and lexical token and audio CE and accuracy by
codebook. Evaluate on free-running audio with the same decoder, language
fidelity, spoken-number accuracy, final-word retention, latency and
naturalness. A lower teacher-forced loss alone cannot select a checkpoint.
The current checkpoints are weight exports and include their run receipt.
Use `--final-checkpoint-only` when a fixed final step is the only checkpoint under comparison.
Exact optimizer-state resume is still open.

## Local checks

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/training/test_sft.py
```
