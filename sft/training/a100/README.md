# SFT75 V05 and V06 on PARAM A100

Continue the exact SFT75 checkpoint for one Round-2 epoch. Judge V05, V06,
and the combined checkpoint against both a fresh plain continuation and the
existing SFT_FULL checkpoint. The plain continuation controls for A100 and
software effects. Both controls are decoded with the candidates on A100.

| Arm | Text PAD weight | English audio CB0 weight |
| --- | ---: | ---: |
| `plain` | 1 | 1 |
| `pad_half` (V05) | 0.5 | 1 |
| `semantic_5x` (V06) | 1 | 5 |
| `pad_half_semantic_5x` | 0.5 | 5 |

V05 reweights real text PAD frames with the same valid-token denominator.
V06 gives CB0 five times the weight of each of the 15 other English codec
books and divides by the sum of valid weights. V05 and V06 were absent from
SFT_FULL. CPU tests validate the implementation. Mayookh's earlier three-step
PAD run established short-run feasibility. Quality remains to be measured.

## Stage the input pack

Use team-approved storage and access. Keep weights, audio, data manifests,
and credentials off GitHub. The original input files are on the team GCP node.
Set `B=/workspace/team` and
`P=$B/ajitesh_hibiki_sft_20261201` there.

| Pack path | Team source |
| --- | --- |
| `sft75.safetensors` | `$P/ckpt_best/model.safetensors`, step 1595 |
| `sftfull.safetensors` | `$P/checkpoints_r2_v1/SFT_FULL.safetensors`, historical step 1001 |
| `round2.original.jsonl` | `$P/scheduled_round2_v1/joint_train_r2_with_replay.jsonl` |
| `historical_batch_order.json` | `$P/checkpoints_r2_v1/batch_order.json` |
| `upstream/` | Actual files from `$B/mnd/ckpt/_upstream`, including `mimi.safetensors`, `tokenizer.model`, `config.json` |
| `dev401.ids` | `$B/mnd_shreyas/qual/devreal401.txt` |
| `core_val.ids` | `~/mnd_mayookh/pbeval/core_val_strat_v2.ids` |
| `core_val.jsonl` | `~/mnd_mayookh/pbeval/eval_core_val_v2.jsonl`, 1,066 rows |
| `core_audio/` | Audio referenced by `core_val.jsonl`, under `$B/mnd_mayookh/pbeval` or the approved PARAM PB-Eval input mirror |

SHA-256 pins for those inputs are below. Dereference file symlinks during
transfer so they resolve on PARAM. Verify bytes on both ends of the transfer.

```text
641fb249bf5bdfccc4507d8725f445884a6ac7229a56202fb3f0ab510337cf27  sft75.safetensors
9b122d9a9ae948802ccc1e062a7b7d5ff2be96e7a465f39a259c98b5f3ae2373  sftfull.safetensors
1e70d88b9282e1679a978fd8e57a724b9fecd68c43544323fecd359330bd06cb  round2.original.jsonl
87d86e7857e8eb876029d0d05108a7514828dedb1f857ed305eaa65c88603d7b  historical_batch_order.json
09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50  upstream/mimi.safetensors
c22110fb855aa049e17346ea2e88355bdd664f06cbfd09948380ab5e85b39697  upstream/tokenizer.model
a99f354a6131034b688fc9f91c889dc10e7eeff96ce65e94447be33d1be325a5  upstream/config.json
135b713db423beca62aae0daa4f0e65f64646f610213aaa55641b3279d263880  dev401.ids
54667bc1b2a06e63cca5f32c9ec56387e6367f4d63489b1010a790bd4d97ea92  core_val.ids
866a2f3aed5a2e90c5f3a256cd04ea3e94670f9f67789cba5bffa198881dce93  core_val.jsonl
```

Generate the restricted WAV/FLAC transfer list on GCP or in a metadata-only
copy of the pack. Copy the listed files from `SOURCE_ROOT/` to `PACK/audio_tree/`
while preserving relative paths. For example, feed `audio.files` to
`rsync -aL --files-from=audio.files` across the approved team transfer route.
Include both the Hindi recordings and the scheduled English audio. The roster
has 6,214 new targets and 1,554 replay targets.

```bash
export SOURCE_ROOT=/workspace/team
export PACK=/absolute/path/to/pack
stage_args=(--manifest "$PACK/round2.original.jsonl" \
  --historical-batches "$PACK/historical_batch_order.json" --source-root "$SOURCE_ROOT")
python training/a100/stage.py "${stage_args[@]}" --list-audio > audio.files
# After the transfer, on PARAM:
python training/a100/stage.py "${stage_args[@]}" \
  --audio-root "$PACK/audio_tree" --out "$PACK/staged_train"
```

The staging script verifies the original SHA-256 hashes, changes only
`Hindi_audio` and `scheduled_audio` paths, and records the derived hash. The
historical train IDs come from the pinned batch receipt. This is an archived
Round-2 comparison with the same SFT75 ancestry. A release claim requires the
separate final Part A roster audit. `dev401` previously had zero exact ID or
historical group overlap with SFT75 plus Round-2 exposure. For PB-Eval also
check recording, speaker, content, and channel-copy lineage before treating it
as a held-out result. Preserve unverified or failed checks with the scores.

## Environment and training

Use an exclusively allocated 80 GB A100 via PARAM's scheduler. Record job ID,
GPU, driver, CUDA, branch commit, input hashes and `pip freeze`. Confirm the
selected PyTorch wheel can run CUDA BF16 on the allocated node. The GCP CPU
validation reference was Python 3.12.16, Torch 2.9.1, NumPy 2.2.6, SciPy 1.18.1,
Moshi 0.2.13, sphn 0.2.1, bitsandbytes 0.49.2, safetensors 0.7.0,
sentencepiece 0.2.3 and pytest 9.2.0. Use the same compatible PARAM stack for
every arm. Stage the venv and models before entering an offline compute node.
Budget at least 60 GB of free scratch for final checkpoints, outputs and logs,
in addition to the input pack and scorer-model caches.

```bash
export PYTHON=/absolute/path/to/moshi-venv/bin/python
export RUNS=/absolute/path/to/training-outputs
CUDA_VISIBLE_DEVICES="" "$PYTHON" -m pytest -q tests/training/test_sft.py
# Inside the scheduled A100 allocation, one arm at a time per GPU:
bash training/a100/train.sh plain
bash training/a100/train.sh pad_half_semantic_5x
bash training/a100/train.sh pad_half
bash training/a100/train.sh semantic_5x
```

Keep one epoch, 1,001 steps, seed `20261202`, padded batch limits 3,840 frames
and 12 clips, 40 warmup steps and LR `1.5e-6 → 2e-7`. Freeze Mimi and train all
Hibiki parameters with AdamW8bit, FP32 trainable weights and BF16 autocast. Use
the same duration-preserving Hindi-only augmentation at training time and the
same English peak normalization for all arms. Treat step 1 as the VRAM check.
Any batch-budget change requires re-running all four arms with that budget,
recording the new batch plan, and relabeling the comparison. Save only final
checkpoints. For a failed arm start again from SFT75 in a fresh output path.

## Decode and score

Use the same Hibiki decoder stack for all five arms. The pinned
`pb_decode.py` is under `$B/pbeval_runs/` on GCP, SHA-256
`22387e59f1b54078162691010ca4d98776838fe1083fb603c63f0c1d9c3278aa`.
Use its matching `tools/mnd_sft` package from `$B/mnd_shreyas/qual/code`, or
use the matching team PARAM copy if staged. `decode.sh` disables Torch
compilation on PARAM, where compiler headers may be unavailable. The frozen
decoder uses greedy generation, batch size 32, PAD penalty 2, a 10 s tail
and seed 5709. Decode the complete prefiltered manifest so IDs with spaces
are preserved. Re-decode historical SFT_FULL on A100, and use the saved H100
outputs only for a separately labeled cross-device check.

```bash
export PB_DECODE=/absolute/path/to/pb_decode.py
export QUAL_CODE=/absolute/path/to/matching/qual/code
export EVAL_MANIFEST="$PACK/core_val.jsonl" EVAL_IDS="$PACK/core_val.ids"
export EVAL_AUDIO_ROOT="$PACK/core_audio"
export DECODE_OUT=/absolute/path/to/core_val-decoded
for arm in sftfull plain pad_half_semantic_5x pad_half semantic_5x; do
  bash training/a100/decode.sh "$arm"
done
```

Score using the staged PARAM PB-Eval scorer described in issue #11. Its
`run.sh` supplies the scorer environment, Whisper large-v3, MMS forced
alignment, SpeechMOS UTMOS, COMET, the Gemma 31B judge and team intent judge.
Use one dedicated GPU for the judge with `--kv-cache-dtype auto` in its A100
vLLM config. Record scorer/model revisions and the frozen evaluation spec
v1.1 SHA-256 `a43e1d92363930152389189d63519440b1d91c897ab814aabaaeb0eaf9ef5e1e`.

```bash
PBEVAL_ROOT=/workspace/home/partb-evalset
for arm in sftfull plain pad_half_semantic_5x pad_half semantic_5x; do
  bash "$PBEVAL_ROOT/scorer/run.sh" "$PBEVAL_ROOT/scorer/pbscore.py" \
    --runs "$DECODE_OUT" --tags "$arm" --set "$EVAL_MANIFEST" \
    --out "$DECODE_OUT/scored/$arm" --gpu 0 --judge-gpu 0 \
    --stages features,comet,judge,report
done
```

For the dev401 diagnostic, prefilter `$B/mnd_shreyas/root_base/data200/manifest.jsonl`
by the exact `dev401.ids` list and stage the referenced audio under a matching
root. Set `EVAL_MANIFEST`, `EVAL_IDS`, `EVAL_AUDIO_ROOT`, and `DECODE_OUT` to
that separate panel and repeat the same decoder commands. Use the team's
`$B/study_ui/hf_asr.py` Fourier-2B recipe and `$B/mnd_shreyas/audiogate`
digit extraction, using Hindi references from
`$P/eval_r2_dev401/manifest.json`, for the frozen 48-clip digit diagnostic.
Pin `oruk/oruk-fourier-2b` revision `8c2a8871f1304aa2f634da4fb95e24438c4945b9`
for every arm. Historical SFT_FULL scored 41/48 text and 38/48 audio on that
diagnostic. Use this as a sanity check and pair candidates against the
same-device, same-ASR baseline measured here.

## Required report

- Compare each change to both A100 plain and historical SFT_FULL decoded on
  A100. Include counts and paired 95% intervals, clustered by the original
  session for channel copies, plus counts by corpus/channel and duration.
- V05 primary outcomes are p90 audible end offset, no-EOS or forced finishes,
  empty output and final-word retention. Check heard intent/entities for
  damage from premature starts or cuts. Label audio and text latency separately.
- V06 primary outcomes are spoken digit/name exactness, text–audio mismatches
  and entity errors. Report UTMOS and do a blinded listen on flagged wins and
  regressions. Track per-codebook CE as a diagnostic.
- Retain missing/failed outputs in failure denominators. Report unavailable
  verdicts separately. State the sample sizes, the CI, and whether it supports
  a gain or is inconclusive. Report GPU and job ID, code/model hashes, exact
  commands, input receipts, final checkpoint hashes, and paths to the
  per-clip decode, ASR, judgments, and aggregate report in the issue.
