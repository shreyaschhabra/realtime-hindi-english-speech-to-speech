# Capture decode, retention control and step scoring

New files only. No existing file is edited, so the training and quality gates keep
their meaning. Run from a checkout of branch `shreyas/mnd-quality`; keep training
in the frozen `ebb4090` checkout (the extra `.py` files here would make the
training gate and resume refuse).

Status: CPU tests only (authored fixtures and a random tiny Moshi model). Nothing
below has been run with the real checkpoint on a GPU.

## 1. Retention positive control (CPU, once)

```sh
python -m tools.mnd_sft.positive_control --saved FINISH_SIGNAL_DIR \
  --references REF_LUNA REF_GROK --split $ROOT/splits/split_v1.tsv --output receipt.json
```

`FINISH_SIGNAL_DIR` holds `{default_s1,pad2_greedy}_marker_{on,off}.json`.
It runs C1-C3 of retention-v1 and also requires the cut-last-sentence damage to
fail the gate's own checks (`retention_mean`, `retention_net_tail`). The receipt
records the hashes of `retention.py`, `quality.py`, `positive_control.py`, the
references and the split; changing any of them needs a new receipt.

## 2. Capture decode (GPU)

```sh
python -m tools.mnd_sft.decode_capture --root $ROOT --gate GATE --training-source FROZEN_SOURCE \
  --training-ids PILOT_IDS --ids DEV_REAL_401 --references REF_LUNA REF_GROK \
  --adapter ADAPTER --control-receipt receipt.json --claim-gib GIB --out NEW_DIR \
  [--limit 5] [--execute]
```

- Without `--execute`: CPU preflight only.
- `--limit 5`: smoke, with the zero-adapter parity check; no quality verdict. Use a
  different `--out` for the full run.
- The same command resumes an interrupted run; finished clips are verified by hash
  and kept. Any change of inputs or code is refused.
- Needs the whole card (same `wait_for_card` rule as `decode_quality`).
- Per clip and arm: `rows/ID.json`, `wav/ID.wav`, `codes/ID.pt`. Audio at the
  upper bound is about 1 MB per clip per arm (estimate).
- `result.json` carries the same `quality_screen` as `decode_quality`.

Clocks. `raw_text_tokens` is indexed by input step including warmup.
`content_frames` and `eos_output_frame` are on the output clock; the run stops if
output frame j does not carry raw token j. Output frame j is returned at input step
`j + first_output_input_step`. The wav starts at output frame 0, so a token's
position in the file is `j / 12.5` s. The older metric
`*_minus_input_end_s` uses `(j - warm - text_delay) / 12.5 - input_seconds`, which
is `(warm + text_delay) / 12.5` s earlier than the file position. An audible-timeline
latency scorer must choose and state one.

The wav is cut at the end token's frame; `codes/` keeps every frame.

## 3. Step scoring (GPU, no decoding)

```sh
python -m tools.mnd_sft.nll_checkpoints --root $ROOT --gate GATE --training-source FROZEN_SOURCE \
  --ids EVAL_814 --targets EVAL_TARGETS --training-ids PILOT_IDS \
  --matched PILOT/matched EXT/matched --shuffled PILOT/shuffled EXT/shuffled \
  --claim-gib GIB --out NEW_DIR [--execute]
```

Steps 100..700 by default, each found exactly once across the folders. Reports
every step, matched minus base and matched minus shuffled with grouped bootstrap,
and the lowest matched non-PAD NLL (tie: earliest). Sanity check against the pilot:
base 5.781, matched step 100 3.453, shuffled step 100 3.793.
