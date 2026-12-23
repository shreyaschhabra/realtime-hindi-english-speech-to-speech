#!/usr/bin/env bash
set -euo pipefail

arm=${1:?pass plain, pad_half, semantic_5x, or pad_half_semantic_5x}
case "$arm" in
    plain|pad_half|semantic_5x|pad_half_semantic_5x) ;;
    *) echo "Unknown loss arm: $arm" >&2; exit 2 ;;
esac
root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
PYTHON=${PYTHON:-python}
: "${PACK:?absolute path to the staged input pack}"
: "${RUNS:?absolute output root on approved scratch}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261202
export CUBLAS_WORKSPACE_CONFIG=:4096:8

"$PYTHON" - <<'PY'
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Request exactly one CUDA device through the scheduler")
gpu = torch.cuda.get_device_properties(0)
free, _ = torch.cuda.mem_get_info()
if "A100" not in gpu.name or gpu.total_memory < 75 * 1024**3 or free < 75 * 1024**3:
    raise SystemExit(f"Need an allocated 80 GB A100 with at least 75 GiB free. Found {gpu.name}, {free / 1024**3:.1f} GiB free")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA BF16 is required")
print(gpu.name, "torch", torch.__version__, "CUDA runtime", torch.version.cuda)
PY

receipt="$PACK/staged_train"
common=(--manifest "$receipt/manifest.jsonl" --manifest-sha256 "$(cat "$receipt/manifest.sha256")" --augmentation-policy round2
    --train-ids "$receipt/train.ids" --exclude-ids "$PACK/dev401.ids" --exclude-ids "$PACK/core_val.ids")
"$PYTHON" "$root/training/h100_train_r2.py" "${common[@]}" --preflight-only

mkdir -p "$RUNS"
out="$RUNS/$arm"
"$PYTHON" -u "$root/training/h100_train_r2.py" "${common[@]}" \
    --init-ckpt "$PACK/sft75.safetensors" \
    --init-sha256 641fb249bf5bdfccc4507d8725f445884a6ac7229a56202fb3f0ab510337cf27 \
    --upstream "$PACK/upstream" --out "$out" --loss-arm "$arm" --final-checkpoint-only \
    --epochs 1 --seed 20261202 --peak-lr 1.5e-6 --min-lr 2e-7 --warmup-steps 40 \
    --max-batch-frames 3840 --max-batch-size 12

"$PYTHON" - "$PACK" "$out" <<'PY'
import json
from pathlib import Path
import sys

pack, out = map(Path, sys.argv[1:])
expected = json.loads((pack / "historical_batch_order.json").read_text())["batches"]
actual = json.loads((out / "batch_order.json").read_text())["batches"]
if len(actual) != 1001 or actual != expected:
    raise SystemExit("Batch order differs from the historical control")
if not (out / "ckpt_r2_100pct_step1001.safetensors").is_file():
    raise SystemExit("Missing final checkpoint")
print("Verified 1,001 historical batches and final checkpoint")
PY
