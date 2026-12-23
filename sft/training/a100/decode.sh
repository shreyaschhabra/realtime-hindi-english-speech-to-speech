#!/usr/bin/env bash
set -euo pipefail

arm=${1:?pass sft75, sftfull, or a trained arm}
case "$arm" in
    sft75|sftfull|plain|pad_half|semantic_5x|pad_half_semantic_5x|hindi_input_embeddings) ;;
    *) echo "Unknown arm: $arm" >&2; exit 2 ;;
esac
: "${PACK:?staged input pack}"
: "${RUNS:?training output root}"
: "${DECODE_OUT:?output root for this benchmark}"
: "${EVAL_MANIFEST:?prefiltered decoder and scorer JSONL}"
: "${EVAL_IDS:?expected ID list, whole ID on each line}"
: "${EVAL_AUDIO_ROOT:?source audio root}"
: "${QUAL_CODE:?root containing tools/mnd_sft from the matching decoder checkout}"
: "${PB_DECODE:?absolute path to the pinned pb_decode.py}"
PYTHON=${PYTHON:-python}
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NO_TORCH_COMPILE=1 TORCHDYNAMO_DISABLE=1

expect=22387e59f1b54078162691010ca4d98776838fe1083fb603c63f0c1d9c3278aa
printf '%s  %s\n' "$expect" "$PB_DECODE" | sha256sum -c
if [[ "$arm" == sft75 ]]; then
    model="$PACK/sft75.safetensors"
    printf '%s  %s\n' 641fb249bf5bdfccc4507d8725f445884a6ac7229a56202fb3f0ab510337cf27 "$model" | sha256sum -c
elif [[ "$arm" == sftfull ]]; then
    model="$PACK/sftfull.safetensors"
    printf '%s  %s\n' 9b122d9a9ae948802ccc1e062a7b7d5ff2be96e7a465f39a259c98b5f3ae2373 "$model" | sha256sum -c
else
    step=${CHECKPOINT_STEP:-1001}
    [[ "$step" =~ ^[0-9]{4,}$ ]]
    model="$RUNS/$arm/ckpt_r2_100pct_step$step.safetensors"
fi
test -s "$model"
out="$DECODE_OUT/$arm"
mkdir -p "$DECODE_OUT"
mkdir "$out" "$out/root" "$out/root/ckpt"
ln -s "$model" "$out/root/ckpt/model.safetensors"
ln -s "$PACK/upstream" "$out/root/ckpt/_upstream"

cd "$QUAL_CODE"
decode=("$PYTHON" "$PB_DECODE" --root "$out/root" --manifest "$EVAL_MANIFEST" --audio-root "$EVAL_AUDIO_ROOT"
    --out "$out" --tag "$arm" --batch 32 --greedy --pad-penalty 2 --seed 5709)
"${decode[@]}"
"${decode[@]}" --merge
"$PYTHON" - "$out" "$arm" "$EVAL_IDS" <<'PY'
import json
from pathlib import Path
import sys

out, arm, ids = sys.argv[1:]
folder = Path(out)
with (folder / f"results_{arm}.jsonl").open() as stream:
    actual = [json.loads(line)["id"] for line in stream if line.strip()]
expected = Path(ids).read_text().splitlines()
if not expected or len(actual) != len(expected) or set(actual) != set(expected) or len(set(actual)) != len(actual):
    raise SystemExit("Decode IDs do not exactly match the frozen evaluation roster")
missing = [i for i in actual if not (folder / f"wav_{arm}" / f"{i}.wav").is_file()]
if missing:
    print(f"Decoded {len(actual)} IDs. Missing WAVs for {len(missing)} IDs. Keep them in the failure denominator.")
    (folder / "missing_wav.ids").write_text("\n".join(missing) + "\n")
else:
    print(f"Decoded all {len(actual)} IDs with audio coverage")
PY
ln -s "results_$arm.jsonl" "$out/results.jsonl"
ln -s "wav_$arm" "$out/wav"
