#!/bin/bash
# P0 in one command for a decoded checkpoint: ASR of its WAVs (GPU if free, else CPU), then the report against the baseline.
# usage: p0_run.sh TAG EVAL_OUT_DIR [BASE_TAG=base]      (EVAL_OUT_DIR holds results_TAG.jsonl and wav_TAG/ from eval_ckpt)
set -e
B=/workspace/team; TAG=$1; OUT=$2; BASE=${3:-base}
P0=$B/mnd_shreyas/p0; N=$B/mnd/venv/lib/python3.12/site-packages/nvidia
export LD_LIBRARY_PATH=$N/cublas/lib:$N/cudnn/lib:$N/cuda_runtime/lib:$N/cufft/lib:$LD_LIBRARY_PATH
DEV=${P0_DEVICE:-cuda}
[ -f $P0/asr_$TAG.jsonl ] || $B/mnd/venv_asr/bin/python $P0/p0_asr.py $TAG $OUT/wav_$TAG $P0/asr_$TAG.jsonl $DEV
cd $B/mnd_shreyas/qual/code
$B/mnd/venv/bin/python -m tools.mnd_sft.p0_report --arms $BASE=$P0/asr_$BASE.jsonl $TAG=$P0/asr_$TAG.jsonl --rows $BASE=$B/mnd_shreyas/evalpar/results_$BASE.jsonl $TAG=$OUT/results_$TAG.jsonl \
  --ids $B/mnd_shreyas/qual/devreal401.txt --manifest $B/mnd/data200/manifest.jsonl --split $B/mnd/baseline_score_v3/split.tsv \
  --refs $B/mnd/baseline_score_v3/references/refs_gpt-6-luna.jsonl $B/mnd/baseline_score_v3/references/refs_grok-4.7.jsonl --out $P0/report_$TAG.json
