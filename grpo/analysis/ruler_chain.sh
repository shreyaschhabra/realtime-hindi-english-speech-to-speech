#!/bin/bash
# shreyas-claude: base and SFT75 on the SAME ruler as dev401 SFT_FULL / +GRPO120 (pb_decode B32 greedy PAD -2,
# 10 s tail, same audio metrics, same entity + intent judges). Closes ranked item Q1 and the report's before/after table.
set -u
T=/workspace/team; R=$T/pbeval_runs; G=$T/grpo_metrics; N=$T/mnd_shreyas/report_ruler; H=/workspace/home
Q=$T/mnd_shreyas/qual/code; BASE=$T/mnd_shreyas/root_base; S75=$T/mnd_shreyas/root_sft75
MPY=$T/mnd/venv/bin/python; GPY=$G/venv/bin/python; REF=$T/mnd/baseline_score_v3/references
IDS=$T/mnd_shreyas/qual/devreal401.txt; DM=$BASE/data200/manifest.jsonl; D=$N/dev401
export HUB_AGENT=shreyas-claude PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export XDG_CACHE_HOME=$N/cache VLLM_CACHE_ROOT=$N/cache/vllm TMPDIR=$N/tmp
mkdir -p $D/logs $XDG_CACHE_HOME $TMPDIR
hub(){ python3 $H/agents_hub/hub.py "$@"; }
say(){ echo "$(date -u +%T) $*"; }
live_claims(){  # claims by others whose 'until' is still in the future (hub never expires claims)
  hub gpu 2>/dev/null | sed -n '/active claims:/,/queue (first/p' | grep -E 'GB +until' | grep -E '\(in [0-9.]+[a-z]\)' | grep -v -c 'shreyas-claude'
}
q8_running(){ ps -u "$(id -u)" -o args= | grep -c '^bash q8_n5.sh'; }
loop_chain(){ ps -u "$(id -u)" -o args= | grep -c 'checkpoints_r2_loop1224/chain.sh'; }
if [ "${1:-}" = check ]; then say "live_claims=$(live_claims) q8=$(q8_running) loop_chain=$(loop_chain) mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; exit 0; fi

ok=0
while :; do
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$mem" -lt 3000 ] && [ "$(live_claims)" -eq 0 ] && [ "$(q8_running)" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi
  # Ajitesh's loop1224 is ahead in the hub queue: give it 15 free minutes to claim before going
  if [ "$ok" -ge 3 ] && { [ "$(loop_chain)" -eq 0 ] || [ "$ok" -ge 15 ]; }; then break; fi
  sleep 60
done
use=$(du -s -BG $T 2>/dev/null | cut -f1 | tr -d G); say "team folder ${use} GB"
[ "${use:-999}" -lt 485 ] || { say DISK_TOO_FULL; exit 1; }
hub gpu update --start --pid $$ --until 60m || hub gpu claim --mem 76 --until 60m --pid $$ "report ruler: base+SFT75 dev401 decode, audio metrics, entity+intent judges" || { say CLAIM_FAILED; exit 1; }
trap 'hub gpu release >/dev/null 2>&1' EXIT
say CLAIMED

# G1 gate first (short): live server engine with its defaults vs batch-1 decoder, final candidate, 16 clips
LORA=$T/ajitesh_hibiki_sft_20261201/grpo_full_v2/lora_step120.pt; SFTF=$T/mnd_shreyas/root_sftfull; PD=$N/parity
mkdir -p $PD; head -16 $IDS > $PD/ids16.txt; cd $Q
timeout 1500 $MPY $R/pb_decode.py --root $SFTF --manifest $DM --audio-root $BASE/data200 --ids $PD/ids16.txt --out $PD --tag b1 \
  --batch 1 --greedy --pad-penalty 2 --lora $LORA > $PD/b1.log 2>&1
$MPY $R/pb_decode.py --root $SFTF --manifest $DM --audio-root $BASE/data200 --ids $PD/ids16.txt --out $PD --tag b1 --merge > /dev/null
say "parity reference rows $(wc -l < $PD/results_b1.jsonl)"
timeout 1500 $MPY $N/service/parity_ruler.py --root $SFTF --ref $PD/results_b1.jsonl --data-manifest $DM --audio-root $BASE/data200 \
  --lora $LORA --out $PD/parity.json > $PD/parity.log 2>&1 || say PARITY_RUN_FAILED
say "$(grep PARITY_DONE $PD/parity.log || tail -2 $PD/parity.log)"

for A in base:$BASE sft75:$S75; do
  IFS=: read -r ARM ROOT <<<"$A"
  cd $Q
  for k in 0 1 2 3; do
    timeout 3000 $MPY $R/pb_decode.py --root $ROOT --manifest $DM --audio-root $BASE/data200 --ids $IDS --out $D --tag $ARM \
      --batch 32 --greedy --pad-penalty 2 --shard $k/4 > $D/logs/dec_${ARM}_$k.log 2>&1 &
  done; wait
  n=$($MPY $R/pb_decode.py --root $ROOT --manifest $DM --audio-root $BASE/data200 --ids $IDS --out $D --tag $ARM --merge | grep -oE "^[0-9]+")
  say "decoded $ARM: $n of 401"
  [ "$n" = 401 ] || { say DECODE_FAILED $ARM; tail -3 $D/logs/dec_${ARM}_0.log; exit 1; }
done

cd $G/code
$GPY -m grpo_metrics.convert_eval --tokenizer $BASE/ckpt/_upstream/tokenizer.model --data-manifest $DM --audio-root $BASE/data200 \
  --refs $REF/refs_gpt-6-luna.jsonl --step-offset 2 --arm base=$D/results_base.jsonl:$D/wav_base --arm sft75=$D/results_sft75.jsonl:$D/wav_sft75 \
  --out $D/manifest.jsonl || { say CONVERT_FAILED; exit 1; }
say "manifest rows $(wc -l < $D/manifest.jsonl)"
for k in 0 1 2 3; do
  TORCH_HOME=$G/models/torch_home timeout 5000 $GPY -m grpo_metrics.run_engine audio --manifest $D/manifest.jsonl --out $D \
    --models-dir $G/models --device cuda --threads 4 --shard $k/4 > $D/logs/audio_$k.log 2>&1 &
done; wait
say "audio rows $(cat $D/audio.shard*of4.jsonl 2>/dev/null | wc -l)"

# digit clips through the same eval-only ASR (Fourier-2B) as the SFT_FULL / GRPO transcripts
HF_HOME=$T/study_ui/hf timeout 1800 $T/study_ui/venv_tf/bin/python $N/fourier_run.py > $D/logs/fourier.log 2>&1 || say FOURIER_FAILED
say "$(grep -c . $N/fourier_digits.jsonl 2>/dev/null) fourier rows"
$MPY -I $N/fourier_digits.py > $N/fourier_digits.txt 2>&1

$GPY -I $R/split_parts.py $D/manifest.jsonl 2500
for P in $D/part*/; do
  P=${P%/}
  $GPY -m grpo_metrics.run_engine judge-inputs --manifest $P/manifest.jsonl --out $P --entity-template $T/entity_bakeoff/tj_private/r11a_full/judges/ent_r11a5k
  ENT_TIMEOUT=3000 TR_TIMEOUT=3000 INT_TIMEOUT=1500 bash grpo_metrics/run_judges.sh $G/judges_node.env $P entity,intent
done
$GPY -I $R/join_parts.py $D
hub gpu release --note "shreyas-claude: report-ruler run finished (base + SFT75 dev401), card is yours" ; trap - EXIT
$GPY -m grpo_metrics.run_engine merge --manifest $D/manifest.jsonl --out $D --entity $D/judge_entity.jsonl --intent $D/judge_intent.csv | cut -c1-300
rm -rf $N/cache $N/tmp
say "judge rows entity=$(wc -l < $D/judge_entity.jsonl) intent=$(wc -l < $D/judge_intent.csv)"
say RULER_CHAIN_DONE
