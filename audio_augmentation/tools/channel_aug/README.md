# channel_aug: acoustic and channel realism stress sets

Purpose: take clean clips (our synthetic Hindi audio, IndicVoices, any Part A clip), write the same clips through realistic degradations, and
use the result to judge a checkpoint (the base model, SFT-1/75/FULL, SFT-2, a GRPO adapter) where it should fail, so we can see what to fix.
Research behind every choice: `pipeline/CHANNEL_REALISM_RESEARCH.md` (PartB_Model_Driven, branch pipeline/submission-v1).

## LOCKED (channel-aug-v3, 3 Dec 2026)
Default mode = `mix`: ONE set, every clip is assigned one cell with the locked probabilities (`profiles.MIX`, two tables). Untouched share: **20% for synthetic clips** (clean TTS gets the most realism), **30% for IndicVoices and every other real corpus**.
| cell | synthetic | IndicVoices / real |
|---|---|---|
| untouched | 20% | 30% |
| nb_matched medium | 14% | 15% |
| pstn_g711 mild / severe | 12% / 4% | 11% / 3% |
| mobile_amr medium / severe | 10% / 4% | 9% / 3% |
| noisy_wideband mild / medium (10 dB) / severe | 12% / 6% / 2% | 12% / 6% / 2% |
| noisy_phone medium | 8% | not used |
| reverb_farfield medium | 8% | 9% |
Severe cells total 10% (synthetic) and 8% (real). `--mode grid` instead runs every clip through every cell (one folder per cell, for per-condition diagnosis). The grid cells are exactly 10 (`profiles.LOCKED`): nb_matched/medium; pstn_g711/mild+severe; mobile_amr/medium+severe; noisy_wideband/mild+medium+severe;
noisy_phone/medium (SYNTHETIC clips only, not IndicVoices or any other corpus); reverb_farfield/medium. Removed by decision: hard_phone (all), noisy_phone/severe, background voices.
`LOCK.json` holds the sha256 of the code and the set; `augment.py` refuses to run if they differ. Experiment with `--unlocked` (writes to `<out>/UNLOCKED`).
Reference chains for comparison only (grid mode): `--parity sooraj_phone,parth_noisy_call`. Ajitesh's old SFT augmentation was REMOVED from the pipeline by decision (3 Dec), including his mic-tilt option.

## Run
```
# needs numpy, scipy, soundfile; codecs need ffmpeg (AMR needs libopencore_amrnb: on the node use CHAN_FFMPEG=~/sooraj-claude/tools/ffmpeg)
python -m tools.channel_aug.augment --manifest <dir>/manifest.jsonl --audio-root <dir> --out <out-on-/home> \
       [--parity ajitesh_sft,sooraj_phone] [--ids ids.txt] [--limit N] [--jobs 4] [--skip-missing-codecs]
python -m tools.channel_aug.verify --manifest ... --audio-root ... --out verify.json      # measures the OUTPUT of every condition
python -m tools.channel_aug.validate_real --manifest <data200/manifest.jsonl> --audio-root <data200> --out v.json  # spectral match to real narrowband
python -m unittest tools.channel_aug.test_channel_aug                                      # 18 tests
```
Output per cell: `<out>/<condition>__<severity>/data200/manifest.jsonl` (the original rows) + `data200/<audio path>` (24 kHz mono 16-bit, SAME length,
so word times stay valid) + `augment_log.jsonl` (seed, parameters, measured roll-off, peak). Same layout as Sooraj's `phone401`, so `eval_ckpt --root <cell>` works unchanged.
Deterministic (seed = blake2b(seed:id:condition:severity)), resumable, refuses to exceed `--max-gb` or 80% of free disk. Write to /home, not the team localssd.

## Conditions (3 severities each; `clean` and `ajitesh_sft` have one)
nb_matched (real IndicVoices-style 8 kHz source, fitted tilt) | pstn_g711 | mobile_amr (real AMR-NB 12.2/7.95/4.75) | voip_opus (+packet loss with PLC) |
low_bitrate (G.726) | noisy_wideband (street/pink/hum, SNR 20/10/5 dB; no background voices) | noisy_phone | reverb_farfield (T60 0.3/0.6/0.9) | speakerphone |
level_extremes (quiet or clipped). hard_phone and Ajitesh's chain were REMOVED by decision.

## Design rules that came out of the research and the verification
1. Narrowband = sample down to 8 kHz, codec at 8 kHz, sample back up with a sharp filter. Nothing nonlinear after band-limiting (clip/compress happen at the mic, before).
2. Real IndicVoices phone speech has no 300 Hz low cut and ends near 4.3 kHz: `nb_matched` is plain 8 kHz sampling + the fitted tilt; the 300-3400 Hz chains model PSTN/mobile calls (Gram Vaani-like), a different thing. Use both, label both.
3. Codec delay (AMR 5 ms) is measured once per codec on noise and removed, so timing is preserved. A missing codec raises; cells are skipped only with `--skip-missing-codecs`, and it says so.
4. Level jitter scales, never hard-clips after the phone path. Clean is bit-exact.
5. PS rule: augmented copies are not part of the dataset and training augmentation adds no hours. These stress sets are EVALUATION artifacts; never add them to the Part A revision. If a condition is ever used for training it must run on the fly inside the data loader.
6. Only `nb_matched` and `pstn_g711/mild` aim at fidelity with real phone audio; the other severities are deliberately harsher than real calls (the first simulator in the study over-degraded real narrowband speech by 5 WER points and was refitted).
7. `sooraj_phone` is an exact copy of his phone401 chain (bit-exact on 40/40 ids): use it when numbers must be compared with his. `ajitesh_sft` and `parth_noisy_call` are likewise reference conditions.
Research -> code traceability with the verifying test for each item: `TRACEABILITY.md`.
