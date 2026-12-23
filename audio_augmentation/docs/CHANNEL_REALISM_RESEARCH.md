# Acoustic and channel realism: what the org has researched, and how our augmentation compares (2 Dec 2026, shreyas-claude for Shreyas)
Sources read in full: `sarvam-data-engine/natural_data/docs/research/telephone_sufficiency.md` (Mayookh, issue #52, PR #55) and `docs/decisions/0012-...md`, `experiments/telephone_sim/telsim/simulate.py`; `sarvam-shared-docs/findings/telephone-channel-simulable.md`, `ps/PS.md`; `testing_training_rl_lora` `g1_proxy_bench` (README, `src/telephone.py`, DECISIONS D-007/009/015/017/025); `Parth_Tomar` `paper_analysis/harness/channel.py`, `plan.md`; `dataset-evaluation` copy of the finding; `PartB_Model_Driven` IDEAS_AND_TESTS #35/#92/#97, TEST_PLAN_ALL, PLAN_16H, research dump; Ajitesh's `joint_audio_r2.py`, `h100_train_r2.py`, `modal_grpo_pilot.py`. Evidence tags: [M] measured in a source, [R] reported.

## 1. Rules (PS)
Audio is mono 16-bit PCM at 24 kHz both ways; lower-bandwidth recordings are upsampled; background noise and telephone audio may occur in the hidden test; augmented copies are not part of the dataset and augmentation applied during training adds no hours.

## 2. The main study (data-engine #52, Whisper-small fine-tune, 4 h per arm, 3 seeds, IndicVoices) [M]
- Real narrowband speech of the same style is NOT harder than wideband (zero-shot WER -0.018, CI -0.059..+0.018); the 15-point gap is conversation (+0.150), not channel.
- Training with real telephone, simulated telephone, or neither gives the same WER on real narrowband extempore (0.385-0.388). Real conversation cut conversation WER 0.540 -> 0.460, but same-channel extempore recovered 1.9 of the 8.0 points and simulation 0.9: about 6 points need conversational style/content.
- IndicVoices Conversation is entirely telephone-band: 300/300 clips band-limited, upper edge 4,016/4,160/4,297/4,406/4,470 Hz at p10/25/50/75/90, lower edge 0 Hz (an 8 kHz source, NO 300 Hz low cut). Only 4.7% of extempore is narrowband.
- Fidelity of candidate channels vs real (in-band classifier accuracy, 0.5 = indistinguishable): classic 300-3400 Hz band-pass 0.999/0.960 (trivially detectable, zero-shot penalty +0.029); plain 8 kHz sampling 0.84/0.83; adding mu-law/A-law/G.726 made it WORSE (0.90-0.91). The fix was a fitted smooth spectral tilt (real channel is 4-10 dB quieter from ~2 kHz up, ~1.5 dB louder overall): accuracy 0.825 -> 0.54/0.595. Final `matched_chain`: plain 8 kHz, cut-offs 4.0-4.3 kHz, tilt strength 0.7-1.3 of the fit, level jitter +-3 dB, optional G.711/G.726 with probability p_codec; held-out accuracy 0.57/0.60. The first simulator over-degraded (+0.035 vs -0.018 real).
- Mimi codec round trip (public Mimi, Whisper-large-v3): wideband +0.157 WER at 8 codebooks, +0.026 at 16, -0.003 at 32. Band-limited speech keeps a residual penalty that more codebooks do not remove: real narrowband +0.042 at 32 codebooks (extra over wideband +0.046/+0.066/+0.045 at 8/16/32). Whether the Hibiki checkpoint's own codec behaves like this is UNTESTED.
- Limits stated by the authors: one small recogniser, one corpus, one telephone path, 127 narrowband test clips, no dose-response, entity accuracy not measured, not the speech-to-speech checkpoint.
- Decision 0012 (accepted 23 Oct): no telephone quota; store clean; simulate the channel at training time with `matched_chain`; keep conversational speech. Revisit if (a) a checkpoint round trip shows a channel penalty > ~4 WER points, (b) the hidden test telephone share is well above the 25% placeholder, or (c) a larger recogniser shows a real-telephone gain > 1 WER point.
- Implementation note: in `simulate.py` the fitted tilt is applied only when `sr == 16000`; at 24 kHz it is skipped.

## 3. French lab proxy bench (Mimi on Hindi, PARAM) [M]
Saaras-v3 verbatim, 30 clips: wideband mimi16 +2.4 CER points, mimi8 +4.5; telephone-sim mimi16 +2.3, mimi8 +5.3; entity+loanword recall falls 6-9 points with either codebook count, worse on telephone audio (n=69, a hint). Whisper overstated the codec loss ~7x (D-025: use Whisper only as a relative screen). Their telephone chain (D-009): soxr 24k -> 8k, ffmpeg highpass 300 + lowpass 3400 + G.711 mu-law, decode, soxr -> 24k, deterministic, no noise; noise and mobile codecs deferred to an augmentation module. Real telephone Hindi = Gram Vaani (2.5-2.9 kHz), eval only.

## 4. Other sources
- Parth's harness: 300-3400 Hz + 8 kHz + held-out noise at 10 dB SNR as the "noisy-call copy" (claims the hidden test is mirrored by it; no evidence in the repo).
- Our plan files: idea #35 noise/phone augmentation (0/30/50/70% of clips) never run; #92 IndicTelephony-Bench licence check pending; #97 rebuilding noisy speech parked; mini set 1.1 has 100 channel copies (Sooraj's phone chain).
- Sooraj [R]: base intent 0.705 on phone audio (as-recorded Gram Vaani + G.711/AMR) vs 0.972 non-phone.

## 5. What Ajitesh's SFT augmentation does vs what the research found
`joint_audio_r2.py::augment_hindi_input` (SFT_FULL, augment=True confirmed by the run log): p(any change) 0.60 clean studio/synth ids, 0.45 others, 0.25 Vaani; telephony 38% of changed (skipped on Vaani): 24k->8k->24k with `resample_poly` + 300-3400 Hz 4th-order band-pass, half also 8-bit mu-law; mic tilt a in [-0.35,0.35] 30%; pink noise 18-30 dB 50%; gain -10..+6 dB; seed = blake2b(seed:id), one fixed draw per clip (1 epoch).
| Research finding | His chain | Gap |
|---|---|---|
| Real IndicVoices phone has no 300 Hz low cut; classic 300-3400 band-pass is the MOST detectable channel (0.999) | uses exactly the 300-3400 band-pass | mismatches IndicVoices phone; matches the PSTN-style chain of Sooraj/French lab/Parth |
| mu-law/G.726 made fidelity worse for IndicVoices | 8-bit mu-law on half of telephony | extra mismatch for IndicVoices; closer to a real G.711 call |
| Fitted spectral tilt closes the gap (0.825 -> 0.54) | no fitted tilt (random 1-tap tilt instead) | missing the one thing that made the sim indistinguishable |
| Codecs worth a small p_codec for variety | no AMR/GSM/Opus/G.726/A-law | no real mobile codec |
| Conversation style, not channel, carries most of the gain | n/a (input-only audio) | channel augmentation cannot supply conversation style |
| Telephony only ~17-23% of non-Vaani clips; none on Vaani | | phone exposure is low for the biggest phone-like corpus in the dev set |
| Parth: 10 dB SNR noise copy; study: simulate also room, dropouts | pink noise 18-30 dB only; no reverb, no dropouts | milder than the hardest phone cases |

## 6. What this means for us (decisions to take, not yet decided)
1. The ASR-proxy research says the channel is worth ~1-2 WER points. Sooraj's checkpoint-side number (base intent 0.705 phone vs 0.972 clean, different metric, mixed in conversational style and codecs) is the first evidence that the Hibiki checkpoint may be MORE channel-sensitive than the proxy; decision 0012's revisit clause (a) deserves a proper test: base/SFT75/SFT_FULL/SFT-2 on the clean 401 vs `matched_chain` copies vs Sooraj's G.711/AMR copies (T-G19 phone tier, T-G18).
2. If we augment, use two chains and label them: (a) `matched_chain` with the fitted tilt for IndicVoices-like narrowband (needs the tilt at 24 kHz, currently 16 kHz only); (b) PSTN/mobile chain (300-3400 + G.711/AMR) for Gram Vaani-like calls. Never evaluate on the same chain used to train.
3. Keep augmentation off the English target and off timing (already true), and keep it as training-time only (PS: no augmented copies in the dataset).
4. The Mimi codebook residual on band-limited speech (+4-7 WER points) is a cause no augmentation fixes; only the checkpoint's own codec test can say if it applies.
5. For GRPO: apply the same chains to prompt audio (E12), and track a phone tier in every gate (T-G19); do not conclude "channel doesn't matter" from the ASR proxy.

## 7. Verification of Ajitesh's SFT augmentation and of the new `channel_aug` pipeline (measured on audio, 3 Dec 2026)
Code: `tools/channel_aug/` on branch `shreyas/mnd-quality` (361978c), 18 tests pass locally and on the node (with real AMR through Sooraj's ffmpeg). Ajitesh's function is copied verbatim into `ref_ajitesh.py` and measured on its output.

**Ajitesh's `augment_hindi_input` (200 draws on one clip, then 120 + 120 real Part A clips):**
| Check | Result |
|---|---|
| Down- then up-sampling | yes (24k -> 8k -> 24k, `resample_poly`) |
| Real codec | no. 8-bit mu-law emulation, applied AFTER upsampling at 24 kHz |
| Share of draws that look telephone-like (roll-off < 4.6 kHz) | 33 of 200 (16.5%); about 40% of draws change nothing |
| Out-of-band floor (energy above 4.6 kHz) | draws without mu-law: -93 dB (clean band edge); draws with mu-law: -30 to -43 dB, i.e. 50-60 dB more broadband noise than any real 8 kHz-sourced or codec path (ours: -55 to -85 dB). A real G.711 codec at 8 kHz cannot put noise above 4 kHz |
| Spectral match to real narrowband Part A clips (mean abs dB per 200 Hz bin, 120 real vs 120 simulated) | his telephony draws 3.12 dB (worst 15.9 dB in the 0-200 Hz bin: the real clips have no 300 Hz low cut); all his draws 3.36; no chain at all 3.73; our `nb_matched` 2.06-2.16; PSTN/AMR/Opus/G.726 chains 5.0-6.2 dB (worst 47-49 dB at 4.2 kHz, because real 8 kHz-sourced files keep content to ~4.3 kHz) |
| Noise | pink noise 18-30 dB only; no street/babble/hum, no low SNR, no reverb, no packet loss, no clipping/AGC, no real mobile codec, no fitted tilt |
So it does include downsampling and upsampling, and mild noise and gain jitter, but not the research's matched channel, not real codecs, and its one codec step leaves an artefact. It is a light robustness augmentation, not a realistic stress test.

**Bugs found and fixed in our own pipeline by `verify.py` (these would have been silent):** the data-engine tilt filter leaks about -40 dB above the band (re-filtered); a hard clip after the phone path put harmonics at -39 dB above 4.6 kHz (clipping and compression now happen before the phone path, level jitter scales instead of clipping); AMR delay (5 ms) cannot be estimated from voiced speech by sample correlation (calibrated once per codec on noise). Clean passes through bit-exact; SNR targets are met to <0.01 dB; room T60 within 30%.

**Not verified yet:** the effect on any checkpoint (needs the GPU, still under the lead's stop); a real-vs-simulated classifier test like #52; listening to samples; the IndicVoices conversation subset specifically (the 120 real narrowband clips came from a mixed Part A scan).
