# Research -> pipeline traceability (3 Dec 2026)
Every finding or recipe from the org's acoustic/channel research, where `channel_aug` implements it, and how it was VERIFIED (test name or measurement).
Status: **YES** implemented and verified; **PART** implemented, verification incomplete; **NO** not in the pipeline (reason). 27 tests pass on the Mac and on the node (with real AMR); `python -m unittest tools.channel_aug.test_channel_aug`.

| # | Source | Finding / recipe | In pipeline | Verified by | Status |
|---|---|---|---|---|---|
| 1 | PS | audio is mono 16-bit PCM at 24 kHz; lower-bandwidth recordings are upsampled | every output | `test_output_format_is_ps_format`; length/finite test over all conditions | YES |
| 2 | PS | augmented copies are not part of the dataset; training augmentation adds no hours | stress sets are evaluation artifacts written outside the dataset (README); any training use must be on-the-fly | rule in README; no dataset file is written | YES (rule) |
| 3 | data-engine #52 | sharp resampler, stopband below -90 dB (a soft filter gives the simulation away) | `chain.resample` (Kaiser, 1201 taps, beta 10) | `test_sharp_resampler_stopband` (5.2 kHz tone down > 80 dB after the 8 kHz round trip) | YES |
| 4 | #52 | matched IndicVoices channel: plain 8 kHz sampling, cut-offs 4.0-4.3 kHz, fitted tilt 0.7-1.3x, level jitter +-3 dB, optional G.711/G.726 | `nb_matched` | `test_matched_channel_parameters`; `validate_real`: 2.06-2.16 dB mean spectral difference to 120 real narrowband Part A clips (no chain 3.73) | YES |
| 5 | #52 | classic 300-3400 band-pass and codecs are LESS like real IndicVoices phone speech | kept as separate PSTN/mobile conditions, labelled | `validate_real`: PSTN/AMR/Opus/G.726 5.0-6.2 dB vs matched 2.1 (reproduces the finding) | YES |
| 6 | #52 | fitted spectral tilt (EQ_DB); the original filter ran only at 16 kHz | `eq_filter` at 24 kHz | `test_tilt_works_at_24khz_and_keeps_loudness`; leak of the 513-tap filter (-39 dB above band) found by `verify` and fixed with a sharp re-filter | YES |
| 7 | #52 | noise kinds white/pink/brown/hum/babble; SNR on active-speech frames (30th-percentile gate) | `make_noise`, `add_noise`; plus `street`, `ar1` | `test_noise_reaches_the_requested_active_speech_snr` (5 kinds x 3 SNRs within 0.3 dB); babble pool test | YES |
| 8 | #52 | room response | `room` (exponential-decay IR, T60 0.3-0.9) | `test_room_reverb_time` (T60 within 30%) | YES |
| 9 | #52 | dropouts 20-60 ms | `dropouts` (+ PLC repeat mode) | `test_dropouts` | YES |
| 10 | #52 | codecs: G.711 mu/A-law, G.726, Opus narrowband, GSM | G.711, G.726, Opus, AMR-NB (+ delay calibration) | `test_g711_round_trip_is_close_and_aligned`; `test_codec_delay_is_removed`; AMR run on the node | PART: **GSM is NO** (no libgsm encoder in either ffmpeg) |
| 11 | #52 | order: room, noise, band-limit, codec at 8 kHz, dropouts, gain, back up, 16-bit storage | `chain.apply` (adds mic compression/clip before the phone path) | `test_hot_mic_clips_before_the_phone_path`; verify.py out-of-band floors -55 to -85 dB | YES |
| 12 | #52 | Mimi codec round trip costs 16 points at 8 codebooks, residual 4-7 points on band-limited speech; the checkpoint's own codec is untested | NO: it is a property of the model's input codec, not an augmentation | -- | **NO** (T-G37: run the stress sets through the checkpoint) |
| 13 | #52 | simulated vs real classifier two-sample test | NO | -- | **NO** (T-G35, needs real IndicVoices conversation clips) |
| 14 | #52 | real conversation style, not the channel, carries most of the gain | cannot be simulated; stated in README | -- | n/a |
| 15 | French lab D-009 | 24k -> 8k, highpass 300 + lowpass 3400, G.711 mu-law, back to 24k, deterministic | `pstn_g711`; exact command chain in `sooraj_phone` | `sooraj_phone` bit-exact with Sooraj's phone401 files on 40 of 40 ids (same ffmpeg commands) | YES |
| 16 | French lab D-017 | 99.9% energy roll-off as the bandwidth descriptor | `measured_rolloff_hz`, logged per clip | verify.py (phone ~3.0-3.5 kHz, wideband 10 kHz+) | YES |
| 17 | French lab README | real Gram Vaani telephone clips end at 2.5-2.9 kHz | `pstn_g711/severe` upper edge 2.9 kHz | `test_gram_vaani_like_edge_at_severe` | YES |
| 18 | Parth channel.py | noisy-call copy: 300-3400 Hz, 8 kHz, coloured noise at 10 dB | `parth_noisy_call` | `test_parth_noisy_call_is_10db_coloured_noise_without_codec` | PART (same noise family, not his 120 s noise file) |
| 19 | Sooraj phone401 | 300-3400 + G.711 (md5 even) or AMR-NB 5.15/7.95/12.2 | `sooraj_phone` (identical commands, hash rule) and `mobile_amr` | bit-exact parity 40/40 on the node | YES |
| 20 | Ajitesh joint_audio_r2 | input-only, timing-preserving; gain -10..+6 dB, mic tilt, pink noise 18-30 dB, telephony | the ideas of input-only and timing-preserving are kept; gain via severity ranges; noise 20/10/5 dB; telephony via real codecs. His chain, its mic-tilt option and the verbatim copy were REMOVED by decision on 3 Dec 2026 | measurements of his chain are kept as history in `pipeline/CHANNEL_REALISM_RESEARCH.md` sec 7 | removed by decision |
| 21 | Ajitesh GRPO `apply_prompt_aug` | `light_gain_noise`, `test_adversarial_telephony` | nearest: `noisy_wideband` mild, `noisy_phone` | -- | PART (not exact copies) |
| 22 | Ideas #35 | share of clips augmented 0/30/50/70% | NO: a training-mix policy, not a stress set | -- | **NO** |
| 23 | Ideas #92 / #97 | IndicTelephony-Bench (licence); rebuild noisy speech (parked) | NO | -- | **NO** (external / parked) |
| 24 | Study design | the first simulator over-degraded (+0.035 vs -0.018 real) | only `nb_matched` and `pstn_g711/mild` are fidelity-matched; the other severities are deliberately harsher stress | README, conditions docstring | YES (documented) |
| 25 | all | timing must stay valid for word times | exact length; codec delay measured once per codec on noise and removed | length test on every condition; `test_codec_delay_is_removed` (< 4 ms residual) | YES |

## Not in the pipeline, on purpose or for lack of a tool
GSM codec (no encoder); wideband lossy chains such as Opus 16 kHz or Bluetooth/MP3 (not in the research); the model-side Mimi round-trip and checkpoint evaluation (T-G34, T-G37); the classifier fidelity test (T-G35); human listening (T-G36); the training-mix ratio.

## Lock (3 Dec 2026)
`channel-aug-v3` (v1, v2 tagged earlier the same day): 10 grid cells + two locked mix tables (untouched 20% synthetic / 30% real; noisy_wideband/medium 6%; severe cells 2-4%), hard_phone removed, noisy_phone/severe removed, noisy_phone/medium synthetic-only, no background voices. `LOCK.json` + `lock.check()` + `test_lock_file_matches_the_code`, `test_locked_set_is_exactly_the_agreed_cells`, `test_noisy_phone_medium_is_synthetic_only`, `test_locked_run_applies_the_corpus_rule`.
Mix rules tested: `test_probabilities_sum_to_one_and_match_the_locked_cells`, `test_untouched_shares_are_what_the_user_set` (20% / 30%), `test_user_rules_on_the_probabilities` (noisy_wideband medium < 10%, severe cells <= 4%, <= 10% together), `test_assignment_is_deterministic_and_matches_the_probabilities` (40,000 draws within 1.2 points), `test_non_synthetic_clips_never_get_noisy_phone`, `test_mix_run_writes_one_set_with_all_clips`, `test_mix_refuses_experiments`.
