# Real-time Hindi → English speech-to-speech translation

My main work on **Saarang**, a system that listens to Hindi and speaks English while the person is still talking. The IIT Patna team built it for Sarvam AI's High Prep problem at **Inter IIT Tech Meet 15.0**, placing 6th (tied) in the problem statement; IIT Patna finished 5th overall.

It fine-tunes a Hindi version of **Hibiki-Zero**, a 3.13B streaming speech-to-speech model from [Simultaneous Speech-to-Speech Translation Without Aligned Data](https://arxiv.org/abs/2602.11072) (Labiausse et al., ICML 2026).

**Team result:** on 1,066 evaluation sessions, SFT and GRPO raised the share of sessions keeping the speaker's intent from 52.4% to **76.2%**, scored by an LLM judge on transcripts of the output audio. This is the best checkpoint scored that way (GRPO stage 2, step 120), not the later one the team submitted.

> This repo covers part of the project, not all of it. The trainers behind the submitted checkpoints, the real-speech data pipeline, the full evaluation suite and the demo are teammates' work and are not included.

## What is here

| Folder | What it does | Result |
|---|---|---|
| [`synthetic_data/`](synthetic_data) | Plans, writes, checks, filters and voices Hindi/Hinglish clips | 13,920 clips, 101 hours, 30 voices |
| [`audio_augmentation/`](audio_augmentation) | Simulates phone codecs, noise and echo without changing timing | Within 2.1 dB of real phone audio |
| [`sft/`](sft) | Fine-tuning trainer with augmentation during training, loss variants and data checks | Caught 446 evaluation clips in new training lists |
| [`grpo/`](grpo) | GRPO loop, judge and exact-digit rewards, audio check, reward attack suite | Measured long numbers right in 34 of 48 texts, but only 9 of 48 spoken outputs, in one early fine-tuned model |
| [`serving/`](serving) | WebSocket server for live translation, used in the team's submission | 33 ms median from input frame to output frame (one H100, 80 ms frames) |

```mermaid
flowchart LR
    S[synthetic_data] --> F[sft]
    A[audio_augmentation] --> F
    F --> G[grpo]
    A --> G
    G --> V[serving]
```

## Where to look first

- **Synthetic data:** [`planner.py`](synthetic_data/src/sdg/planner.py), [`bplus_run.py`](synthetic_data/scripts/single_model/bplus_run.py), [`scripts/audio_build`](synthetic_data/scripts/audio_build)
- **Augmentation:** [`chain.py`](audio_augmentation/tools/channel_aug/chain.py), [`validate_real.py`](audio_augmentation/tools/channel_aug/validate_real.py)
- **SFT:** [`channel_aug_v31.py`](sft/training/channel_aug_v31.py), [`preflight.py`](sft/training/preflight.py); leak check in [`final_split_overlap.py`](grpo/analysis/final_split_overlap.py)
- **GRPO:** [`grpo_train.py`](grpo/tools/mnd_sft/grpo_train.py), [`losses.py`](grpo/grpo/losses.py), [design notes](grpo/docs/GRPO_PIPELINE.md)
- **Rewards:** [`digit_reward.py`](grpo/tools/mnd_sft/digit_reward.py), [`audio_gate.py`](grpo/tools/mnd_sft/audio_gate.py), [`reward_gaming`](grpo/tests/reward_gaming)
- **Comparing models:** [`compare.py`](grpo/eval/compare.py). On 401 development clips, a team GRPO checkpoint kept intent 4.5 points more often than its SFT baseline (95% interval 0.2 to 8.7). On the 1,066 main sessions the same checkpoint gained 2.3 points, which is inconclusive (-0.2 to 4.9).

## Run the tests

Python 3.12 or newer, no GPU needed.

```bash
pip install -r requirements.txt
(cd synthetic_data && python -m pytest -q tests)
(cd synthetic_data/manual_transcripts && python -m pytest -q tests)
(cd audio_augmentation && python -m unittest tools.channel_aug.test_channel_aug)
(cd sft && python -m pytest -q tests/training)
(cd grpo && python tests/losses/run_checks.py)
(cd grpo && python -m unittest tools.mnd_sft.test_digit_reward tools.mnd_sft.test_audio_gate tools.mnd_sft.test_grpo_helpers)
python serving/tests/run_checks.py && python serving/tests/test_guards.py
```

On a Mac without a GPU (23 December 2026): 713 generator tests pass and 1 known planner issue fails; all 351 read-aloud script tests, the 20 loss checks and the server checks pass; the simulator passes with 3 skipped; 2 of 18 SFT tests need the `moshi` package or an AMR codec. In `grpo/tools/mnd_sft`, 92 tests pass and 15 fail or do not load, mostly because `moshi` is missing.

## Limits

- Model weights, audio, transcripts and API outputs are not included; competition rules restrict them. Training and live translation will not run from this repo alone.
- My GRPO loop was tested on CPU and in a short GPU dry run. Ajitesh Irij trained the team's RL checkpoints with a separate trainer.
- Clip hours are what the pipeline generated. The final training set used 7,400 synthetic clips (54.8 hours).
- A teammate, Ajitesh Irij, first noticed that long numbers could be right in text but wrong in speech. My audio check measured it. The figure of 9 uses the Fourier-2B recognizer; an earlier run with Whisper gave 7.
- Server paths and account names are placeholders.

## Credits

| Part | Authors |
|---|---|
| Synthetic data | Shreyas Chhabra, with Saad Manda, Ayaan Mustafa and Nakshatra Kanchan |
| Augmentation | Shreyas Chhabra, building on Mayookh Ghosh Chowdhury's telephone study and settings from Sooraj and Parth |
| SFT trainer | Shreyas Chhabra, extending Ajitesh Irij's trainer |
| GRPO | Shreyas Chhabra and Mayookh Ghosh Chowdhury (adapters, replay, runtime, safety); the judge reward reuses Ajitesh's design |
| Server | Shreyas Chhabra; `grpo_lora_apply.py` by Ajitesh |

[docs/PROVENANCE.csv](docs/PROVENANCE.csv) lists the source and authors of each file. AI coding assistants were used throughout. No licence is granted; please ask before reusing the code.
