# Streaming service (S10), draft

`server.py` (WebSocket `/ws`, `GET /health`), `engines.py` (model and a fake engine), `client_check.py` (harness-like client),
`parity_check.py` (live engine against the batch evaluation engine).

    ENGINE=fake python3 server.py                      # protocol only
    MODEL_DIR=/models LORA_PATH=/models/lora.pt python3 server.py  # model.safetensors (SFT_FULL), mimi.safetensors,
                                                       # tokenizer.model, config.json, optional RL adapter

Decode defaults (3 Dec): greedy, `PAD_PENALTY=2`, `MIN_CONF=0`, the settings all team numbers were measured with.
`LORA_PATH` applies an RL adapter at run time in fp32 (`grpo_lora_apply.py`, from Ajitesh's agent, unchanged); do not
merge it into bf16 weights. `MIN_DRAIN=2` sends the first 2 frames after the end token even if quiet (bug found by
Mayookh's agent). Live-versus-batch parity of this configuration on the real model is **not yet shown**.

How it ends a session (Part A decisions, 1 Dec; D11, D14). The model decides pauses itself while audio arrives. On
`input_end` the input end marker is fed once, silence keeps flowing, and the session completes after the model's end
token plus any still-audible audio, or at DEADLINE_S (27) logged `forced`.

| Setting | Default | Meaning | Tested on the real model |
|---|---|---|---|
| `BLOCK_EARLY_END` | 1 | The end token cannot be chosen before the model has received the marker | No |
| `MIN_CONF` | 0 (off) | Before the marker only: wait if the preferred word's probability is below this; 0 = off | No |
| `MAX_HOLD` | 12 | Most frames in a row (about 1 s) the unsure rule may hold | No |
| `TAIL_MAX_S` | 1 | Audio kept after the end token while still audible (the end token's own frame is always sent) | No |
| `QUIET_RMS` | 0.01 | Below this a frame counts as quiet | No |
| `MIN_DRAIN` | 2 | Frames after the end token sent even if quiet | No |
| `MARKER_DELAY_S` | 0 | Silence between `input_end` and the marker; kept at 0 until a test supports another value | No |

Each session logs `blocked_end`, `unsure_wait`, `tail_frames`, `marker_after`, `early_end`, `forced`, plus
`blocked_at` (input frame, and frames since `input_end` or null, for each blocked end), `end_at_frame` and
`after_end_rms` (level of the first output frame after the end token; compare with `QUIET_RMS`).

**These rules do not guarantee a complete or correct ending.** After the marker the model still chooses when to end; in
the base finish-signal test some endings were shorter with the marker than without it.

State 1 Dec: protocol checks 15/15 and rule checks 4/4 (fake engine and small tensors, CPU).
State 30 Nov, before these rules: Real model, 5 clips, PAD-2 greedy: all ended after input_end, but the
output is **not identical** to the batch engine (same first 4.5-6 s, then differs; 1 of 5 same length). Cause unknown
(candidates: streaming vs whole-clip audio encoding; GPU shared during the run). Step median 70.5 ms against an 80 ms
budget, measured with two other runs on the card: repeat alone. Not done: container, organisers' reference client.
