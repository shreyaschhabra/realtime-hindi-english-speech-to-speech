# End-to-end 10-minute run: writer to mapped-voice speech

One run of the whole pipeline on this branch, from slot picking to audio: 22 slots (about 10 minutes of planned audio), written by the
Muse writer, checked by the gates and the similarity check, then voiced with the per-speaker voice map. 22 of 22 clips came out.

## What was run

```bash
python scripts/single_model/pick_pilot.py --minutes 10                      # 22 slots, saved in slots.txt
python scripts/single_model/bplus_run.py --config-dir config --run-dir RUN/text --only "$(cat slots.txt)" --workers 6 --export-dir RUN/text_export
python scripts/single_model/tts_run.py   --run-dir RUN/text --out-dir RUN/speech --workers 4
```

Writer `meta/muse-spark-1.3-contributor` through OpenRouter, prompt `writer_single_v5.md` (sha 4ae86751e916), config `pipeline-v18-2026-11-01`,
similarity gate on (Granite, enforce, cosine 0.93). Speech `google/gemini-3.8-flash-lite-tts` through OpenRouter, with the delivery tags the writer produced.

## Result

| Stage | Result |
|---|---|
| Slots | 22 from `pick_pilot.py --minutes 10`: 19 scenarios, 19 domains, 6 minimal-pair halves; duration bands 5-10 s: 2, 10-20 s: 6, 20-40 s: 9, 40-60 s: 5 |
| 1. Writer, gates, similarity | **22 accepted**, 0 rejected, 0 errors; 22 writer calls (1.00 per slot, no attempt issues); 602 s = 10.0 min planned; writer latency median 67 s (max 140 s); runner wall 339 s; writer cost $0.043 |
| 2. Speech (`tts_run.py`) | **22 of 22 spoken**, 0 retries, 0 failures, 40 s wall; 482 s = 8.0 min of audio, which is 0.80 of the planned duration |
| Audio format | all mono 16-bit 24 kHz WAV |
| Voices | every voice inside its speaker's pool (gender x age band); 18 distinct voices |
| Clip length | 5.9 s min, 21.8 s median, 45.0 s max; 5 clips at 30 s or more (this sample has 5 slots from the 40-60 s band), none at 60 s |
| Speech rate | 2.56 words per second (2.03 to 3.29) |
| Pitch | median female 181 Hz (11 clips), male 127 Hz (11 clips); 2 male clips above 160 Hz, 1 female clip below 160 Hz |
| Tags | 54 delivery tags over the 22 clips |
| Cost | $0.116 in total per the key's spend counter: writer $0.043 plus speech about $0.073 (8.0 min at about $0.55 per audio hour) |

## Caveats

- **The similarity gate was barely exercised.** It was on, and every accepted row carries its record, but with 22 clips in 19 domains only 3 clips had an
  earlier clip of the same domain to compare with (at most 1 comparison each). This run says nothing about how it behaves at scale.
- **Nobody has listened to this audio.** `speech/index.html` plays the 22 clips with the same rating fields as the pilot page.
- **Speech runs about 20% shorter than the planned duration** (0.80), the same gap as in the earlier pilots. It is a planner setting, not part of this PR.
- Run on Python 3.11 on Windows. `bplus_run.py` has two Python 3.12-only f-strings, which were edited temporarily in a working copy (not committed) to run it.
  `sentence-transformers` also needed `USE_TF=0 USE_TORCH=1` there, because TensorFlow with Keras 3 was installed.

## Files

| Path | What |
|---|---|
| `slots.txt` | the 22 slot ids |
| `text/handoff.jsonl` | the 22 accepted clips: plan, tagged script, views, checks, similarity record, provenance |
| `text/run_report.json`, `text/run_settings.json` | the runner's summary and settings |
| `speech/audio/` | the 22 WAV files |
| `speech/results.json` | per clip: voice, speaker cell, planned and actual length, words, pitch |
| `speech/voices.json` | the voice chosen for each clip |
| `speech/index.html` | listening page (open from a checkout; the audio loads from `audio/`) |
