# Voice mapping: listening review

The speech stage now picks a voice per clip from the speaker's **gender and age band** (`data/resources/voice_map.json`, `src/sdg/voices.py`).
The map is built from the project owner's blind labels of all 30 voices (second pass, 5 Nov 2026; the first pass is kept in `evidence/` and disagreed on age for 19 of 30 voices). Decision of 5 Nov: the labels are final; all 30 voices stay in a pool, including the four marked slight accent; accent and feel are recorded but not used to pick.

> **The audio files are not in this repo** (rule: audio is shared on Hugging Face, not in Git). The listening pages (`age_labeler.html`, `pilot2/index.html`, `e2e_10min/speech/index.html`) need the WAV files next to them; the original files are in the history of the closed PR #110 (`refs/pull/110/head`).

> The `pilot2/` and `e2e_10min/` audio was spoken with the first-pass map; its voices no longer match the current `voice_map.json`.

## What to listen to (open the HTML files from a checkout of this branch; the audio loads from the same folder)

1. `age_labeler.html`: **blind.** 30 voices say the same sentence, names hidden. For each, mark how old it sounds (18-30 / 31-50 / 51+),
   its gender, whether the Hindi sounds anglicised, and whether it feels casual or formal. Export the CSV at the bottom.
2. `pilot2/index.html`: 36 clips, 5 or 6 per gender x age cell, spoken through the pipeline with the map applied. Per clip: does the voice
   sound like the age band shown (1-5), is the Hindi anglicised, and how the delivery tags (sigh, breath, pauses) sounded. Export the CSV.

## What to confirm

- Each voice in `data/resources/voice_map.json` sounds like the gender and age band it sits in. Name any voice that does not.
- Fenrir, Rasalgethi and Puck are male 18-30 in the second pass (the first pass heard Fenrir and Rasalgethi as female and could not place Puck).
- Pools: female 4 / 6 / 4 and male 4 / 7 / 5 for 18-30 / 31-50 / 51+; no voice is borrowed from another band.
- Casual vs formal register is **not** mapped (it was not labelled). Say if you think it should be.

## Contents

| Path | What |
|---|---|
| `voices_probe/` | the 30 voices on one Hindi sentence, plus the measured median pitch per voice |
| `pilot2/` | 36 clips (about 11.4 min) through `OpenRouterSpeaker`, `results.json` has the voice, length and timing of each |
| `e2e_10min/` | a full 10-minute run, writer to speech: 22 of 22 clips (8.0 min of audio), with its own listening page |
| `evidence/voice_age_labels.csv` | the blind labels the map is built from (second pass, with accent and feel) |
| `evidence/voice_age_labels_pass1.csv` | the first pass, kept as evidence |
| `evidence/voice_pilot1_ratings.csv` | age-fit scores (1-5) for an earlier 36-clip pilot, used as a one-band tolerance |

Text is Muse-written transcripts from the 31 h run; speech is `google/gemini-3.8-flash-lite-tts` through OpenRouter, with the delivery tags
the writer produced. The audio is on this review branch only: the repo's rule is that audio is shared on Hugging Face, so merge the code and
leave these files out of `main` unless you decide otherwise.
