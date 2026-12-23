# Channel / acoustic augmentation pipeline, LOCKED version channel-aug-v3.1 (3 Dec 2026)
Tested as unzipped from this archive on the PARAM node: lock OK, 39 tests pass (with AMR), and both commands in section 3 ran on 300 synthetic and 300 IndicVoices Part A clips with no length or format mismatch.

What it does: takes clean 24 kHz clips and writes the SAME clips (same length, so word times stay valid) through realistic degradations: phone paths
(downsample to 8 kHz, codec, upsample), noise, reverb. You give it a manifest of clips; it decides per clip, at random but reproducibly, which degradation each
clip gets (or leaves it untouched), following fixed probabilities. Output: one folder with all clips, ready for `eval_ckpt --root`.
Purpose: stress-test checkpoints on realistic audio. These files are EVALUATION artifacts: never add them to the Part A dataset (PS: augmented copies are not part of the dataset).

## 1. Setup (once)
```
pip install -r requirements.txt            # numpy, scipy, soundfile
ffmpeg -hide_banner -encoders | grep -i opencore     # must list libopencore_amrnb (AMR-NB encoder); G.711, G.726, Opus are standard
```
Mix mode needs real AMR. On the PARAM node use Sooraj's static ffmpeg:  `export CHAN_FFMPEG=$HOME/sooraj-claude/tools/ffmpeg`  (the code looks at CHAN_FFMPEG first, then `ffmpeg` on PATH, then that path). No ffmpeg bundled in this zip.
Python 3.9+. The node venv `/workspace/team/mnd/venv/bin/python` already has numpy, scipy and soundfile.

## 2. Check the install (1 minute)
```
cd channel_aug_v3.1
python -m tools.channel_aug.lock                        # must print: LOCK OK
python -m unittest tools.channel_aug.test_channel_aug   # must print OK (a few tests are skipped without AMR; with AMR none should fail)
```
If LOCK says BROKEN, a code file was edited: do not run, re-unzip.

## 3. Run (one command per set)
Input = a JSON-lines manifest, one clip per line: `{"id": ..., "audio": "<path relative to --audio-root>", "duration": <seconds, optional>, "source": {"corpus": ...}}` (the Part A `data200/manifest.jsonl` format). The audio files can be any rate (resampled to 24 kHz) and are never modified.
```
# synthetic clips (use the synthetic mix table: 20% untouched)
python -m tools.channel_aug.augment --manifest synthetic.jsonl   --audio-root <folder holding the audio paths> --out <OUT_SYN> --corpus-class synthetic --jobs 6
# IndicVoices clips (use the real mix table: 30% untouched)
python -m tools.channel_aug.augment --manifest indicvoices.jsonl --audio-root <folder holding the audio paths> --out <OUT_IV>  --corpus-class real      --jobs 6
```
- Write `--out` to `/home/...`, NOT `/mnt/localssd` (team disk is near its 500 GB limit; the tool warns). About 1.2 GB per 1,000 clips of ~25 s.
- `--corpus-class` forces the table for the whole manifest. Without it the tool reads each clip's `source.corpus` ("synthetic..." = synthetic table, anything else = real table) and STOPS if a clip has none.
- Re-running is safe: finished files are skipped. Same inputs + same seed = identical output. Default seed 20261203; do not change it.
- The tool refuses to write more than 20 GB or more than 80% of free space (`--max-gb` raises the first limit). `--limit N` runs only the first N clips (use it for a quick test).

## 4. What you get
```
<OUT>/mix/data200/manifest.jsonl     all input rows, ids and audio paths unchanged
<OUT>/mix/data200/<audio path>       24 kHz mono 16-bit WAV, same length as the source (untouched clips are bit-exact copies)
<OUT>/mix/augment_log.jsonl          per clip: cell, seed, chain parameters, measured roll-off and peak
<OUT>/RUN.json                       lock version, seed, the probabilities, and the REALISED counts per cell
```
Check `RUN.json` afterwards: realised shares follow the table up to chance. In our 300-clip test runs (one synthetic, one IndicVoices) untouched came out at 18.7% and 29.3% and single cells were up to 4 points off; with 1,000 clips expect roughly +-2 points.
Use it like Sooraj's phone401: `eval_ckpt --root <OUT>/mix`.

## 5. The locked mix (probability a clip gets each cell)
| cell | synthetic | IndicVoices / real |
|---|---|---|
| untouched | 20% | 30% |
| nb_matched medium (real IndicVoices-style 8 kHz source) | 14% | 15% |
| pstn_g711 mild (landline 300-3400 Hz + G.711) | 12% | 11% |
| pstn_g711 severe (300-2900 Hz + G.711 + line noise) | 4% | 3% |
| mobile_amr medium (AMR-NB 7.95 kbps) | 10% | 9% |
| mobile_amr severe (AMR-NB 4.75 kbps) | 4% | 3% |
| noisy_wideband mild (street/pink/hum noise, 20 dB SNR) | 12% | 12% |
| noisy_wideband medium (10 dB SNR) | 6% | 6% |
| noisy_wideband severe (5 dB SNR) | 2% | 2% |
| noisy_phone medium (AMR + noise 10 dB) | 8% | not used |
| reverb_farfield medium (T60 0.6 s) | 8% | 9% |
There is no background-voice (babble) noise anywhere, and no hard_phone, by decision. Details of every condition: `tools/channel_aug/README.md`; research behind each choice and the test that checks it: `tools/channel_aug/TRACEABILITY.md`.

## 6. Rules
- Do not edit the code. The lock (`LOCK.json`, sha256 of the code and the probabilities) makes the tool refuse to run if it changed. Experiments need `--unlocked --mode grid` and write to `<out>/UNLOCKED`; those outputs are not official.
- Optional diagnosis: `--mode grid` runs every clip through every one of the 10 cells (one folder per cell, ~10x the disk). Not needed for the standard run.
- Keep `RUN.json` and `augment_log.jsonl` with the audio: they are the record of exactly what was done to each clip.

## 7. If something fails
- `codec(s) [...] unavailable`: ffmpeg lacks AMR/Opus/G.726: set CHAN_FFMPEG as above.
- `has no source.corpus`: pass `--corpus-class synthetic` or `real`.
- `refusing: estimate above ...`: check the output disk or use `--limit`.
- `pipeline lock broken`: re-unzip; do not edit files.
Contact: Shreyas (pipeline owner).
