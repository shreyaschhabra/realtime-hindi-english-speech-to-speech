# Audio augmentation

`tools/channel_aug` passes clean speech through phone codecs (G.711, AMR), noise and room echo, keeping clip length unchanged so word times stay valid. Runs repeat exactly from a seed. `LOCK.json` stores hashes of the code, and `augment.py` refuses to run if they change.

Phone codecs need `ffmpeg`; AMR needs a build with `libopencore_amrnb` (set `CHAN_FFMPEG`).

`docs` explains the choices, which build on a teammate's study of real phone recordings.
