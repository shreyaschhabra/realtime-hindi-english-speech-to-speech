# Audio build scripts (4–9 Nov 2026)

Archived copies of the scripts that selected, rendered, merged and uploaded the synthetic audio. They were run from `~/Desktop/luna_haiku_scoring` and `~/Desktop/tts_audio` and contain **absolute local paths** (the scoring key, batches and audio folders are not in Git); check the paths before reuse. Record: docs/AUDIO_BUILD_RECORD_2026-11-09.md.

| Script | Purpose |
|---|---|
| `prepare_tts_run3.py` … `prepare_tts_run6.py` | selection per run (floors, Granite gate, one clip per slot); `build_run7.py`, `build_run8.py` in `analysis/` for runs 7–8 |
| `tts_vertex.py` | Gemini TTS render on Vertex (10 workers, resumes) |
| `merge_submission.py` | QC and merge into a submission folder (`RUN_DIR`, `SUB_DIR`) |
| `analysis/` | gate and similarity tests, coverage, funnel, slots-left, listening page, Hugging Face upload scripts (token only from `HF_TOKEN`) |

Rubrics and worker instructions: docs/research/audio_build/. Not archived: the blind-id key and any transcripts.

**Added 9 Nov (new transcripts and run 9):** `prepare_tts_run9.py` (selection for the new batch, `COS` threshold, disk-sized chunks), `capped_provider_haiku.py` and `capped_provider_muse.py` (writer wrappers with a hard USD cap and a ledger file), `analysis/target_slots.py` and `analysis/gap_tiers.py` (which plan slots still need audio and which gaps they fill), `analysis/gate_new_transcripts.py` (Granite gate of the new batch against all delivered clips), `analysis/upload_run9.py`. `merge_submission.py` now accepts `REC_FILE` for records outside the blind-id corpus. Report scripts: `scripts/report/new_batch_stats.py`. Never re-upload a local manifest: see the record, section 14.
