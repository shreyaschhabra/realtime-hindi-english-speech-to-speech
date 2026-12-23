# single_model: the pipeline's runner and tools

The pipeline (formerly the experimental arm "B+"; see ../../docs/SINGLE_MODEL_HANDOFF.md). One LLM call chooses the entities, the speaker's goal and the moment, then writes the tagged script; code builds the
context before it and gates the result after it. These scripts import the planner, people tagger, entity catalog, `BriefChecker` (`sdg.plan_check`) and views from `sdg` and wrap them. Research, measurements and tuning reasons: `docs/research/single_model/`.

| File | Purpose |
|---|---|
| `bplus_run.py` | the single-call runner (context builder, plan check, transcript gates, retries, pairs); `--observe` records gate failures instead of retrying |
| `bplus_checks.py` | gate set and flags, used on both arms |
| `gemini_tags.py` | Gemini 3.8 Flash-Lite TTS tag vocabulary and a runtime shim for `DeliverySegment.tag` |
| `compare_arms.py`, `compile_results.py`, `build_report_artifact.py` (+ `report_template.html`) | scoring, result folders, the comparison report |
| `gate_audit.py`, `similarity_tuning.py` | the one-hour gate audit and the similarity-threshold study |
| `tts_probe.py` | tag-syntax and voice probes against the speech model |
| `tts_batch.py` | speech through the Gemini API batch tier (half price): `submit` then `collect` |
| `export_variants.py` | writes the with-tags and without-tags transcript files of a run |
| `enrich_rows.py`, `transcript_viewer.py` | add derived views to rows; local review page with audio |
| `../llm_provider.py` | writer client: model by `SDG_TEXT_MODEL`, local server by `SDG_LLM_BASE_URL`, per-call log by `SDG_BENCH_LOG`, `SDG_SESSION_ID`, stand-in embedder |

## Run (live calls cost money; the key is read from the environment only)

```bash
# plan only (free)
python -m sdg.cli --config-dir config plan --run-id p --runs-root runs/single_model
# 33 slots, text only: copy config/ to a folder with pipeline.yaml hours_total: 0.25 and similarity mode: record_only, then
OPENROUTER_API_KEY=... SDG_BENCH_LOG=calls.jsonl \
python scripts/single_model/bplus_run.py --config-dir <that config> --run-dir runs/single_model/bplus \
    --workers 6 --temperature 0.8
# gate audit: add --observe --max-reattempts 0 --scenarios id1,id2,... on a config with hours_total 170
python scripts/single_model/gate_audit.py <run dir> <out dir> <config dir> data/resources
```

The prompt is `config/prompts/writer_single_v5.md` (named by `prompts.writer` in the config). Tests: `python -m pytest tests/test_single_model.py -q` (no network).
