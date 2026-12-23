"""Add the derived views and the PS record stub to the handoff rows of an earlier B+ run (rows written before build_views existed).
Usage (clone venv, PYTHONPATH=src):   python enrich_rows.py RUN_DIR
Rewrites RUN_DIR/handoff.jsonl in place after saving handoff_before_views.jsonl. No network."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bplus_checks  # noqa: F401,E402  (widens the delivery tag schema)
import bplus_run as R  # noqa: E402
from sdg.models import AnnotatedTranscript  # noqa: E402


def main(run: Path) -> None:
    src = run / "handoff.jsonl"
    shutil.copy(src, run / "handoff_before_views.jsonl")
    out = []
    for line in open(src, encoding="utf-8"):
        if not line.strip():
            continue
        h = json.loads(line)
        tr = AnnotatedTranscript.model_validate(h["script"])
        rows = [{"slot_id": s["slot_id"], "type": s["value"]["type"], "surface": s["value"]["surface"], "value": s["value"].get("value")} for s in h["spec"]["slots"]]
        h["views"] = R.build_views(tr, rows, None)
        h["ps_record_stub"] = {"id": h["script_id"], "speaker_id": None, "duration": None,
                               "source": {"corpus": "synthetic: single-LLM writer over frozen scenario bank " + h.get("scenario_set_version", ""), "source_file": None,
                                          "start": None, "end": None, "synthetic": True, "model": None, "voice": None},
                               "sentences": R.sentence_stub(tr), "hi_words": None, "translation_method": None}
        out.append(h)
    with open(src, "w", encoding="utf-8") as fh:
        for h in out:
            fh.write(json.dumps(h, ensure_ascii=False) + "\n")
    print(f"enriched {len(out)} rows in {src}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
