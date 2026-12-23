"""Run folders: a run is complete or absent. Files are written to a hidden staging folder and renamed into place."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from recpipe.planner import Plan


class RunError(ValueError):
    """A run folder cannot be created (it already exists, or the id is unsafe)."""


def run_dir(runs_root: Path, run_id: str) -> Path:
    if not run_id or run_id != Path(run_id).name or run_id.startswith("."):
        raise RunError(f"unsafe run id {run_id!r}")
    return Path(runs_root) / run_id


def write_plan(runs_root: Path, run_id: str, plan: Plan, snapshot: dict[str, Any], extra_files: dict[str, str] | None = None) -> Path:
    """Write plan.jsonl, scenarios.jsonl, plan_report.json and snapshot.json (plus any ``extra_files``); refuses to overwrite a run."""
    target = run_dir(runs_root, run_id)
    if target.exists():
        raise RunError(f"{target} already exists; runs are append-only, pick a new run id")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{run_id}.", suffix=".partial", dir=target.parent))
    try:
        (staging / "plan.jsonl").write_text("".join(json.dumps(c.model_dump(mode="json"), ensure_ascii=False, sort_keys=True) + "\n" for c in plan.clips),
                                            encoding="utf-8", newline="\n")
        (staging / "scenarios.jsonl").write_text("".join(json.dumps(s.model_dump(mode="json"), ensure_ascii=False, sort_keys=True) + "\n"
                                                         for s in plan.scenarios), encoding="utf-8", newline="\n")
        (staging / "plan_report.json").write_text(json.dumps(plan.report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        (staging / "snapshot.json").write_text(json.dumps({**snapshot, "plan_fingerprint": plan.fingerprint}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                               encoding="utf-8", newline="\n")
        for name, content in (extra_files or {}).items():
            (staging / name).write_text(content, encoding="utf-8", newline="\n")
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target
