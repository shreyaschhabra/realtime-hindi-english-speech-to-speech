"""Run storage: the slot plan of a run, append-only, outside the source tree. ``runs/*`` is Git-ignored."""

from __future__ import annotations

import threading
from pathlib import Path

from sdg.models import SlotPlan


class RunStore:
    """Writes artifacts for one run directory ``<runs_root>/<run_id>/``."""

    SLOTS_FILE = "slots.jsonl"

    def __init__(self, runs_root: Path, run_id: str) -> None:
        if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError(f"run_id must be a plain directory name, got {run_id!r}")
        self._run_id = run_id
        self._root = Path(runs_root) / run_id
        self._lock = threading.Lock()  # domains write their rows from several threads; a row is never split

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def run_dir(self) -> Path:
        return self._root

    @property
    def slots_path(self) -> Path:
        return self.run_dir / self.SLOTS_FILE

    def append_slot_plans(self, plans: tuple[SlotPlan, ...]) -> Path:
        """Append one canonical JSON line per plan (UTF-8, LF), creating the run directory if needed."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with self._lock, self.slots_path.open("a", encoding="utf-8", newline="\n") as handle:
            for plan in plans:
                handle.write(plan.canonical_json() + "\n")
        return self.slots_path

    def read_slot_plans(self) -> tuple[SlotPlan, ...]:
        if not self.slots_path.is_file():
            return ()
        lines = self.slots_path.read_text(encoding="utf-8").splitlines()
        return tuple(SlotPlan.model_validate_json(line) for line in lines if line.strip())

    @staticmethod
    def _write_once(path: Path, payload: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            existing = path.read_text(encoding="utf-8")
            if existing != payload:
                raise FileExistsError(f"{path.name} is already stored with different content")
            return path
        path.write_text(payload, encoding="utf-8")
        return path
