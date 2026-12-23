"""Rebuild the reading sheets from the master transcripts file.

    python scripts/make_sheets.py                                  # transcripts/transcripts.jsonl -> transcripts/reading_sheets/
    python scripts/make_sheets.py --master X.jsonl --out DIR

Sheet k holds transcripts 10(k-1)+1 to 10k, in the order of the master file, and sheets are grouped 20 to a folder (1-20, 21-40, ...). Each transcript has a bracketed
note on how to read it; the clean text is in the master file. The last sheet holds whatever is left.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recpipe.reading import render_sheet  # noqa: E402

PER_SHEET, SHEETS_PER_FOLDER = 10, 20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", type=Path, default=ROOT / "transcripts" / "transcripts.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "transcripts" / "reading_sheets")
    a = ap.parse_args()
    rows = [json.loads(line) for line in a.master.read_text(encoding="utf-8").splitlines() if line.strip()]
    items = [{"id": r["id"], "clip_id": r["clip_id"], "text": " ".join(r["text"].split()), "phenomenon": r["phenomenon"]["type"], "marker": r["phenomenon"],
              "entities": r["entities"], "slot": r["slot"], "words": r["metrics"].get("words")} for r in rows]
    sheets = (len(items) + PER_SHEET - 1) // PER_SHEET
    for k in range(1, sheets + 1):
        group = items[(k - 1) * PER_SHEET:k * PER_SHEET]
        lo = (k - 1) // SHEETS_PER_FOLDER * SHEETS_PER_FOLDER + 1
        path = a.out / f"{lo}-{lo + SHEETS_PER_FOLDER - 1}" / f"sheet_{k:04d}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_sheet(group, int(group[0]["id"]), int(group[-1]["id"])), encoding="utf-8", newline="\n")
    print(f"{sheets} sheets for {len(items)} transcripts written under {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
