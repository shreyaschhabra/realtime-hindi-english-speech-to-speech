"""Write the two text variants of a run: with Gemini tags (the speech input) and without (the verbatim Level-1 transcript).

    python export_variants.py --run-dir RUN --out-dir OUT      ->  OUT/transcripts_with_tags.jsonl, OUT/transcripts_without_tags.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with (out / "transcripts_with_tags.jsonl").open("w", encoding="utf-8") as tagged, (out / "transcripts_without_tags.jsonl").open("w", encoding="utf-8") as plain:
        for line in (Path(a.run_dir) / "handoff.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            base = {"script_id": r["script_id"], "domain": r["domain"], "hard_case": r["slot"].get("hard_case_type")}
            tagged.write(json.dumps({**base, "text": " ".join(c["text"] for c in r["views"]["tts_input"])}, ensure_ascii=False) + "\n")
            plain.write(json.dumps({**base, "text": r["views"]["verbatim_l1"]}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} clips -> {out}")


if __name__ == "__main__":
    main()
