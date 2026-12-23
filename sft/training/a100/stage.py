"""List the Round-2 audio to transfer and relocate only its path fields."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


MANIFEST_SHA = "1e70d88b9282e1679a978fd8e57a724b9fecd68c43544323fecd359330bd06cb"
BATCH_SHA = "87d86e7857e8eb876029d0d05108a7514828dedb1f857ed305eaa65c88603d7b"
AUDIO_FIELDS = ("Hindi_audio", "scheduled_audio")


def verified_bytes(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--historical-batches", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=PurePosixPath)
    parser.add_argument("--list-audio", action="store_true", help="Print source-root-relative paths for rsync")
    parser.add_argument("--audio-root", type=Path, help="Staged root with the same relative paths")
    parser.add_argument("--out", type=Path, help="New directory for the relocated manifest and receipts")
    args = parser.parse_args()

    manifest = verified_bytes(args.manifest, MANIFEST_SHA)
    batches = json.loads(verified_bytes(args.historical_batches, BATCH_SHA))["batches"]
    train_ids = [clip for batch in batches for clip in batch]
    rows = [json.loads(line) for line in manifest.splitlines() if line.strip()]
    if len(batches) != 1001 or len(rows) != 7768 or sorted(train_ids) != sorted(row["id"] for row in rows):
        raise ValueError("Expected the exact historical 7,768-row roster and 1,001 batches")

    audio = set()
    for row in rows:
        for field in AUDIO_FIELDS:
            relative = PurePosixPath(row[field]).relative_to(args.source_root)
            if ".." in relative.parts:
                raise ValueError(f"Invalid relative path for {row['id']}")
            audio.add(relative)
    if args.list_audio:
        for relative in sorted(audio):
            print(relative)
        return
    if not args.audio_root or not args.out:
        parser.error("staging needs --audio-root and --out")

    audio_root = args.audio_root.resolve(strict=True)
    missing = [str(relative) for relative in sorted(audio) if not (audio_root / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} staged audio files missing. First paths: {missing[:5]}")
    for row in rows:
        for field in AUDIO_FIELDS:
            row[field] = str(audio_root / PurePosixPath(row[field]).relative_to(args.source_root))

    args.out.mkdir(parents=True, exist_ok=False)
    output = args.out / "manifest.jsonl"
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    derived = hashlib.sha256(output.read_bytes()).hexdigest()
    (args.out / "manifest.sha256").write_text(derived + "\n")
    (args.out / "train.ids").write_text("\n".join(sorted(train_ids)) + "\n")
    (args.out / "staging.json").write_text(json.dumps({
        "original_manifest_sha256": MANIFEST_SHA, "relocated_manifest_sha256": derived,
        "historical_batch_order_sha256": BATCH_SHA, "audio_root": str(audio_root),
        "rows": len(rows), "audio_files": len(audio),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
