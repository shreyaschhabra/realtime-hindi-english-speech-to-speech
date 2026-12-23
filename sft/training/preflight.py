"""CPU checks for the frozen SFT input and its approved split lists."""

import hashlib
import json


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_hash(path, expected):
    actual = sha256(path)
    if actual != expected.lower():
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {actual}")
    return actual


def validate_model_config(path):
    config = json.loads(path.read_bytes())
    expected = {
        "card": 2048,
        "text_card": 48000,
        "existing_text_padding_id": 3,
        "n_q": 32,
        "dep_q": 16,
        "delays": [0, 0, *([2] * 15), 0, *([2] * 15)],
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"{path}: expected {key}={value}, got {config.get(key)}")


def read_ids(path):
    content = path.read_bytes()
    ids = {
        line.strip()
        for line in content.decode("utf-8").splitlines()
        if line.strip()
    }
    if not ids:
        raise ValueError(f"{path}: empty ID list")
    return ids, hashlib.sha256(content).hexdigest()


def read_manifest(path, expected_hash, train_ids_path, exclude_ids_paths, max_frames):
    """Validate the bytes being consumed, including ID membership and target boundaries."""
    approved, train_hash = read_ids(train_ids_path)
    excluded = set()
    exclusions = []
    for file in exclude_ids_paths:
        ids, digest = read_ids(file)
        excluded.update(ids)
        exclusions.append({"path": str(file), "sha256": digest})
    rows = []
    seen = set()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line_no, line in enumerate(stream, start=1):
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            clip_id = row.get("id")
            if not isinstance(clip_id, str) or not clip_id or clip_id != clip_id.strip():
                raise ValueError(f"{path}:{line_no}: invalid clip ID")
            if clip_id in seen:
                raise ValueError(f"{path}:{line_no}: duplicate clip ID {clip_id!r}")
            if clip_id not in approved or clip_id in excluded:
                raise ValueError(f"{path}:{line_no}: {clip_id!r} is not eligible to train")
            validate_row(row, max_frames)
            rows.append(row)
            seen.add(clip_id)
    if not rows:
        raise ValueError(f"{path}: empty training manifest")
    actual = digest.hexdigest()
    if actual != expected_hash.lower():
        raise ValueError(f"{path}: expected SHA-256 {expected_hash}, got {actual}")
    return rows, {
        "manifest": {"path": str(path), "sha256": actual, "rows": len(rows)},
        "train_ids": {"path": str(train_ids_path), "sha256": train_hash},
        "exclude_ids": exclusions,
    }


def validate_row(row, max_frames):
    clip_id = row["id"]
    eos = row.get("earliest_output_eos_frame")
    if type(eos) is not int or not 1 <= eos < max_frames:
        raise ValueError(f"{clip_id}: invalid length or clip exceeds the frame budget")
    tokens = row.get("text_ids")
    if (
        not isinstance(tokens, list)
        or len(tokens) != eos + 1
        or tokens[-1] != 2
        or tokens.count(2) != 1
        or any(type(token) is not int or not 0 <= token < 48000 for token in tokens)
        or not any(token > 3 for token in tokens)
    ):
        raise ValueError(f"{clip_id}: invalid text targets or EOS")
    for field in ("Hindi_audio", "scheduled_audio"):
        if not isinstance(row.get(field), str) or not row[field]:
            raise ValueError(f"{clip_id}: missing {field}")
    words = row.get("target_words")
    if not isinstance(words, list) or not words:
        raise ValueError(f"{clip_id}: missing scheduled word times")
    previous_start = previous_end = 0
    for word in words:
        if not isinstance(word, dict):
            raise ValueError(f"{clip_id}: invalid target word")
        start, end = word.get("start_sample"), word.get("end_sample")
        if (
            type(start) is not int
            or type(end) is not int
            or not previous_start <= start < end <= (eos + 1) * 1920
            or end < previous_end
        ):
            raise ValueError(f"{clip_id}: invalid scheduled word boundary")
        previous_start, previous_end = start, end
