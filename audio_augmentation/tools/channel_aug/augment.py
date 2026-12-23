"""Build stress sets: take clean clips (synthetic or IndicVoices), write the same clips through each stress condition.

    python -m tools.channel_aug.augment --manifest <dir>/manifest.jsonl --audio-root <dir> --out <out> \
        --conditions all --severities mild,medium,severe --limit 200

Input manifest: JSON lines with `id` and `audio` (path relative to --audio-root; default = the manifest's folder).
Output, one folder per (condition, severity), in the SAME layout Sooraj's phone401 uses so eval_ckpt/--root works unchanged:
    <out>/<condition>__<severity>/data200/manifest.jsonl     the original rows, ids and audio paths unchanged
    <out>/<condition>__<severity>/data200/<audio path>       24 kHz mono 16-bit WAV, same length as the source
    <out>/<condition>__<severity>/augment_log.jsonl          per clip: seed, chain parameters, measured roll-off/peak, changed flag
Outputs are deterministic and resumable (existing files are skipped). Never writes next to the sources.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    from . import chain as C
    from . import profiles as P
    from . import lock as L
except ImportError:                                            # run as a script from this folder
    import chain as C
    import profiles as P
    import lock as L


def corpus_of(row):
    s = row.get("source")
    s = s if isinstance(s, dict) else (s[0] if isinstance(s, list) and s and isinstance(s[0], dict) else {})
    return str(s.get("corpus", ""))


def corpus_class(row, forced=None):
    """'synthetic' or 'real' (IndicVoices and every other real corpus). Taken from source.corpus unless forced with --corpus-class; a clip with no corpus
    and no forced class is an error: guessing would silently give a real clip the synthetic table or the reverse."""
    if forced in ("synthetic", "real"):
        return forced
    c = corpus_of(row)
    if not c:
        raise SystemExit(f"clip {row.get('id')} has no source.corpus; pass --corpus-class synthetic or real")
    return "synthetic" if c.startswith("synthetic") else "real"


def allowed(row, prefixes, forced=None):
    if prefixes is None:
        return True
    assert prefixes == ("synthetic",), prefixes
    return corpus_class(row, forced) == "synthetic"


def read_24k(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != C.SR:
        x = C.resample(x, sr, C.SR)
    return np.ascontiguousarray(x, dtype=np.float32)


def write_wav(path, y):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), np.clip(np.round(y * 32768.0), -32768, 32767).astype("<i2"), C.SR, subtype="PCM_16")
    os.replace(tmp, path)


def run_one(row, root, out, cond, sev, seed, pool):
    cid = row["id"]
    dst = out / "data200" / row["audio"]
    if dst.exists():
        return {"id": cid, "status": "skip"}
    x = read_24k(root / row["audio"])
    if cond == "clean":
        y, info, params, s_used = x, {"rolloff_999_hz": C.measured_rolloff_hz(x), "peak": float(np.abs(x).max())}, {}, 0
    elif cond == "sooraj_phone":
        y, name = C.sooraj_phone(x, cid)
        info = {"codec": name, "rolloff_999_hz": C.measured_rolloff_hz(y), "peak": float(np.abs(y).max())}
        params, s_used = {"source": "phone401 build_phone401.py", "codec": name}, 0
    else:
        s_used = C.seed_for(seed, cid, cond, sev)
        rng = np.random.default_rng(s_used)
        ch = P.make_chain(cond, sev, rng)
        y, info = C.apply(x, C.SR, ch, rng, pool)
        params = ch.describe()
    assert len(y) == len(x) and np.isfinite(y).all(), cid
    write_wav(dst, y)
    return {"id": cid, "status": "ok", "condition": cond, "severity": sev, "seed": s_used, "params": params, **info, "n": len(x)}


def run_mix(a, rows, root):
    """Locked mix: one output set with ALL clips; each clip goes through the single cell P.assign_cell draws for it (or stays clean)."""
    if a.unlocked or a.conditions != "locked" or a.parity:
        sys.exit("mix mode is locked to P.MIX: no --unlocked, --conditions or --parity (use --mode grid for those)")
    problems = L.check()
    if problems:
        sys.exit("pipeline lock broken: " + "; ".join(problems))
    for cond, sev in sorted({(c, sv) for t in P.MIX.values() for c, sv, _p in t if c != "clean"}):
        missing = sorted(c for c in P.codecs_for(cond, sev) if not C.codec_available(c))
        if missing:
            sys.exit(f"{cond}/{sev}: codec(s) {missing} unavailable in {C.ffmpeg_path()}; mix mode needs all of them (CHAN_FFMPEG=<ffmpeg with libopencore_amrnb>)")
    assign = {r["id"]: P.assign_cell(a.seed, r["id"], corpus_class(r, a.corpus_class) == "synthetic") for r in rows}
    est_gb = sum((r.get("duration") or 25.0) * 48000 for r in rows) / 1e9
    free_gb = shutil.disk_usage(a.out.parent if a.out.parent.exists() else Path("/")).free / 1e9
    print(f"mix: {len(rows)} clips = {est_gb:.1f} GB estimated, {free_gb:.1f} GB free", flush=True)
    if est_gb > a.max_gb or est_gb > 0.8 * free_gb:
        sys.exit("refusing: estimate above --max-gb or 80% of free space; use --limit")
    if str(a.out).startswith("/mnt/localssd"):
        print("WARNING: writing to the team localssd; the watchdog kills the holder near 489 GB. Prefer /home.", flush=True)
    out = a.out / "mix"
    (out / "data200").mkdir(parents=True, exist_ok=True)

    def one(r):
        cond, sev = assign[r["id"]]
        res = run_one(r, root, out, cond, sev or "-", a.seed, None)
        res["cell"] = f"{cond}/{sev}" if sev else "clean"
        return res

    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(one, rows))
    with (out / "data200" / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {}
    with (out / "augment_log.jsonl").open("a", encoding="utf-8") as f:
        for r in res:
            counts[r["cell"]] = counts.get(r["cell"], 0) + 1
            if r["status"] == "ok":
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (a.out / "RUN.json").write_text(json.dumps({"lock": L.state()["version"], "mode": "mix", "corpus_class": a.corpus_class or "from source.corpus", "seed": a.seed, "clips": len(rows),
                                                "probabilities": {k: [[c, s, p] for c, s, p in t] for k, t in P.MIX.items()}, "realised_counts": counts}, indent=1))
    print("realised:", {k: f"{v / len(rows):.1%}" for k, v in sorted(counts.items())}, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--audio-root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", default="locked", help="'locked' (default) = the locked set; or a comma list, which needs --unlocked unless it is parity")
    ap.add_argument("--severities", default=",".join(P.SEVERITIES))
    ap.add_argument("--mode", choices=("mix", "grid"), default="mix",
                    help="mix (default): ONE set, every clip gets one cell drawn with the locked probabilities (P.MIX). grid: every clip through every locked cell, one folder per cell")
    ap.add_argument("--parity", default="", help="grid mode only: extra reference chains run as they are: sooraj_phone, parth_noisy_call")
    ap.add_argument("--corpus-class", choices=("synthetic", "real"), default=None,
                    help="force every clip in this manifest to the synthetic or the real (IndicVoices etc.) mix table; default: read source.corpus of each clip, error if missing")
    ap.add_argument("--unlocked", action="store_true", help="experiment outside the locked set; outputs go to <out>/UNLOCKED and the lock check is skipped")
    ap.add_argument("--ids", type=Path, help="text file of ids to keep")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--skip-missing-codecs", action="store_true", help="skip (and say so) cells whose codec this ffmpeg lacks, e.g. AMR")
    ap.add_argument("--max-gb", type=float, default=20.0, help="refuse to write more than this (24 kHz 16-bit = 48 kB/s)")
    a = ap.parse_args(argv)

    root = a.audio_root or a.manifest.parent
    rows = [json.loads(l) for l in a.manifest.open(encoding="utf-8") if l.strip()]
    if a.ids:
        keep = {l.strip() for l in a.ids.open() if l.strip()}
        rows = [r for r in rows if r["id"] in keep]
    if a.limit:
        rows = rows[: a.limit]
    parity = [c for c in a.parity.split(",") if c]
    for c in parity:
        if c not in ("sooraj_phone", "parth_noisy_call"):
            sys.exit(f"unknown parity chain {c}")
    if a.mode == "mix":
        return run_mix(a, rows, root)
    if a.conditions == "locked":
        cells = [(c, sv, k) for c, sv, k in P.LOCKED] + [(c, "-", None) for c in parity]
    else:
        if not a.unlocked:
            sys.exit("explicit --conditions needs --unlocked (the pipeline is locked to P.LOCKED)")
        conds = list(P.CONDITIONS if a.conditions == "all" else a.conditions.split(","))
        for c in conds:
            if c not in P.CONDITIONS:
                sys.exit(f"unknown condition {c}")
        sevs = a.severities.split(",")
        cells = [(c, "-" if c in P.SINGLE else sv, None) for c in conds for sv in (sevs if c not in P.SINGLE else ["-"])]
    if not a.unlocked:
        problems = L.check()
        if problems:
            sys.exit("pipeline lock broken: " + "; ".join(problems) + " (python -m tools.channel_aug.lock to see; --unlocked to experiment)")
    else:
        a.out = a.out / "UNLOCKED"
    conds = [c for c, _, _ in cells]
    avail = {}
    kept = []
    for cond, sev, _k in cells:
        need = P.codecs_for(cond, sev if sev != "-" else "medium")
        missing = sorted(c for c in need if not avail.setdefault(c, C.codec_available(c)))
        if missing and not a.skip_missing_codecs:
            sys.exit(f"{cond}/{sev}: codec(s) {missing} unavailable in {C.ffmpeg_path()}; use CHAN_FFMPEG=<ffmpeg with libopencore_amrnb> or --skip-missing-codecs")
        if missing:
            print(f"SKIPPING {cond}/{sev}: missing codec(s) {missing}", flush=True)
        else:
            kept.append((cond, sev, _k))
    cells = kept
    est = 0.0
    for cond, sev, k in cells:
        for r in rows:
            if allowed(r, k, a.corpus_class):
                est += (r.get("duration") or 25.0) * 48000
    est_gb = est / 1e9
    free_gb = shutil.disk_usage(a.out.parent if a.out.parent.exists() else Path("/")).free / 1e9
    print(f"{len(rows)} clips, {len(cells)} cells = {est_gb:.1f} GB estimated, {free_gb:.1f} GB free", flush=True)
    if est_gb > a.max_gb or est_gb > 0.8 * free_gb:
        sys.exit("refusing: estimate above --max-gb or 80% of free space; use --limit / fewer conditions")
    if str(a.out).startswith("/mnt/localssd"):
        print("WARNING: writing to the team localssd; the watchdog kills the holder near 489 GB. Prefer /home.", flush=True)

    pool = None   # babble (background voices) was removed on purpose
    for cond, sev, k in cells:
        sev_name = sev if sev != "-" else "na"
        out = a.out / f"{cond}__{sev_name}"
        (out / "data200").mkdir(parents=True, exist_ok=True)
        sel = [r for r in rows if allowed(r, k, a.corpus_class)]
        with ThreadPoolExecutor(a.jobs) as ex:
            res = list(ex.map(lambda r: run_one(r, root, out, cond, sev if sev != "-" else "medium", a.seed, pool), sel))
        with (out / "data200" / "manifest.jsonl").open("w", encoding="utf-8") as f:
            for r in sel:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (out / "augment_log.jsonl").open("a", encoding="utf-8") as f:
            for r in res:
                if r["status"] == "ok":
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{cond}/{sev_name}{' (only ' + '/'.join(k) + ')' if k else ''}: {len(sel)} clips, ok {sum(r['status'] == 'ok' for r in res)}, skipped {sum(r['status'] == 'skip' for r in res)}", flush=True)
    (a.out / "RUN.json").write_text(json.dumps({"lock": None if a.unlocked else L.state()["version"], "seed": a.seed, "unlocked": a.unlocked,
                                                "cells": [[c, sv, list(k) if k else None] for c, sv, k in cells], "clips": len(rows)}, indent=1))


if __name__ == "__main__":
    main()
