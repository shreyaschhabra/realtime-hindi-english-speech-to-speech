#!/usr/bin/env python3
"""Does the live server engine, with its default settings, say the same words as the evaluation decoder?

Reference rows come from pb_decode.py at batch 1, greedy, PAD penalty 2 (with the same adapter). The live engine is
built from server.engine_options(), so what is checked is what the container would run. Frames are fed one by one,
then the input end marker, then silence until the model ends, as server.py does.

Usage (GPU node): parity_ruler.py --root R --ref results_b1.jsonl --data-manifest M.jsonl --audio-root A
                  [--lora adapter.pt] --out parity.json
Pass rule, set before running: same word tokens on every clip and the same end decision."""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--data-manifest", required=True)
    p.add_argument("--audio-root", required=True)
    p.add_argument("--lora")
    p.add_argument("--out", default="parity_ruler.json")
    a = p.parse_args()
    import torch
    import sphn
    from engines import FRAME, SAMPLE_RATE, HibikiEngine
    from server import engine_options

    env = dict(os.environ)
    if a.lora:
        env["LORA_PATH"] = a.lora
    opts = engine_options(env)
    u = f"{a.root}/ckpt/_upstream"
    live = HibikiEngine(f"{a.root}/ckpt/model.safetensors", f"{u}/mimi.safetensors", f"{u}/tokenizer.model",
                        f"{u}/config.json", **opts)
    skip = {0, live.tok.pad_id(), live.tok.eos_id()}
    audio = {}
    for line in open(a.data_manifest, encoding="utf-8"):
        d = json.loads(line)
        audio[d["id"]] = d.get("audio")
    ref = [json.loads(l) for l in open(a.ref, encoding="utf-8") if l.strip()]
    out = {"options": {k: v for k, v in opts.items() if k != "lora_path"}, "adapter": os.path.basename(a.lora) if a.lora else None,
           "clips": {}}
    for row in ref:
        wav, sr = sphn.read(f"{a.audio_root}/{audio[row['id']]}")  # same reading steps as the batch decoder
        if sr != SAMPLE_RATE:
            wav = sphn.resample(wav, sr, SAMPLE_RATE)
        wav = np.ascontiguousarray(wav if wav.ndim == 1 else wav.mean(0), np.float32)
        n = math.ceil(len(wav) / FRAME)
        x = np.zeros(n * FRAME, np.float32)
        x[: len(wav)] = wav
        live.start()
        times, ended_at = [], None
        steps = [x[k * FRAME:(k + 1) * FRAME] for k in range(n)] + [None] + [np.zeros(FRAME, np.float32)] * 340
        for k, s in enumerate(steps):
            t = time.time()
            r = live.step(s)
            times.append(time.time() - t)
            if r is not None and r[1]:
                ended_at = k
                break
        got = [i for i in live.text_ids if i not in skip]
        want = [i for i in row["raw_text_ids"] if i not in skip]
        first_diff = next((j for j, (g, w) in enumerate(zip(got, want)) if g != w), min(len(got), len(want)))
        out["clips"][row["id"]] = {
            "same_words": got == want, "live_tokens": len(got), "ref_tokens": len(want), "same_prefix_tokens": first_diff,
            "live_ended": ended_at is not None, "ref_ended": row.get("eos_step") is not None,
            "live_text": live.tok.decode(got), "ref_text": row.get("text"),
            "live_end_after_input_s": None if ended_at is None else round((ended_at - n) * FRAME / SAMPLE_RATE, 2),
            "step_ms_p50": round(1000 * float(np.median(times)), 1), "step_ms_p95": round(1000 * float(np.percentile(times, 95)), 1),
            "guard": dict(live.guard.counts)}
        print(row["id"], json.dumps({k: v for k, v in out["clips"][row["id"]].items() if not k.endswith("_text")}), flush=True)
    c = out["clips"].values()
    out["same_words"] = sum(v["same_words"] for v in c)
    out["same_end"] = sum(v["live_ended"] == v["ref_ended"] for v in c)
    out["n"] = len(out["clips"])
    out["pass"] = out["same_words"] == out["n"] and out["same_end"] == out["n"]
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"PARITY_DONE same_words {out['same_words']}/{out['n']} same_end {out['same_end']}/{out['n']} pass={out['pass']}")


if __name__ == "__main__":
    main()
