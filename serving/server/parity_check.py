#!/usr/bin/env python3
"""Does the live engine give the same output as the batch engine used for evaluation? (PAD-2 greedy, batch 1.)

Usage (GPU node, MND venv): parity_check.py --mnd M --split split.tsv [--n 5] [--out result.json]"""
import argparse, csv, json, math, os, sys, time
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mnd", required=True); p.add_argument("--split", required=True); p.add_argument("--n", type=int, default=5)
    p.add_argument("--out", default="parity.json"); p.add_argument("--memfrac", type=float, default=0.2)
    a = p.parse_args()
    import torch
    sys.path.insert(0, a.mnd); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    torch.cuda.set_per_process_memory_fraction(a.memfrac)
    import lab.engine as E
    from engines import HibikiEngine, FRAME
    ids = sorted(r["clip_id"] for r in csv.DictReader(open(a.split), delimiter="\t")
                 if r["side"] == "dev" and r["corpus"] in ("indicvoices", "vaani_transcribed"))
    ids = ids[:: len(ids) // a.n][: a.n]
    man = {}
    for line in open(f"{a.mnd}/data200/manifest.jsonl"):
        d = json.loads(line)
        if d["id"] in ids:
            man[d["id"]] = d
    u = f"{a.mnd}/ckpt/_upstream"
    batch = E.Engine(f"{a.mnd}/ckpt/model.safetensors", u, batch_size=1)
    pad, hook0 = batch.tok.pad_id(), batch._hook

    def hook(lg):
        hook0(lg); lg[:, 0, 0, pad] -= 2.0

    batch._hook = hook
    ref = {}
    for i in ids:
        wav = E.load_audio(f"{a.mnd}/data200/{man[i]['audio']}", batch.sr)
        res, _ = batch.run_batch([wav], len(wav) / batch.sr + 10.0, {"preset": "greedy"}, True, 42)
        ref[i] = (wav, res[0])
    del batch
    import gc; gc.collect(); torch.cuda.empty_cache()
    live = HibikiEngine(f"{a.mnd}/ckpt/model.safetensors", f"{u}/mimi.safetensors", f"{u}/tokenizer.model", f"{u}/config.json",
                        pad_penalty=2.0, sampling={"use_sampling": False}, min_conf=0.0, block_early_end=False)
    # rules off: parity is against the batch engine, which has none (the audible tail lives in server.py)
    out = {}
    for i, (wav, b) in ref.items():
        live.start()
        n = math.ceil(len(wav) / FRAME)
        x = np.zeros(n * FRAME, np.float32); x[: len(wav)] = wav
        frames, ended, times = [], False, []
        steps = [x[k * FRAME:(k + 1) * FRAME] for k in range(n)] + [None] + [np.zeros(FRAME, np.float32)] * 340
        for k, s in enumerate(steps):
            t = time.time(); r = live.step(s); times.append(time.time() - t)
            if r is None:
                continue
            if r[1]:
                ended = k >= n
                break
            frames.append(r[0])
        y = np.concatenate(frames) if frames else np.zeros(0, np.float32)
        m = min(len(y), len(b["wav"]))
        out[i] = {"batch_frames": b["frames"], "live_frames": len(frames), "batch_end": b["eos"], "live_ended_after_input": ended,
                  "audio_max_abs_diff": float(np.abs(y[:m] - b["wav"][:m]).max()) if m else None,
                  "audio_same_prefix_s": round(float(np.argmax(np.abs(y[:m] - b["wav"][:m]) > 0.01)) / 24000, 2) if m and (np.abs(y[:m] - b["wav"][:m]) > 0.01).any() else round(m / 24000, 2),
                  "step_ms_p50": round(1000 * float(np.median(times)), 1), "step_ms_max": round(1000 * max(times), 1)}
        print(i, json.dumps(out[i]), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("PARITY_DONE", sum(v["batch_frames"] == v["live_frames"] for v in out.values()), "of", len(out), "same length")


if __name__ == "__main__":
    main()
