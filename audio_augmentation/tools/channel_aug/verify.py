"""Verify what a chain really does to the audio (measured on the output, not read from the code).

    python -m tools.channel_aug.verify --manifest <jsonl> --audio-root <dir> --out report.json --limit 12

For each condition and severity it reports, per clip then averaged:
  same_length      output has exactly the input length (word times stay valid)
  rolloff_999_hz   frequency below which 99.9% of the energy lies (about 3.6 kHz phone-mic, 7 kHz+ wideband; French lab D-017)
  hf_db            energy above 4.6 kHz relative to total, in dB. A real 8 kHz-sourced file is far below -60 dB there (data-engine #52: a soft
                   resampler or quantisation done AFTER sampling back up leaves a floor that gives the simulation away)
  peak, changed    output peak; whether the clip differs from the input at all
and for noise conditions the active-speech SNR actually reached against the target.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from . import chain as C, profiles as P
    from .augment import read_24k
except ImportError:
    import chain as C, profiles as P
    from augment import read_24k


def hf_db(x, sr=C.SR, f0=4600.0):
    spec = np.abs(np.fft.rfft(x.astype(np.float64))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float(10 * np.log10(spec[f > f0].sum() / (spec.sum() + 1e-30) + 1e-30))


def measure(x, y):
    return {"same_length": len(x) == len(y), "rolloff_999_hz": C.measured_rolloff_hz(y), "hf_db": hf_db(y), "peak": float(np.abs(y).max()),
            "changed": bool(not np.array_equal(x, y))}


def summarise(rows):
    keys = ("rolloff_999_hz", "hf_db", "peak")
    out = {"n": len(rows), "same_length": all(r["same_length"] for r in rows), "changed_frac": float(np.mean([r["changed"] for r in rows]))}
    for k in keys:
        v = [r[k] for r in rows]
        out[k] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--audio-root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--skip-missing-codecs", action="store_true")
    a = ap.parse_args(argv)
    root = a.audio_root or a.manifest.parent
    rows = [json.loads(l) for l in a.manifest.open(encoding="utf-8") if l.strip()][: a.limit]
    xs = {r["id"]: read_24k(root / r["audio"]) for r in rows}
    pool = [x[: C.SR * 20] for x in xs.values()]
    report = {"clips": len(rows), "conditions": {}}
    for cond in P.CONDITIONS:
        if cond in P.PARITY:
            continue
        for sev in (P.SEVERITIES if cond not in P.SINGLE else ("mild",)):
            missing = [c for c in P.codecs_for(cond, sev) if not C.codec_available(c)]
            if missing:
                if not a.skip_missing_codecs:
                    raise SystemExit(f"{cond}/{sev}: missing codec(s) {missing}")
                report["conditions"][f"{cond}/{sev}"] = {"skipped": f"missing codec(s) {missing}"}
                continue
            ms = []
            for cid, x in xs.items():
                rng = np.random.default_rng(C.seed_for(a.seed, cid, cond, sev))
                ch = P.make_chain(cond, sev, rng)
                y, _ = C.apply(x, C.SR, ch, rng, pool)
                m = measure(x, y)
                if ch.noise and ch.snr_db is not None and not ch.nb and not ch.t60 and not ch.dropout_per_s:
                    noise = (y - x)
                    m["snr_target_db"] = ch.snr_db
                    m["snr_achieved_db"] = float(10 * np.log10(C.active_power(x) / ((noise ** 2).mean() + 1e-20)))
                ms.append(m)
            report["conditions"][f"{cond}/{sev}"] = summarise(ms)
            if ms and "snr_achieved_db" in ms[0]:
                report["conditions"][f"{cond}/{sev}"]["snr_error_db_mean_abs"] = float(np.mean([abs(m["snr_achieved_db"] - m["snr_target_db"]) for m in ms]))
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: (v if k != "conditions" else {c: (s.get("skipped") or (s["rolloff_999_hz"]["mean"], s["hf_db"]["mean"])) for c, s in v.items()}) for k, v in report.items()}, indent=1)[:6000])


if __name__ == "__main__":
    main()
