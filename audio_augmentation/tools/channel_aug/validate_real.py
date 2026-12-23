"""Do our simulated phone chains look like REAL narrowband speech? (the data-engine #52 question, rerun on the clips we have)

    python -m tools.channel_aug.validate_real --manifest <data200/manifest.jsonl> --audio-root <data200 dir> --out report.json

Real narrowband clips = clips of the set whose measured 99.9% roll-off is below 4.6 kHz (an 8 kHz-sourced file). Wideband clips = the rest.
Each chain is applied to the wideband clips; the long-term spectrum (dB per 200 Hz bin, 0-4.6 kHz, each clip level-normalised) of the result
is compared with the real narrowband spectrum: mean absolute dB difference per bin (lower = more alike), plus the worst bin.
This is a spectral-shape screen, not the classifier test of #52; a chain that is far from real here will not pass that test either.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal

try:
    from . import chain as C, profiles as P
    from .augment import read_24k
except ImportError:
    import chain as C, profiles as P
    from augment import read_24k

EDGES = np.arange(0, 4800, 200.0)


def ltas(x):
    """Long-term average spectrum in dB per 200 Hz bin, level-normalised to its own 300-3000 Hz mean (Welch, 24 kHz)."""
    f, p = signal.welch(x.astype(np.float64), C.SR, nperseg=2048)
    db = np.array([10 * np.log10(p[(f >= lo) & (f < lo + 200)].mean() + 1e-20) for lo in EDGES])
    return db - db[(EDGES >= 300) & (EDGES < 3000)].mean()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--audio-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scan", type=int, default=1500)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--min-seconds", type=float, default=4.0)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in a.manifest.open(encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("duration", 99) >= a.min_seconds][: a.scan]
    real, wide = [], []
    for r in rows:
        try:
            x = read_24k(a.audio_root / r["audio"])[: C.SR * 20]
        except Exception:
            continue
        (real if C.measured_rolloff_hz(x) < 4600 else wide).append((r["id"], x))
    real, wide = real[: a.n], wide[: a.n]
    print(f"scanned {len(rows)} clips: {len(real)} real narrowband used, {len(wide)} wideband used", flush=True)
    if len(real) < 10:
        raise SystemExit("too few real narrowband clips in the scan to compare against")
    R = np.mean([ltas(x) for _, x in real], axis=0)
    pool = [x for _, x in wide[:20]]
    out = {"real_narrowband_clips": len(real), "wideband_clips": len(wide), "real_ltas_db": R.round(1).tolist(), "chains": {}}

    def score(name, ys):
        S = np.mean([ltas(y) for y in ys], axis=0)
        d = np.abs(S - R)[EDGES < 4400]
        out["chains"][name] = {"mean_abs_db": float(d.mean()), "worst_bin_db": float(d.max()), "worst_bin_hz": float(EDGES[np.argmax(np.abs(S - R)[: len(d)])]),
                               "ltas_db": S.round(1).tolist()}
        print(f"{name:28s} mean |dB diff| {d.mean():5.2f}   worst {d.max():5.1f} dB at {EDGES[np.argmax(np.abs(S - R)[: len(d)])]:.0f} Hz", flush=True)

    score("wideband (no chain)", [x for _, x in wide])
    for cond, sev in (("nb_matched", "mild"), ("nb_matched", "severe"), ("pstn_g711", "mild"), ("mobile_amr", "medium"), ("voip_opus", "medium"), ("low_bitrate", "medium")):
        if any(not C.codec_available(c) for c in P.codecs_for(cond, sev)):
            continue
        ys = []
        for cid, x in wide:
            rng = np.random.default_rng(C.seed_for(1, cid, cond, sev))
            y, _ = C.apply(x, C.SR, P.make_chain(cond, sev, rng), rng, pool)
            ys.append(y)
        score(f"{cond}/{sev}", ys)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
