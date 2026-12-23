"""Named stress conditions, each with three severities. A condition says WHAT is degraded (a real-world situation), the severity says how hard.

Condition                Situation                                                          Source of the recipe
clean                    untouched control                                                   -
nb_matched               real IndicVoices-style 8 kHz source: plain sampling, fitted tilt     data-engine #52 matched_chain
pstn_g711                landline / IVR: 300-3400 Hz + G.711 mu-law or A-law                  French lab D-009, Sooraj
mobile_amr               mobile call: 300-3400 Hz + AMR-NB 12.2 / 7.95 / 4.75 kbps           Sooraj phone401 (real libopencore codec)
voip_opus                VoIP app: narrowband Opus 12 / 8 / 6 kbps + packet loss with PLC     data-engine simulate.py codecs
low_bitrate              old trunk: G.726 ADPCM 40 / 32 / 16 kbps                              data-engine simulate.py codecs
noisy_wideband           clean mic, noisy place: street / pink / hum (no background voices)                 data-engine noise kinds
noisy_phone              mobile call from a noisy place (10 dB is Parth's "noisy call")        Parth channel.py + Sooraj
reverb_farfield          far from the mic in a room (T60 0.3 / 0.6 / 0.9 s)                   data-engine room()
speakerphone             room + narrowband Opus + street noise + loudspeaker compression             combination
level_extremes           very quiet speaker or hot mic that clips                              gain range widened
sooraj_phone             Sooraj's phone401 chain, command for command (parity with his numbers) phone401/build_phone401.py
parth_noisy_call         300-3400 Hz, 8 kHz, no codec, coloured noise at 10 dB                  Parth channel.py
"""
from __future__ import annotations

import numpy as np

from .chain import Chain

SEVERITIES = ("mild", "medium", "severe")
SNR = (20.0, 10.0, 5.0)
SNR_PHONE = (15.0, 10.0, 5.0)
T60 = (0.3, 0.6, 0.9)
AMR = ("amr-12.2", "amr-7.95", "amr-4.75")
OPUS = ("opus-12", "opus-8", "opus-6")
G726 = ("g726-40", "g726-32", "g726-16")
DROP = (0.2, 0.5, 1.0)
GAIN = (3.0, 8.0, 14.0)
BAND_PSTN = (300.0, 3400.0)

CONDITIONS = ("clean", "nb_matched", "pstn_g711", "mobile_amr", "voip_opus", "low_bitrate", "noisy_wideband", "noisy_phone",
              "reverb_farfield", "speakerphone", "level_extremes", "sooraj_phone", "parth_noisy_call")
PARITY = ("sooraj_phone",)      # copies of other people's chains, run as they are, severity ignored
# THE LOCKED SET (3 Dec 2026, user decision): the only (condition, severity) cells the pipeline writes by default, and the corpora each applies to.
# A corpora entry is a tuple of source-corpus name PREFIXES; None = every corpus. Removed by decision: hard_phone (all), noisy_phone/severe,
# noisy_phone/medium for IndicVoices (and every non-synthetic corpus). Babble (background voices) never exists.
LOCKED = (
    ("nb_matched", "medium", None),
    ("pstn_g711", "mild", None),
    ("pstn_g711", "severe", None),
    ("mobile_amr", "medium", None),
    ("mobile_amr", "severe", None),
    ("noisy_wideband", "mild", None),
    ("noisy_wideband", "medium", None),
    ("noisy_wideband", "severe", None),
    ("noisy_phone", "medium", ("synthetic",)),
    ("reverb_farfield", "medium", None),
)
# THE LOCKED MIX (3 Dec 2026, v3): in `--mode mix` each clip gets exactly ONE cell, drawn deterministically from its id, with these probabilities.
# Two tables because the user set different untouched shares: synthetic clips are untouched only 20% of the time (they are clean TTS, so they get the most
# realism), IndicVoices and every other real corpus 30% (real recordings already carry natural channel and noise). Heavy degradation stays rare:
# noisy_wideband/medium (10 dB) is 6% (user: below 10%), severe cells are 2-4% each and 8-10% together. noisy_phone/medium exists only in the synthetic table.
MIX_SYNTHETIC = (
    ("clean", None, 0.20),
    ("nb_matched", "medium", 0.14),
    ("pstn_g711", "mild", 0.12),
    ("pstn_g711", "severe", 0.04),
    ("mobile_amr", "medium", 0.10),
    ("mobile_amr", "severe", 0.04),
    ("noisy_wideband", "mild", 0.12),
    ("noisy_wideband", "medium", 0.06),
    ("noisy_wideband", "severe", 0.02),
    ("noisy_phone", "medium", 0.08),
    ("reverb_farfield", "medium", 0.08),
)
MIX_REAL = (
    ("clean", None, 0.30),
    ("nb_matched", "medium", 0.15),
    ("pstn_g711", "mild", 0.11),
    ("pstn_g711", "severe", 0.03),
    ("mobile_amr", "medium", 0.09),
    ("mobile_amr", "severe", 0.03),
    ("noisy_wideband", "mild", 0.12),
    ("noisy_wideband", "medium", 0.06),
    ("noisy_wideband", "severe", 0.02),
    ("reverb_farfield", "medium", 0.09),
)
MIX = {"synthetic": MIX_SYNTHETIC, "real": MIX_REAL}


def assign_cell(seed, clip_id, is_synthetic):
    """The (condition, severity) one clip gets in mix mode ('clean', None = untouched). Deterministic in (seed, id). is_synthetic picks the table."""
    import hashlib
    u = int(hashlib.blake2b(f"{seed}:mix:{clip_id}".encode("utf-8"), digest_size=8).hexdigest(), 16) / 2 ** 64
    acc = 0.0
    for cond, sev, p in (MIX_SYNTHETIC if is_synthetic else MIX_REAL):
        acc += p
        if u < acc:
            return cond, sev
    return "clean", None


SINGLE = ("clean", "sooraj_phone", "parth_noisy_call")   # conditions with no severity levels


def _j(rng, v, spread):
    return float(v + rng.uniform(-spread, spread))


def make_chain(name, severity, rng):
    s = SEVERITIES.index(severity)
    pn = ("street", "pink")
    if name == "clean":
        return Chain()
    if name == "nb_matched":
        d = float(rng.uniform(4000.0, 4300.0))
        codec = str(rng.choice(["g711u", "g711a", "g726-32"])) if rng.random() < (0.0, 0.25, 0.5)[s] else None
        return Chain(nb=True, down_cutoff=d, up_cutoff=d + 200.0, band=None, codec=codec, tilt_scale=float(rng.uniform(0.7, 1.3)),
                     gain_db=float(rng.uniform(-3.0, 3.0)))
    if name == "pstn_g711":
        # severe uses a 2.9 kHz upper edge like the real Gram Vaani telephone clips (2.5-2.9 kHz, French lab README)
        return Chain(nb=True, band=(300.0, (3400.0, 3400.0, 2900.0)[s]), codec=str(rng.choice(["g711u", "g711a"])), line_snr_db=(None, 35.0, 28.0)[s],
                     gain_db=_j(rng, 0, GAIN[s] / 2))
    if name == "mobile_amr":
        return Chain(nb=True, band=BAND_PSTN, codec=AMR[s], gain_db=_j(rng, 0, GAIN[s] / 2))
    if name == "voip_opus":
        return Chain(nb=True, band=BAND_PSTN, codec=OPUS[s], dropout_per_s=DROP[s], plc="repeat" if s < 2 else "zero")
    if name == "low_bitrate":
        return Chain(nb=True, band=BAND_PSTN, codec=G726[s], line_snr_db=(None, 35.0, 25.0)[s])
    if name == "noisy_wideband":
        return Chain(noise=str(rng.choice(["street", "pink", "hum"])), snr_db=_j(rng, SNR[s], 2.0))
    if name == "noisy_phone":
        return Chain(nb=True, band=BAND_PSTN, codec=AMR[min(s + 0, 2)] if s else "g711u", noise=str(rng.choice(pn)),
                     snr_db=_j(rng, SNR_PHONE[s], 2.0))
    if name == "reverb_farfield":
        return Chain(t60=_j(rng, T60[s], 0.05), noise="pink", snr_db=_j(rng, 25.0 - 5 * s, 2.0), compress=(0.0, 1.5, 2.5)[s])
    if name == "speakerphone":
        return Chain(t60=_j(rng, (0.3, 0.5, 0.8)[s], 0.05), nb=True, band=(150.0, 3800.0), codec=OPUS[s], noise="street",
                     snr_db=_j(rng, (20.0, 12.0, 8.0)[s], 2.0), compress=(1.0, 2.0, 3.0)[s])
    if name == "parth_noisy_call":      # Parth channel.py: 300-3400 Hz, 8 kHz, no codec, coloured noise at 10 dB (severity ignored)
        return Chain(nb=True, band=BAND_PSTN, codec=None, line_snr_db=10.0, line_noise="ar1")
    if name == "level_extremes":
        quiet = rng.random() < 0.5
        g = float(rng.uniform(-35.0, -25.0)) if quiet else 0.0
        return Chain(gain_db=g, drive_db=0.0 if quiet else (6.0, 12.0, 20.0)[s])
    raise ValueError(f"unknown condition {name}")


def codecs_for(name, severity):
    """Every codec a (condition, severity) cell can draw, found by sampling its chain, so missing codecs fail before any audio is written."""
    out = set()
    if name in PARITY:
        return out
    for i in range(60):
        ch = make_chain(name, severity, np.random.default_rng(i))
        if ch.codec:
            out.add(ch.codec)
    return out
