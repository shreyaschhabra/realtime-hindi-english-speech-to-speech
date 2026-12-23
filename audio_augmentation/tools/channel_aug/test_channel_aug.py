import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from . import chain as C
from . import profiles as P
from . import verify as V
from . import augment as A


def speechlike(seconds=6.0, seed=1):
    """Syllable-like bursts of harmonics (voiced) with silences, 24 kHz, enough high-frequency content to test band limits."""
    rng = np.random.default_rng(seed)
    n = int(C.SR * seconds)
    t = np.arange(n) / C.SR
    y = np.zeros(n, np.float32)
    pos = 0
    while pos < n:
        d = int(C.SR * rng.uniform(0.12, 0.3))
        f0 = rng.uniform(100, 220)
        seg = sum(np.sin(2 * np.pi * f0 * k * t[:d]) / k for k in range(1, 40)) * np.hanning(d)
        y[pos:pos + d] += (seg * 0.2).astype(np.float32)[: n - pos]
        pos += d + int(C.SR * rng.uniform(0.05, 0.25))
    y += 0.002 * rng.standard_normal(n).astype(np.float32)
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


def has(codec):
    return C.codec_available(codec)


class Basics(unittest.TestCase):
    def test_every_condition_keeps_length_and_is_finite(self):
        x = speechlike()
        for cond in P.CONDITIONS:
            if cond in P.PARITY:
                continue
            for sev in P.SEVERITIES:
                if any(not has(c) for c in P.codecs_for(cond, sev)):
                    continue
                rng = np.random.default_rng(3)
                y, info = C.apply(x, C.SR, P.make_chain(cond, sev, rng), rng, None)
                self.assertEqual(len(y), len(x), (cond, sev))
                self.assertTrue(np.isfinite(y).all(), (cond, sev))
                self.assertLessEqual(float(np.abs(y).max()), 1.0)

    def test_clean_is_bit_exact(self):
        x = (np.round(speechlike() * 32768) / 32768).astype(np.float32)
        rng = np.random.default_rng(0)
        y, _ = C.apply(x, C.SR, P.make_chain("clean", "mild", rng), rng)
        self.assertTrue(np.array_equal(x, y))

    def test_deterministic(self):
        x = speechlike()
        outs = []
        for _ in range(2):
            rng = np.random.default_rng(C.seed_for(1, "a", "nb_matched", "medium"))
            outs.append(C.apply(x, C.SR, P.make_chain("nb_matched", "medium", rng), rng)[0])
        self.assertTrue(np.array_equal(*outs))

    def test_seed_differs_across_clips_and_conditions(self):
        self.assertNotEqual(C.seed_for(1, "a", "c", "mild"), C.seed_for(1, "b", "c", "mild"))
        self.assertNotEqual(C.seed_for(1, "a", "c", "mild"), C.seed_for(1, "a", "d", "mild"))


class Physics(unittest.TestCase):
    def test_noise_reaches_the_requested_active_speech_snr(self):
        x = speechlike()
        for kind in ("white", "pink", "brown", "hum", "street", "ar1"):
            for snr in (20.0, 10.0, 5.0):
                rng = np.random.default_rng(5)
                y = C.add_noise(x, snr, C.make_noise(kind, len(x), C.SR, rng))
                got = 10 * np.log10(C.active_power(x) / ((y - x) ** 2).mean())
                self.assertAlmostEqual(got, snr, delta=0.3, msg=(kind, snr))

    def test_no_condition_uses_background_voices(self):
        for cond in P.CONDITIONS:
            if cond in P.PARITY:
                continue
            for sev in P.SEVERITIES:
                for i in range(40):
                    ch = P.make_chain(cond, sev, np.random.default_rng(i))
                    self.assertNotEqual(ch.noise, "babble", (cond, sev))
        with self.assertRaises(ValueError):
            C.make_noise("babble", 1000, C.SR, np.random.default_rng(0))

    def test_room_reverb_time(self):
        for t60 in (0.3, 0.6, 0.9):
            imp = np.zeros(C.SR * 2, np.float32)
            imp[0] = 1.0
            ir = C.room(imp, C.SR, t60, np.random.default_rng(1))
            e = np.cumsum((ir[::-1] ** 2))[::-1]
            db = 10 * np.log10(e / e[0] + 1e-30)
            i5, i35 = int(np.argmax(db < -5)), int(np.argmax(db < -35))
            est = 2.0 * (i35 - i5) / C.SR            # time for a 30 dB drop, doubled = T60
            self.assertAlmostEqual(est, t60, delta=0.3 * t60)

    def test_matched_narrowband_has_nothing_above_the_8khz_source_band(self):
        x = speechlike()
        for seed in range(4):
            rng = np.random.default_rng(seed)
            y, info = C.apply(x, C.SR, P.make_chain("nb_matched", "mild", rng), rng)
            self.assertLess(info["rolloff_999_hz"], 4600)
            self.assertLess(V.hf_db(y), -45.0)

    def test_pstn_band_edges(self):
        x = speechlike()
        def low_db(ch):
            y, _ = C.apply(x, C.SR, ch, np.random.default_rng(1))
            spec = np.abs(np.fft.rfft(y.astype(np.float64))) ** 2
            f = np.fft.rfftfreq(len(y), 1 / C.SR)
            return 10 * np.log10(spec[f < 200].sum() / spec.sum() + 1e-30), C.measured_rolloff_hz(y)
        plain, _ = low_db(C.Chain(nb=True, band=None))
        banded, roll = low_db(C.Chain(nb=True, band=(300.0, 3400.0)))
        self.assertLess(banded, plain - 6.0)           # the 300 Hz high-pass takes at least 6 dB more out below 200 Hz than plain 8 kHz sampling
        self.assertLess(roll, 3700)

    def test_tilt_works_at_24khz_and_keeps_loudness(self):
        x = speechlike()
        y = C.eq_filter(x, np.asarray(C.EQ_DB), C.SR)
        self.assertEqual(len(y), len(x))
        spec_x = np.abs(np.fft.rfft(x)); spec_y = np.abs(np.fft.rfft(y))
        f = np.fft.rfftfreq(len(x), 1 / C.SR)
        hi = (f > 3000) & (f < 4000)
        self.assertLess(spec_y[hi].sum() / spec_x[hi].sum(), 0.6)      # the fitted tilt is 7-14 dB down around 3-4 kHz

    def test_dropouts(self):
        x = np.ones(C.SR * 10, np.float32)
        y = C.dropouts(x, C.SR, 2.0, np.random.default_rng(2))
        runs = np.diff(np.r_[0, (y == 0).astype(int), 0])
        self.assertGreater((runs == 1).sum(), 8)
        z = C.dropouts(speechlike(10), C.SR, 2.0, np.random.default_rng(2), plc="repeat")
        self.assertEqual(len(z), C.SR * 10)

    def test_hot_mic_clips_before_the_phone_path(self):
        x = speechlike()
        rng = np.random.default_rng(1)
        y, info = C.apply(x, C.SR, C.Chain(nb=True, band=(300.0, 3400.0), drive_db=12.0), rng)
        self.assertLess(V.hf_db(y), -45.0)                              # clipping harmonics were band-limited away like in a real call


class ResearchItems(unittest.TestCase):
    """One test per research finding that the chains claim to include (see tools/channel_aug/TRACEABILITY.md)."""

    def test_sharp_resampler_stopband(self):               # data-engine #52: stopband below -90 dB, otherwise the simulation gives itself away
        t = np.arange(C.SR * 2) / C.SR
        tone = (0.5 * np.sin(2 * np.pi * 5200 * t)).astype(np.float32)        # above the 4 kHz Nyquist of 8 kHz sampling
        y = C.resample(C.resample(tone, C.SR, 8000, 3900.0), 8000, C.SR, 4100.0)
        self.assertLess(20 * np.log10(np.abs(y[2000:-2000]).max() / 0.5 + 1e-12), -80.0)

    def test_matched_channel_parameters(self):             # plain 8 kHz sampling, cut-offs 4.0-4.3 kHz, tilt 0.7-1.3, level jitter +-3 dB
        for i in range(30):
            ch = P.make_chain("nb_matched", "medium", np.random.default_rng(i))
            self.assertIsNone(ch.band)
            self.assertTrue(4000 <= ch.down_cutoff <= 4300 and abs(ch.up_cutoff - ch.down_cutoff - 200) < 1e-6)
            self.assertTrue(0.7 <= ch.tilt_scale <= 1.3 and -3.0 <= ch.gain_db <= 3.0)

    def test_pstn_is_300_3400_with_g711(self):             # French lab D-009 / Sooraj
        ch = P.make_chain("pstn_g711", "mild", np.random.default_rng(0))
        self.assertEqual((ch.band, ch.nb), ((300.0, 3400.0), True))
        self.assertIn(ch.codec, ("g711u", "g711a"))

    def test_gram_vaani_like_edge_at_severe(self):          # real Gram Vaani telephone clips end at 2.5-2.9 kHz (French lab README)
        self.assertEqual(P.make_chain("pstn_g711", "severe", np.random.default_rng(0)).band[1], 2900.0)

    def test_mobile_amr_bitrates_include_sooraj_set(self):
        self.assertEqual(P.AMR, ("amr-12.2", "amr-7.95", "amr-4.75"))      # severe goes below his 5.15 kbps; his exact chain is the sooraj_phone condition

    def test_parth_noisy_call_is_10db_coloured_noise_without_codec(self):
        ch = P.make_chain("parth_noisy_call", "mild", np.random.default_rng(0))
        self.assertEqual((ch.codec, ch.line_snr_db, ch.line_noise, ch.band), (None, 10.0, "ar1", (300.0, 3400.0)))
        n = C.make_noise("ar1", 80000, 8000, np.random.default_rng(1))
        spec = np.abs(np.fft.rfft(n)) ** 2
        f = np.fft.rfftfreq(len(n), 1 / 8000)
        self.assertGreater(spec[f < 1000].mean() / spec[f > 3000].mean(), 3.0)     # first-order low-passed: more energy at low frequencies

    def test_noise_kinds_all_present(self):
        for k in ("white", "pink", "brown", "hum", "street", "ar1"):
            self.assertEqual(len(C.make_noise(k, 4800, C.SR, np.random.default_rng(0))), 4800)

    def test_output_format_is_ps_format(self):             # PS: mono 16-bit PCM at 24 kHz
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sf.write(td / "a.wav", np.round(speechlike(3) * 32768).clip(-32768, 32767).astype("<i2"), C.SR, subtype="PCM_16")
            (td / "m.jsonl").write_text(json.dumps({"id": "a", "audio": "a.wav", "duration": 3.0}) + "\n")
            A.main(["--manifest", str(td / "m.jsonl"), "--out", str(td / "o"), "--mode", "grid", "--conditions", "nb_matched", "--severities", "mild", "--unlocked"])
            info = sf.info(td / "o" / "UNLOCKED" / "nb_matched__mild" / "data200" / "a.wav")
            self.assertEqual((info.samplerate, info.channels, info.subtype), (24000, 1, "PCM_16"))


class Codecs(unittest.TestCase):
    def test_g711_round_trip_is_close_and_aligned(self):
        if not has("g711u"):
            self.skipTest("no ffmpeg")
        x = C.resample(speechlike(), C.SR, 8000)
        y = C.codec_roundtrip(x, "g711u")
        self.assertEqual(len(y), len(x))
        self.assertGreater(float(np.corrcoef(x, y)[0, 1]), 0.995)

    def test_codec_delay_is_removed(self):
        """Delay is measured on the output's smoothed envelope (CELP codecs such as AMR do not keep waveform phase, so sample-wise correlation
        of voiced test tones is ambiguous). Residual error after compensation must be under 4 ms; the raw AMR delay (about 5-8 ms) must be visible."""
        from scipy import signal as sg
        sos = sg.butter(2, 30, "low", fs=8000, output="sos")

        def env_lag(x, y):
            m = min(len(x), len(y))
            ex = sg.sosfiltfilt(sos, np.abs(sg.hilbert(x[:m]))); ey = sg.sosfiltfilt(sos, np.abs(sg.hilbert(y[:m])))
            c = sg.correlate(ey - ey.mean(), ex - ex.mean(), "full")
            return int(np.argmax(c[m - 1 - 400: m + 400])) - 400
        for name in ("g711u", "g726-32", "opus-8", "amr-7.95"):
            if not has(name):
                continue
            x = C.resample(speechlike(), C.SR, 8000)
            self.assertLessEqual(abs(env_lag(x, C.codec_roundtrip(x, name))), 32, name)
            if name.startswith("amr"):
                self.assertGreaterEqual(env_lag(x, C._raw_roundtrip(x, name)), 40, name)

    def test_missing_codec_raises_not_silently_skips(self):
        x = np.zeros(800, np.float32)
        with self.assertRaises(Exception):
            C.codec_roundtrip(x, "not-a-codec")


class EdgeInputs(unittest.TestCase):
    """Real manifests contain silent, very short and very loud clips; a run must never crash on them."""

    def test_every_locked_cell_survives_silent_short_and_full_scale_clips(self):
        inputs = {"silent": np.zeros(C.SR * 2, np.float32), "10ms": speechlike(0.5)[: C.SR // 100], "1 sample": np.array([0.3], np.float32),
                  "full-scale square": np.sign(np.sin(np.arange(C.SR * 2) * 0.05)).astype(np.float32), "dc": np.full(C.SR, 0.5, np.float32)}
        for cond, sev, _ in P.LOCKED:
            if any(not has(c) for c in P.codecs_for(cond, sev)):
                continue
            for name, x in inputs.items():
                rng = np.random.default_rng(1)
                y, info = C.apply(x, C.SR, P.make_chain(cond, sev, rng), rng)
                self.assertEqual(len(y), len(x), (cond, sev, name))
                self.assertTrue(np.isfinite(y).all(), (cond, sev, name))
                self.assertLessEqual(float(np.abs(y).max()), 1.0, (cond, sev, name))

    def test_rolloff_of_silence_is_zero(self):
        self.assertEqual(C.measured_rolloff_hz(np.zeros(1000, np.float32)), 0.0)


class Locked(unittest.TestCase):
    EXPECTED = [("nb_matched", "medium"), ("pstn_g711", "mild"), ("pstn_g711", "severe"), ("mobile_amr", "medium"), ("mobile_amr", "severe"),
                ("noisy_wideband", "mild"), ("noisy_wideband", "medium"), ("noisy_wideband", "severe"), ("noisy_phone", "medium"), ("reverb_farfield", "medium")]

    def test_locked_set_is_exactly_the_agreed_cells(self):
        self.assertEqual([(c, s) for c, s, _ in P.LOCKED], self.EXPECTED)
        removed = {("hard_phone", "medium"), ("hard_phone", "severe"), ("noisy_phone", "severe")}
        self.assertFalse(removed & {(c, s) for c, s, _ in P.LOCKED})
        self.assertNotIn("hard_phone", P.CONDITIONS)

    def test_noisy_phone_medium_is_synthetic_only(self):
        k = {(c, s): p for c, s, p in P.LOCKED}[("noisy_phone", "medium")]
        self.assertEqual(k, ("synthetic",))
        self.assertTrue(A.allowed({"source": {"corpus": "synthetic: single-LLM writer (x) over frozen scenario bank scen-v3"}}, k))
        self.assertFalse(A.allowed({"source": {"corpus": "indicvoices"}}, k))
        self.assertFalse(A.allowed({"source": {"corpus": "vaani_transcribed"}}, k))
        self.assertFalse(A.allowed({"source": {"corpus": "volunteer read speech: ..."}}, k))
        self.assertTrue(A.allowed({"source": {"corpus": "indicvoices"}}, None))

    def test_lock_file_matches_the_code(self):
        from . import lock as L
        self.assertEqual(L.check(), [])

    def test_locked_run_refuses_explicit_conditions_without_unlocked(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sf.write(td / "a.wav", np.zeros(2400, dtype="<i2"), C.SR, subtype="PCM_16")
            (td / "m.jsonl").write_text(json.dumps({"id": "a", "audio": "a.wav", "duration": 0.1}) + "\n")
            for cond in ("voip_opus", "hard_phone", "nb_matched"):
                with self.assertRaises(SystemExit):
                    A.main(["--manifest", str(td / "m.jsonl"), "--out", str(td / "o"), "--mode", "grid", "--conditions", cond])
            self.assertFalse((td / "o").exists())

    def test_locked_run_applies_the_corpus_rule(self):
        if not (has("amr-7.95") and has("amr-4.75") and has("g711u")):
            self.skipTest("locked set needs AMR (use CHAN_FFMPEG)")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rows = []
            for i, corp in enumerate(("synthetic: single-LLM writer (x)", "indicvoices")):
                sf.write(td / f"c{i}.wav", np.clip(np.round(speechlike(4, seed=i) * 32768), -32768, 32767).astype("<i2"), C.SR, subtype="PCM_16")
                rows.append({"id": f"c{i}", "audio": f"c{i}.wav", "duration": 4.0, "source": {"corpus": corp}})
            (td / "m.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            A.main(["--manifest", str(td / "m.jsonl"), "--out", str(td / "o"), "--jobs", "2", "--mode", "grid"])
            cells = sorted(p.name for p in (td / "o").iterdir() if p.is_dir())
            self.assertEqual(len(cells), 10)
            ids = lambda c: [json.loads(l)["id"] for l in (td / "o" / c / "data200" / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual(ids("noisy_phone__medium"), ["c0"])             # synthetic only
            self.assertEqual(ids("nb_matched__medium"), ["c0", "c1"])        # everything else: all corpora
            self.assertFalse(any("hard_phone" in c for c in cells))
            self.assertEqual(json.loads((td / "o" / "RUN.json").read_text())["lock"], "channel-aug-v3.1")


class Mix(unittest.TestCase):
    def test_probabilities_sum_to_one_and_match_the_locked_cells(self):
        for name, table in P.MIX.items():
            self.assertAlmostEqual(sum(p for _, _, p in table), 1.0, places=9, msg=name)
        cells = {(c, s) for t in P.MIX.values() for c, s, _ in t if c != "clean"}
        self.assertEqual(sorted(cells), sorted((c, s) for c, s, _ in P.LOCKED))
        self.assertNotIn(("noisy_phone", "medium"), {(c, s) for c, s, _ in P.MIX_REAL})          # synthetic only

    def test_untouched_shares_are_what_the_user_set(self):
        self.assertAlmostEqual(dict(((c, s), p) for c, s, p in P.MIX_SYNTHETIC)[("clean", None)], 0.20)
        self.assertAlmostEqual(dict(((c, s), p) for c, s, p in P.MIX_REAL)[("clean", None)], 0.30)

    def test_user_rules_on_the_probabilities(self):
        for name, table in P.MIX.items():
            p = {(c, s): q for c, s, q in table}
            self.assertLess(p[("noisy_wideband", "medium")], 0.10, name)             # user: noisy_wideband 10 dB below 10%
            for cell, q in p.items():
                if cell[1] == "severe":
                    self.assertLessEqual(q, 0.04, (name, cell))                      # severe cells are rare
            self.assertLessEqual(sum(q for (c, s), q in p.items() if s == "severe"), 0.10, name)

    def test_assignment_is_deterministic_and_matches_the_probabilities(self):
        n = 40000
        for synth, table in ((True, P.MIX_SYNTHETIC), (False, P.MIX_REAL)):
            got = {}
            for i in range(n):
                cell = P.assign_cell(20261203, f"clip-{i}", synth)
                got[cell] = got.get(cell, 0) + 1
                self.assertEqual(cell, P.assign_cell(20261203, f"clip-{i}", synth))
            for c, s, q in table:
                self.assertAlmostEqual(got.get((c, s), 0) / n, q, delta=0.012, msg=(synth, c, s))

    def test_non_synthetic_clips_never_get_noisy_phone(self):
        cells = {P.assign_cell(1, f"c{i}", False) for i in range(20000)}
        self.assertNotIn(("noisy_phone", "medium"), cells)

    def test_mix_run_writes_one_set_with_all_clips(self):
        if not (has("amr-7.95") and has("amr-4.75") and has("g711u")):
            self.skipTest("mix mode needs AMR (use CHAN_FFMPEG)")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rows = []
            for i in range(30):
                corp = "synthetic: single-LLM writer (x)" if i % 2 else "indicvoices"
                sf.write(td / f"c{i}.wav", np.clip(np.round(speechlike(2, seed=i) * 32768), -32768, 32767).astype("<i2"), C.SR, subtype="PCM_16")
                rows.append({"id": f"c{i}", "audio": f"c{i}.wav", "duration": 2.0, "source": {"corpus": corp}})
            (td / "m.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            A.main(["--manifest", str(td / "m.jsonl"), "--out", str(td / "o"), "--jobs", "2"])
            man = [json.loads(l)["id"] for l in (td / "o" / "mix" / "data200" / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual(man, [f"c{i}" for i in range(30)])
            for r in rows:
                y, sr = sf.read(td / "o" / "mix" / "data200" / r["audio"], dtype="float32")
                x, _ = sf.read(td / r["audio"], dtype="float32")
                self.assertEqual(len(y), len(x))
            run = json.loads((td / "o" / "RUN.json").read_text())
            self.assertEqual((run["mode"], run["lock"], sum(run["realised_counts"].values())), ("mix", "channel-aug-v3.1", 30))
            for cid in (r["id"] for r in rows if r["source"]["corpus"] == "indicvoices"):
                self.assertNotEqual(P.assign_cell(20261203, cid, False)[0], "noisy_phone")

    def test_corpus_class_is_explicit_never_guessed(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sf.write(td / "a.wav", np.zeros(4800, dtype="<i2"), C.SR, subtype="PCM_16")
            (td / "m.jsonl").write_text(json.dumps({"id": "a", "audio": "a.wav", "duration": 0.2}) + "\n")       # no source.corpus
            if not (has("amr-7.95") and has("amr-4.75") and has("g711u")):
                self.skipTest("mix mode needs AMR (use CHAN_FFMPEG)")
            with self.assertRaises(SystemExit):
                A.main(["--manifest", str(td / "m.jsonl"), "--out", str(td / "o")])                                 # unknown corpus: refuse
            A.main(["--manifest", str(td / "m.jsonl"), "--out", str(td / "o2"), "--corpus-class", "synthetic"])
            run = json.loads((td / "o2" / "RUN.json").read_text())
            self.assertEqual(run["corpus_class"], "synthetic")
        self.assertEqual(A.corpus_class({"source": {"corpus": "synthetic: single-LLM writer (x)"}}, None), "synthetic")
        self.assertEqual(A.corpus_class({"source": {"corpus": "indicvoices"}}, None), "real")
        self.assertEqual(A.corpus_class({"source": {"corpus": "indicvoices"}}, "synthetic"), "synthetic")

    def test_mix_refuses_experiments(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sf.write(td / "a.wav", np.zeros(2400, dtype="<i2"), C.SR, subtype="PCM_16")
            (td / "m.jsonl").write_text(json.dumps({"id": "a", "audio": "a.wav", "duration": 0.1}) + "\n")
            for extra in (["--unlocked"], ["--conditions", "voip_opus"], ["--parity", "sooraj_phone"]):
                with self.assertRaises(SystemExit):
                    A.main(["--manifest", str(td / "m.jsonl"), "--out", str(td / "o"), *extra])


class EndToEnd(unittest.TestCase):
    def test_cli_writes_same_length_wavs_and_resumes(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rows = []
            for i in range(3):
                x = speechlike(4 + i, seed=i)
                sf.write(td / f"c{i}.wav", np.clip(np.round(x * 32768), -32768, 32767).astype("<i2"), C.SR, subtype="PCM_16")
                rows.append({"id": f"c{i}", "audio": f"c{i}.wav", "duration": 4.0 + i})
            (td / "m.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            args = ["--manifest", str(td / "m.jsonl"), "--out", str(td / "o"), "--mode", "grid", "--conditions", "clean,nb_matched,noisy_wideband,reverb_farfield",
                    "--severities", "medium", "--jobs", "2", "--unlocked"]
            A.main(args)
            td_o = td / "o" / "UNLOCKED"
            for cell in ("clean__na", "nb_matched__medium", "noisy_wideband__medium", "reverb_farfield__medium"):
                for r in rows:
                    y, sr = sf.read(td_o / cell / "data200" / r["audio"], dtype="float32")
                    x, _ = sf.read(td / r["audio"], dtype="float32")
                    self.assertEqual((sr, len(y)), (C.SR, len(x)), cell)
                log = [json.loads(l) for l in (td_o / cell / "augment_log.jsonl").read_text().splitlines()]
                self.assertEqual(len(log), 3)
            before = (td_o / "nb_matched__medium" / "data200" / "c0.wav").read_bytes()
            A.main(args)                                               # second run skips everything and changes nothing
            self.assertEqual(before, (td_o / "nb_matched__medium" / "data200" / "c0.wav").read_bytes())


if __name__ == "__main__":
    unittest.main()
