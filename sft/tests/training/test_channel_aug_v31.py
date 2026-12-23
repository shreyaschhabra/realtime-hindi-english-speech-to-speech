"""Check the in-memory path against the exact locked channel processing."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys
import wave

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT)]

from channel_aug_v31 import SFT_MIX, SFT_POLICY, TrainingChannelMix, resolve_corpus_classes
from joint_audio_r2 import _read_mono_24k, load_batch_waveforms
from tools.channel_aug import chain, lock, profiles


def test_classification_uses_source_metadata(tmp_path):
    rows = [{"id": "a", "source": "round2_new"}, {"id": "b", "source": {"corpus": "synthetic_muse"}}]
    manifest = tmp_path / "sources.jsonl"
    manifest.write_text(json.dumps({"id": "a", "source": {"corpus": "indicvoices"}}) + "\n")
    labels, receipt = resolve_corpus_classes(rows, [manifest])
    assert labels == {"a": "real", "b": "synthetic"}
    assert receipt["corpus_class_counts"] == {"real": 1, "synthetic": 1}
    with pytest.raises(ValueError, match="requires source.corpus or corpus_class for 1 clips"):
        resolve_corpus_classes(rows, [])
    manifest.write_text(json.dumps({"id": "b", "corpus_class": "real"}) + "\n")
    with pytest.raises(ValueError, match="conflicting augmentation corpus classes"):
        resolve_corpus_classes(rows, [manifest])


def test_online_loader_matches_locked_mix_and_keeps_targets(tmp_path):
    seed = lock.state()["default_seed"]
    desired = {("clean", None), ("pstn_g711", "mild"), ("mobile_amr", "medium")}
    ids = {}
    for i in range(2000):
        cid = f"fixture {i}"
        cell = profiles.assign_cell(seed, cid, is_synthetic=False)
        if cell in desired:
            ids.setdefault(cell, cid)
        if ids.keys() == desired:
            break
    assert ids.keys() == desired

    time = np.arange(12000) / chain.SR
    samples = np.round(14000 * np.sin(2 * np.pi * 430 * time)).astype("<i2")
    for name, audio in (("hi.wav", samples), ("en.wav", (samples * 2).astype("<i2"))):
        with wave.open(str(tmp_path / name), "wb") as stream:
            stream.setparams((1, 2, chain.SR, 0, "NONE", "not compressed"))
            stream.writeframes(audio.tobytes())

    labels = {cid: "real" for cid in ids.values()}
    mix = TrainingChannelMix(labels, epochs=2)
    before = set(tmp_path.iterdir())
    rows = [{"id": cid, "Hindi_audio": str(tmp_path / "hi.wav"),
             "scheduled_audio": str(tmp_path / "en.wav"),
             "earliest_output_eos_frame": 7, "text_ids": [3] * 6 + [10, 2]} for cid in labels]
    original = load_batch_waveforms(rows, tmp_path, augment=False)
    with ThreadPoolExecutor(max_workers=3) as workers:
        augmented = load_batch_waveforms(rows, tmp_path, workers, augment=False,
                                         channel_augmenter=partial(mix.apply, epoch=0))
    clean = _read_mono_24k(tmp_path / "hi.wav")
    for i, (cell, cid) in enumerate(ids.items()):
        condition, severity = cell
        expected = clean
        if severity:
            rng = np.random.default_rng(chain.seed_for(seed, cid, condition, severity))
            profile = profiles.make_chain(condition, severity, rng)
            expected, _ = chain.apply(clean, chain.SR, profile, rng)
        np.testing.assert_array_equal(augmented["hi_wav"][i, 0, :len(clean)].numpy(), expected)
        np.testing.assert_array_equal(mix.apply(clean, cid, epoch=0), expected)
        assert mix.cells[1][cid] == profiles.assign_cell(seed + 1, cid, is_synthetic=False)
    for key in ("en_wav", "text", "lengths"):
        torch.testing.assert_close(original[key], augmented[key], rtol=0, atol=0)
    assert augmented["hi_samples"] == original["hi_samples"]
    assert set(tmp_path.iterdir()) == before

    native_phone = ids["mobile_amr", "medium"]
    with_clean_override = TrainingChannelMix(labels, epochs=1, clean_ids={native_phone})
    assert with_clean_override.receipt["explicit_clean_clips"] == 1
    assert with_clean_override.apply(clean, native_phone, epoch=0) is clean
    assert with_clean_override.cells[0][ids["pstn_g711", "mild"]] == ("pstn_g711", "mild")


def test_conservative_training_split_and_exposure():
    synthetic = {f"s{i}": "synthetic" for i in range(5000)}
    wideband = {f"w{i}": "real" for i in range(5000)}
    labels = {**synthetic, **wideband, "native phone": "real", "unknown real": "real"}
    mix = TrainingChannelMix(labels, 1, {"s0"}, policy=SFT_POLICY, wideband_ids=wideband.keys())
    cells = mix.cells[0]
    assert cells["native phone"] == cells["unknown real"] == cells["s0"] == ("clean", None)
    for ids, group in ((synthetic, "synthetic"), (wideband, "wideband_real")):
        observed = Counter(cells[cid] for cid in ids)
        assert observed.keys() == {(c, s) for c, s, _ in SFT_MIX[group]}
        for cond, sev, percent in SFT_MIX[group]:
            assert 100 * observed[cond, sev] / len(ids) == pytest.approx(percent, abs=2)

    augmented = next(cid for cid in wideband if cells[cid][0] != "clean")
    mix.record_update(0, ["native phone", augmented], [24000, 48000])
    counts = mix.consumed_exposure()
    assert counts[0] == {"epoch": 0, "group": "keep_clean", "cell": "clean", "clips": 1, "source_seconds": 1.0}
    assert counts[1] == {"epoch": 0, "group": "wideband_real", "cell": "/".join(cells[augmented]),
                         "clips": 1, "source_seconds": 2.0}
