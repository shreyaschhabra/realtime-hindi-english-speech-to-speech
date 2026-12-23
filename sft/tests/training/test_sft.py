import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


TRAINING = Path(__file__).resolve().parents[2] / "training"
sys.path.insert(0, str(TRAINING))

from h100_train_r2 import LOSS_ARMS
from joint_audio_r2 import encode_batch_codes, joint_loss
from parameter_scope import select_trainable, verify_frozen_export
from preflight import read_manifest, validate_model_config


@pytest.fixture
def frozen_manifest(tmp_path):
    manifest = tmp_path / "train.jsonl"
    train_ids = tmp_path / "approved.ids"
    exclusions = tmp_path / "eval.ids"
    row = {
        "id": "clip with spaces",
        "source": {"corpus": "indicvoices"},
        "earliest_output_eos_frame": 4,
        "text_ids": [3, 0, 5, 3, 2],
        "Hindi_audio": "hi.wav",
        "scheduled_audio": "en.wav",
        "target_words": [{"start_sample": 3800, "end_sample": 6400, "text": "hello"}],
    }
    train_ids.write_text(row["id"] + "\n")
    exclusions.write_text("eval clip\n")
    return manifest, train_ids, exclusions, row


def write_manifest(path, rows):
    blob = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def test_preflight_cli_accepts_whitespace_in_ids(frozen_manifest):
    manifest, train_ids, exclusions, row = frozen_manifest
    digest = write_manifest(manifest, [row])
    result = subprocess.run(
        [sys.executable, str(TRAINING / "h100_train_r2.py"), "--preflight-only",
         "--manifest", str(manifest), "--manifest-sha256", digest,
         "--train-ids", str(train_ids), "--exclude-ids", str(exclusions)],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(result.stdout)["manifest"]["sha256"] == digest


@pytest.mark.parametrize("error", ["duplicate", "excluded", "hash", "eos", "time", "budget"])
def test_preflight_rejects_bad_inputs(frozen_manifest, error):
    manifest, train_ids, exclusions, row = frozen_manifest
    rows = [row]
    max_frames = 20
    if error == "duplicate":
        rows.append(row)
    if error == "excluded":
        exclusions.write_text(row["id"])
    if error == "eos":
        row["text_ids"][-1] = 3
    if error == "time":
        row["target_words"][0]["end_sample"] = 10000
    if error == "budget":
        max_frames = 4
    digest = write_manifest(manifest, rows)
    if error == "hash":
        digest = "0" * 64
    with pytest.raises(ValueError):
        read_manifest(manifest, digest, train_ids, [exclusions], max_frames)


def test_preflight_rejects_checkpoint_with_different_delays(tmp_path):
    config = {
        "card": 2048, "text_card": 48000, "existing_text_padding_id": 3,
        "n_q": 32, "dep_q": 16, "delays": [0, 0, *([2] * 15), 0, *([2] * 15)],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    validate_model_config(path)
    config["delays"][2] = 0
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="delays"):
        validate_model_config(path)


def test_mimi_eos_keeps_partial_input_frame_and_excludes_batch_padding():
    class Codec:
        frame_rate = 12.5
        cardinality = 2048

        def encode(self, wave):
            return torch.zeros((wave.shape[0], 16, wave.shape[-1] // 1920), dtype=torch.long)

    batch = {
        "hi_wav": torch.zeros(2, 1, 7 * 1920),
        "en_wav": torch.zeros(2, 1, 7 * 1920),
        "text": torch.tensor([[[3, 5, 3, 2, -1, -1, -1]], [[3, 3, 3, 5, 5, 5, 2]]]),
        "hi_samples": [1920, 5 * 1920 + 1],
        "lengths": [4, 7], "max_frames": 7, "ids": ["aligned", "partial"],
    }
    _, en, hi, _ = encode_batch_codes(batch, Codec(), "cpu")
    assert hi[0, :, 1].eq(2048).all()
    assert hi[1, :, 5].eq(0).all()
    assert hi[1, :, 6].eq(2048).all()
    assert en[0, :, 4:].eq(-1).all()
    assert hi[0, :, 4:].eq(-1).all()
    batch["hi_samples"][1] = 6 * 1920 + 1
    with pytest.raises(ValueError, match="source EOS does not fit"):
        encode_batch_codes(batch, Codec(), "cpu")


class TraceModel:
    delays = [0, 0, *([2] * 15), 0, *([2] * 15)]
    audio_offset = 1
    dep_q = 16

    def __init__(self):
        self.text_logits = torch.zeros(2, 1, 7, 8, requires_grad=True)
        self.logits = torch.zeros(2, 16, 7, 4, requires_grad=True)

    def __call__(self, codes, _conditions):
        self.codes = codes
        return SimpleNamespace(
            text_logits=self.text_logits, logits=self.logits,
            text_mask=torch.ones_like(codes[:, :1], dtype=torch.bool),
            mask=torch.ones_like(codes[:, 1:17], dtype=torch.bool),
        )


def loss_grads(**weights):
    model = TraceModel()
    text = torch.tensor([[[3, 0, 5, 2, -1, -1, -1]], [[3, 3, 0, 7, 5, 5, 2]]])
    en = torch.zeros(2, 16, 7, dtype=torch.long)
    en[0, :, 4:] = -1
    hi = torch.full_like(en, 1020)
    diagnostics = {}
    losses = joint_loss(
        model, None, text, en, hi, torch.tensor([4, 7])[:, None, None],
        diagnostics=diagnostics, **weights,
    )
    sum(losses).backward()
    assert torch.equal(model.codes[:, 0:1], text)
    assert torch.equal(model.codes[:, 1:17], en)
    assert torch.equal(model.codes[:, 17:], hi)
    return model.text_logits.grad, model.logits.grad, diagnostics


def test_plain_loss_masks_and_per_stream_diagnostics():
    text, audio, groups = loss_grads()
    assert text[0, 0, 3].count_nonzero() and not text[0, 0, 4:].count_nonzero()
    assert audio[0, 0, 3].count_nonzero() and not audio[0, 0, 4:].count_nonzero()
    assert audio[0, 1:, 1].count_nonzero() and not audio[0, 1:, 2:].count_nonzero()
    assert groups["text"]["eos"]["tokens"] == 2
    assert groups["audio"]["cb0"]["tokens"] == 11
    assert groups["audio"]["cb15"]["tokens"] == 7


def test_pad_ablation_only_changes_pad_gradient():
    plain_text, plain_audio, _ = loss_grads()
    weighted_text, weighted_audio, _ = loss_grads(pad_weight=0.5)
    torch.testing.assert_close(weighted_text[0, 0, 0], 0.5 * plain_text[0, 0, 0])
    torch.testing.assert_close(weighted_text[0, 0, 1:4], plain_text[0, 0, 1:4], rtol=0, atol=0)
    torch.testing.assert_close(weighted_audio, plain_audio, rtol=0, atol=0)


def test_semantic_ablation_changes_audio_relative_gradient_only():
    plain_text, plain_audio, _ = loss_grads()
    weighted_text, weighted_audio, _ = loss_grads(semantic_weight=5.0)
    torch.testing.assert_close(weighted_text, plain_text, rtol=0, atol=0)
    assert weighted_audio[0, 0, 0, 0] / weighted_audio[0, 1, 0, 0] == pytest.approx(5)
    assert abs(weighted_audio[0, 1, 0, 0]) < abs(plain_audio[0, 1, 0, 0])


def test_both_loss_weights_match_their_single_arm_gradients():
    pad_weight, semantic_weight = LOSS_ARMS["pad_half_semantic_5x"]
    assert (pad_weight, semantic_weight) == (0.5, 5.0)
    combined_text, combined_audio, _ = loss_grads(pad_weight=pad_weight, semantic_weight=semantic_weight)
    pad_text, _, _ = loss_grads(pad_weight=pad_weight)
    _, semantic_audio, _ = loss_grads(semantic_weight=semantic_weight)
    torch.testing.assert_close(combined_text, pad_text, rtol=0, atol=0)
    torch.testing.assert_close(combined_audio, semantic_audio, rtol=0, atol=0)


def test_hindi_embedding_scope_on_real_moshi(tmp_path):
    from moshi.models.lm import LMModel
    from safetensors.torch import save_file

    torch.manual_seed(20261204)
    model = LMModel(
        delays=[0, 0, *([2] * 15), 0, *([2] * 15)], n_q=32, dep_q=16,
        card=64, text_card=64, dim=16, num_heads=2, num_layers=1,
        depformer_dim=16, depformer_num_heads=2, depformer_num_layers=1,
    )
    initial, exported = tmp_path / "initial.safetensors", tmp_path / "exported.safetensors"
    with torch.no_grad():
        model.text_emb.weight[0, 0] = 0.0
    save_file(model.state_dict(), initial)
    selected = select_trainable(model, "hindi_input_embeddings")
    assert set(selected) == {f"emb.{i}.weight" for i in range(16, 32)}
    codes = torch.randint(4, 64, (2, 33, 8))
    losses = joint_loss(model, None, codes[:, :1], codes[:, 1:17], codes[:, 17:])
    sum(losses).backward()
    assert all(p.grad.count_nonzero() for p in selected.values())
    assert all(p.grad is None for name, p in model.named_parameters() if name not in selected)
    torch.optim.SGD(selected.values(), lr=0.01).step()
    save_file(model.state_dict(), exported)
    report = verify_frozen_export(initial, exported, selected)
    assert set(report["changed_exported_tables"]) == set(selected)
    with torch.no_grad():
        model.text_emb.weight[0, 0] = -0.0
    save_file(model.state_dict(), exported)
    with pytest.raises(ValueError, match="Frozen checkpoint tensor changed: text_emb.weight"):
        verify_frozen_export(initial, exported, selected)


def test_hibiki_export_requires_exact_loader_eos_rewrite(tmp_path):
    from safetensors.torch import save_file

    initial = tmp_path / "initial.safetensors"
    exported = tmp_path / "exported.safetensors"
    text = torch.arange(10, dtype=torch.bfloat16).reshape(5, 2)
    save_file({"text_emb.weight": text}, initial)
    loaded = text.clone()
    loaded[2] = text[3]
    save_file({"text_emb.weight": loaded}, exported)
    result = verify_frozen_export(initial, exported, (), model_type="hibiki")
    assert result["frozen_tensors_equal"] == 1
    assert result["expected_loader_rewrites"] == ["text_emb.weight[2] <- initial text_emb.weight[3]"]

    with pytest.raises(ValueError, match="Frozen checkpoint tensor changed: text_emb.weight"):
        verify_frozen_export(initial, exported, (), model_type="moshi")
    for row in (0, 2, 3):
        changed = loaded.clone()
        changed[row] += 1
        save_file({"text_emb.weight": changed}, exported)
        with pytest.raises(ValueError, match="Frozen checkpoint tensor changed: text_emb.weight"):
            verify_frozen_export(initial, exported, (), model_type="hibiki")
