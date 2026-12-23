import copy
import json
from pathlib import Path

import pytest

from sdg.config import ConfigError, ConfigManager


def load(d):
    return ConfigManager(d).load()


def mutate(pipeline_raw, fn):
    raw = copy.deepcopy(pipeline_raw)
    fn(raw)
    return raw


def test_repo_config_loads(config_dir):
    loaded = load(config_dir)
    assert loaded.pipeline.config_version == "pipeline-v25-2026-11-06-v17"
    assert loaded.pipeline.status == "illustrative"
    assert len(loaded.domains.domains) == 24  # 21 + 3 added 31 Oct 2026 (scen-v3)


def test_fingerprint_is_stable_and_content_sensitive(config_dir, pipeline_raw, write_config):
    a, b = load(config_dir), load(config_dir)
    assert a.fingerprint == b.fingerprint
    # Same content written by yaml.safe_dump (different order/comments) -> same fingerprint.
    assert load(write_config(pipeline_raw)).fingerprint == a.fingerprint
    changed = mutate(pipeline_raw, lambda r: r["budget"].update(hours_total=101))
    assert load(write_config(changed)).fingerprint != a.fingerprint


def test_missing_required_setting_is_an_error(pipeline_raw, write_config):
    raw = mutate(pipeline_raw, lambda r: r["budget"].pop("max_scripts_per_scenario"))
    with pytest.raises(ConfigError, match="max_scripts_per_scenario"):
        load(write_config(raw))


def test_unknown_key_is_an_error(pipeline_raw, write_config):
    raw = mutate(pipeline_raw, lambda r: r.update(surprise=1))
    with pytest.raises(ConfigError, match="surprise"):
        load(write_config(raw))


@pytest.mark.parametrize("name,fn,message", [
    ("quota sum", lambda r: r["quotas"]["gender"].update(female=0.9), "quotas.gender"),
    ("band share sum", lambda r: r["duration_bands"][0].update(share=0.5), "duration_bands: shares sum"),
    ("band gap", lambda r: r["duration_bands"][1].update(min_s=16), "not contiguous"),
    ("band over 60s", lambda r: r["duration_bands"][3].update(max_s=75), "clip limit"),
    ("target cap above band", lambda r: r["duration_bands"][3].update(target_max_s=61), "target_max_s"),
    ("target cap below band", lambda r: r["duration_bands"][1].update(target_max_s=10), "target_max_s"),
    ("pair kinds missing", lambda r: r["quotas"].pop("pair_differs_in"), "pair_differs_in is required"),
    ("pair kind sum", lambda r: r["quotas"]["pair_differs_in"].update(negation=0.5), "quotas.pair_differs_in"),
    ("pair kind unknown", lambda r: r["quotas"]["pair_differs_in"].update(sarcasm=0.1), "pair_differs_in"),
    ("band inverted", lambda r: r["duration_bands"][0].update(min_s=20), "min_s must be < max_s"),
    ("hours over cap", lambda r: r["budget"].update(hours_total=250), "hours_cap"),
    ("pair share over cap", lambda r: r["budget"].update(minimal_pair_share_cap=0.05), "minimal_pair_share_cap"),
    ("unknown hard case", lambda r: r["quotas"]["hard_case"].update(sarcasm=0.0001), "unknown key"),
    ("entity band mismatch", lambda r: r["entities_per_band"].pop("d40_60"), "entities_per_band"),
    ("entity range inverted", lambda r: r["entities_per_band"].update(d05_10=[4, 2]), "entities_per_band.d05_10"),
    ("zero entities", lambda r: r["entities_per_band"].update(d05_10=[0, 2]), "entities_per_band.d05_10"),
    ("mode unknown band", lambda r: r["mode_allowed_bands"].update(voice_note=["epic"]), "unknown bands"),
    ("disfluency without types", lambda r: r["disfluency_per_band"]["d05_10"].update(allowed=[]), "needs allowed"),
    ("disfluency floor above ceiling", lambda r: r["disfluency_per_band"]["d20_40"].update(min_count=4), "min_count"),
    ("enforce without a script threshold", lambda r: r["similarity"].update(mode="enforce", threshold_script=None), "threshold_script"),
    ("approved uncalibrated", lambda r: r.update(status="approved") or r["similarity"].update(mode="record_only", threshold_script=None), "calibrated"),
    ("llm role missing", lambda r: r["llm"].pop("writer"), "llm: keys"),
    ("writer role missing", lambda r: r["llm"].pop("writer"), "llm: keys"),
    ("writer prompt missing", lambda r: r["prompts"].pop("writer"), "prompts: keys"),
    ("sim retries beyond attempts", lambda r: r["similarity"].update(max_script_retries=4), "can never all be used"),
    ("bad enum quota", lambda r: r["quotas"]["gender"].update(other=0.0001), "other"),
])
def test_invalid_configurations_are_detected(pipeline_raw, write_config, name, fn, message):
    with pytest.raises(ConfigError, match=message):
        load(write_config(mutate(pipeline_raw, fn)))


def test_domain_shares_checked(tmp_path, config_dir, pipeline_raw, write_config):
    d = write_config(pipeline_raw)
    text = (d / "domains.yaml").read_text(encoding="utf-8").replace("share: 0.0442211055", "share: 0.04", 1)
    (d / "domains.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="domains: shares sum"):
        load(d)


def test_snapshot_roundtrip_and_tamper_detection(config_dir, tmp_path):
    loaded = load(config_dir)
    snap = tmp_path / "snap" / "config.json"
    ConfigManager.write_snapshot(loaded, snap)
    assert ConfigManager.load_snapshot(snap) == loaded
    with pytest.raises(ConfigError, match="already exists"):
        ConfigManager.write_snapshot(loaded, snap)
    data = json.loads(snap.read_text(encoding="utf-8"))
    data["pipeline"]["budget"]["hours_total"] = 99
    snap.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ConfigError, match="fingerprint mismatch"):
        ConfigManager.load_snapshot(snap)


def test_prompt_hashes_cover_every_configured_prompt(config_dir):
    mgr = ConfigManager(config_dir)
    hashes = mgr.prompt_hashes(mgr.load())
    assert set(hashes) == {"writer_single_v17.md"}
    assert all(len(h) == 64 for h in hashes.values())


def test_missing_prompt_file_is_an_error(pipeline_raw, write_config):
    d = write_config(pipeline_raw)
    (d / "prompts" / "writer_single_v17.md").unlink()
    mgr = ConfigManager(d)
    with pytest.raises(ConfigError, match="writer"):
        mgr.prompt_hashes(mgr.load())


def test_dialect_is_not_a_quota_and_age_band_shares_must_sum(config_dir, pipeline_raw, write_config):
    quotas = load(config_dir).pipeline.quotas
    assert not hasattr(quotas, "dialect")
    assert set(k.value for k in quotas.age_band) == {"age_18_30", "age_31_50", "age_51_plus"}
    with pytest.raises(ConfigError):
        load(write_config(mutate(pipeline_raw, lambda r: r["quotas"].update(dialect=None))))  # unknown key
    given = mutate(pipeline_raw, lambda r: r["quotas"].update(age_band={"age_18_30": 0.5, "age_31_50": 0.4, "age_51_plus": 0.2}))
    with pytest.raises(ConfigError, match="quotas.age_band: shares sum"):
        load(write_config(given))


def test_the_writer_gets_room_for_a_full_length_script():
    loaded = ConfigManager("config").load()
    assert loaded.pipeline.llm["writer"].max_output_tokens == 16384


def test_config_version_matches_recorded_fingerprint(config_dir):
    """A value change must come with a new config_version and a new line in config_fingerprints.json."""
    recorded = json.loads((Path(__file__).parent / "config_fingerprints.json").read_text(encoding="utf-8"))
    loaded = load(config_dir)
    version = loaded.pipeline.config_version
    assert version in recorded, f"config_version {version!r} has no recorded fingerprint"
    assert loaded.fingerprint == recorded[version], f"config changed without a new config_version ({version})"
