import copy
import json
from pathlib import Path

import pytest
import yaml

from recpipe.config import ConfigError, fingerprint_of, load_config, mean_target_seconds

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "tests" / "fixtures" / "pipeline_5clip.yaml"


@pytest.fixture
def raw():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


@pytest.fixture
def write(tmp_path):
    def _write(data) -> Path:
        path = tmp_path / "pipeline.yaml"
        path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return path

    return _write


def test_repo_config_loads():
    loaded = load_config(CONFIG)
    cfg = loaded.pipeline
    assert cfg.config_version == "rec-v3-2026-10-30"
    assert cfg.status == "provisional"
    assert [b.name for b in cfg.duration_bands] == ["b20_30", "b30_40", "b40_50"]
    assert cfg.budget.clips_per_scenario == 5


def test_mean_target_is_35_seconds():
    assert mean_target_seconds(load_config(CONFIG).pipeline) == 35.0


def test_config_version_matches_recorded_fingerprint():
    """A value change must come with a new config_version and a new line in config/fingerprints.json."""
    recorded = json.loads((ROOT / "config" / "fingerprints.json").read_text(encoding="utf-8"))
    loaded = load_config(CONFIG)
    version = loaded.pipeline.config_version
    assert version in recorded, f"config_version {version!r} has no recorded fingerprint"
    assert loaded.fingerprint == recorded[version], f"config changed without a new config_version ({version})"


def test_fingerprint_ignores_order_and_comments_but_not_values(raw, write):
    base = load_config(CONFIG).fingerprint
    reordered = dict(reversed(list(raw.items())))
    assert load_config(write(reordered)).fingerprint == base
    changed = copy.deepcopy(raw)
    changed["words"]["per_second"] = 2.7
    assert load_config(write(changed)).fingerprint != base
    assert fingerprint_of(load_config(CONFIG).pipeline) == base


MUTATIONS = {
    "gender shares not summing to 1": (lambda d: d["quotas"]["gender"].update(female=0.6), "quotas.gender"),
    "phenomenon shares not summing to 1": (lambda d: d["quotas"]["phenomenon"].update(none=0.5), "quotas.phenomenon"),
    "band shares not summing to 1": (lambda d: d["duration_bands"][0].update(share=0.5), "duration_bands (shares)"),
    "bands that do not touch": (lambda d: d["duration_bands"][1].update(lo=31), "must touch"),
    "band lo above hi": (lambda d: d["duration_bands"][0].update(lo=40, hi=30), "must be below hi"),
    "entity range reversed": (lambda d: d["duration_bands"][0].update(entities=[7, 4]), "entities"),
    "band below accepted audio": (lambda d: d["audio"].update(min_seconds=25), "audio accepts"),
    "audio cap above the PS cap": (lambda d: d["audio"].update(max_seconds=61), "PS cap"),
    "hours above the PS cap": (lambda d: d["budget"].update(hours_target=250), "above the PS cap"),
    "numeric facts above facts": (lambda d: d["fact_sheet"].update(min_numeric_facts=30), "min_numeric_facts"),
    "bad status": (lambda d: d.update(status="final"), "status"),
    "temperature out of range": (lambda d: d["generation"].update(temperature=3), "temperature"),
}


@pytest.mark.parametrize("name", MUTATIONS)
def test_cross_field_rules_reject_bad_configs(raw, write, name):
    mutate, expect = MUTATIONS[name]
    data = copy.deepcopy(raw)
    mutate(data)
    with pytest.raises(ConfigError) as err:
        load_config(write(data))
    assert expect in str(err.value)


def test_unknown_and_missing_fields_are_rejected(raw, write):
    extra = copy.deepcopy(raw)
    extra["budget"]["surprise"] = 1
    with pytest.raises(ConfigError):
        load_config(write(extra))
    missing = copy.deepcopy(raw)
    del missing["words"]
    with pytest.raises(ConfigError):
        load_config(write(missing))


def test_every_problem_is_listed_not_just_the_first(raw, write):
    data = copy.deepcopy(raw)
    data["quotas"]["gender"]["female"] = 0.9
    data["quotas"]["age_band"]["age_18_30"] = 0.9
    with pytest.raises(ConfigError) as err:
        load_config(write(data))
    assert "quotas.gender" in str(err.value) and "quotas.age_band" in str(err.value)


def test_unreadable_files_are_config_errors(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_generation_settings_are_undecided_on_purpose():
    gen = load_config(CONFIG).pipeline.generation
    assert gen.provider is None and gen.seed_writer_model is None and gen.clip_writer_model is None
    assert gen.temperature is None and gen.max_output_tokens is None
