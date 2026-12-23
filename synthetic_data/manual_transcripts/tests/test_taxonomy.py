import copy
import json
from pathlib import Path

import pytest
import yaml

from recpipe.config import ConfigError, load_config
from recpipe.sizing import compute_sizing
from recpipe.taxonomy import check_against_config, domain_counts, load_taxonomy, tier_share

ROOT = Path(__file__).resolve().parents[1]
TAX = ROOT / "config" / "taxonomy.yaml"


@pytest.fixture
def raw():
    return yaml.safe_load(TAX.read_text(encoding="utf-8"))


@pytest.fixture
def write(tmp_path):
    def _write(data) -> Path:
        path = tmp_path / "taxonomy.yaml"
        path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return path

    return _write


def test_repo_taxonomy_loads_with_the_agreed_lists():
    tax = load_taxonomy(TAX).taxonomy
    assert tax.status == "provisional"
    assert len(tax.domains) == 29 and len(tax.situation_types) == 12 and len(tax.moment_types) == 12
    assert len(tax.phenomena) == 10 and len(tax.entity_classes) == 10 and len(tax.occupations) == 9
    assert tier_share(tax, "A") == 0.67 and tier_share(tax, "B") == 0.33


def test_taxonomy_version_matches_recorded_fingerprint():
    recorded = json.loads((ROOT / "config" / "taxonomy_fingerprints.json").read_text(encoding="utf-8"))
    loaded = load_taxonomy(TAX)
    version = loaded.taxonomy.taxonomy_version
    assert version in recorded, f"taxonomy_version {version!r} has no recorded fingerprint"
    assert loaded.fingerprint == recorded[version], f"taxonomy changed without a new taxonomy_version ({version})"


def test_taxonomy_agrees_with_the_config():
    cfg = load_config(ROOT / "tests" / "fixtures" / "pipeline_5clip.yaml").pipeline
    assert check_against_config(load_taxonomy(TAX).taxonomy, cfg) == []


def test_domain_counts_sum_exactly_and_stay_within_one_of_ideal():
    tax = load_taxonomy(TAX).taxonomy
    cfg = load_config(ROOT / "tests" / "fixtures" / "pipeline_5clip.yaml").pipeline
    sz = compute_sizing(cfg)
    for total in (sz.scenarios_main, sz.scenarios_reserve, 947):
        counts = domain_counts(tax, total)
        assert sum(counts.values()) == total
        assert all(abs(counts[d.id] - total * d.weight) < 1 for d in tax.domains)
    main = domain_counts(tax, 823)
    assert main["banking_payments"] == 66 and main["telecom_broadband"] == 49 and main["agri_livestock"] == 16


def test_no_domain_id_copies_the_synthetic_pipeline_names_by_accident_check_is_explicit():
    """The two pipelines have separate taxonomies. Shared words are fine; this test only pins that ids are unique here."""
    ids = [d.id for d in load_taxonomy(TAX).taxonomy.domains]
    assert len(ids) == len(set(ids))


def test_repairable_classes_are_the_numeric_ones_and_otp_pin_are_rare():
    tax = load_taxonomy(TAX).taxonomy
    classes = {e.id: e for e in tax.entity_classes}
    assert {c for c, e in classes.items() if e.repairable} == {"amount", "number", "date", "time", "phone", "account_id"}
    assert {c for c, e in classes.items() if e.digit_string} == {"phone", "account_id"}
    assert set(classes["account_id"].rare_subforms) == {"otp", "pin"} and tax.otp_pin_entity_share_max == 0.03
    assert "aadhaar_like" in classes["account_id"].subforms


MUTATIONS = {
    "weights not summing to 1": (lambda d: d["domains"][0].update(weight=0.5), "domains (weights)"),
    "duplicate domain id": (lambda d: d["domains"][1].update(id=d["domains"][0]["id"]), "duplicate ids"),
    "bad tier": (lambda d: d["domains"][0].update(tier="C"), "tier"),
    "unknown entity focus": (lambda d: d["domains"][0].update(entity_focus=["nope"]), "unknown classes"),
    "digit string that is not numeric": (lambda d: d["entity_classes"][0].update(digit_string=True), "digit_string requires numeric"),
    "rare subform that does not exist": (lambda d: d["entity_classes"][-1].update(rare_subforms=["nope"]), "rare_subforms"),
    "value form for unknown class": (lambda d: d["value_forms"][0].update(applies_to=["nope"]), "unknown classes"),
    "missing plain phenomenon": (lambda d: d["phenomena"].pop(0), "'none' is required"),
    "bad status": (lambda d: d.update(status="final"), "status"),
}


@pytest.mark.parametrize("name", MUTATIONS)
def test_bad_taxonomies_are_rejected(raw, write, name):
    mutate, expect = MUTATIONS[name]
    data = copy.deepcopy(raw)
    mutate(data)
    with pytest.raises(ConfigError) as err:
        load_taxonomy(write(data))
    assert expect in str(err.value)


def test_a_phenomenon_the_config_does_not_know_is_caught(raw, write):
    data = copy.deepcopy(raw)
    data["phenomena"].append({"id": "extra", "label": "Extra", "definition": "x"})
    cfg = load_config(ROOT / "tests" / "fixtures" / "pipeline_5clip.yaml").pipeline
    problems = check_against_config(load_taxonomy(write(data)).taxonomy, cfg)
    assert problems and "phenomenon" in problems[0]


def test_fingerprint_changes_with_values_not_with_order(raw, write):
    base = load_taxonomy(TAX).fingerprint
    reordered = dict(reversed(list(raw.items())))
    assert load_taxonomy(write(reordered)).fingerprint == base
    changed = copy.deepcopy(raw)
    changed["domains"][0]["topics"] = "something else"
    assert load_taxonomy(write(changed)).fingerprint != base
