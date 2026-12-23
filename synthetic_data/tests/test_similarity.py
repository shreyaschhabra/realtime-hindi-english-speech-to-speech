"""The similarity gate stores accepted items and scores exact cosine inside one domain."""

import pytest

pytest.importorskip("chromadb", reason="install with pip install -e '.[dev]'")

from sdg.config import ConfigManager
from sdg.validation import SimilarityFilter


class _Table:
    def __init__(self, table: dict[str, list[float]]) -> None:
        self._table = table

    @property
    def model_name(self) -> str:
        return "test-embedder"

    def embed(self, texts):
        return [list(self._table[text]) for text in texts]


def _filter(loaded, path, table):
    return SimilarityFilter(_Table(table), loaded, path=path)


def test_first_item_has_no_neighbor_and_a_reopen_finds_it(config_dir, tmp_path):
    loaded = ConfigManager(config_dir).load()
    path = tmp_path / "similarity"
    table = {"cash did not come": [1.0, 0.0], "card stayed blocked": [0.0, 1.0]}
    gate = _filter(loaded, path, table)
    first = gate.check_script("financial_services-001-01", "financial_services", "cash did not come", None)
    assert first.max_cosine is None and first.nearest_id is None
    assert first.threshold == 0.93 and first.mode == "enforce"  # repo config: enforce (with min_shared_4grams) since 1 Nov 2026
    assert not first.blocks
    gate.accept("financial_services-001-01", "financial_services", "script")

    again = _filter(loaded, path, table)
    second = again.check_script("financial_services-001-02", "financial_services", "cash did not come", None)
    assert second.nearest_id == "financial_services-001-01"
    assert second.max_cosine == 1.0
    assert second.blocks
    other_domain = again.check_script("healthcare-001-01", "healthcare", "cash did not come", None)
    assert other_domain.max_cosine is None
    far = again.check_script("financial_services-001-03", "financial_services", "card stayed blocked", None)
    assert far.nearest_id == "financial_services-001-01"
    assert far.max_cosine == 0.0


def test_minimal_pair_halves_skip_each_other_and_ties_keep_the_earlier_item(config_dir, tmp_path):
    loaded = ConfigManager(config_dir).load()
    table = {"line": [1.0, 0.0]}
    gate = _filter(loaded, tmp_path / "similarity", table)
    gate.check_script("financial_services-001-01a", "financial_services", "line", "pair-1")
    gate.accept("financial_services-001-01a", "financial_services", "script")
    half = gate.check_script("financial_services-001-01b", "financial_services", "line", "pair-1")
    assert half.max_cosine is None
    gate.accept("financial_services-001-01b", "financial_services", "script")
    later = gate.check_script("financial_services-002-01", "financial_services", "line", None)
    assert later.nearest_id == "financial_services-001-01a"
    assert later.max_cosine == 1.0


def test_accept_requires_a_check(config_dir, tmp_path):
    import pytest

    loaded = ConfigManager(config_dir).load()
    gate = _filter(loaded, tmp_path / "similarity", {})
    with pytest.raises(ValueError, match="no checked"):
        gate.accept("financial_services-001-01", "financial_services", "script")


def test_enforce_blocks_at_the_script_cutoff(pipeline_raw, write_config, tmp_path):
    pipeline_raw["similarity"]["mode"] = "enforce"
    loaded = ConfigManager(write_config(pipeline_raw)).load()
    table = {"line": [1.0, 0.0], "other": [0.6, 0.8]}
    gate = _filter(loaded, tmp_path / "similarity", table)
    gate.check_script("financial_services-001-01", "financial_services", "line", None)
    gate.accept("financial_services-001-01", "financial_services", "script")
    hit = gate.check_script("financial_services-001-02", "financial_services", "line", None)
    assert hit.blocks and hit.nearest_id == "financial_services-001-01"
    below = gate.check_script("financial_services-001-03", "financial_services", "other", None)
    assert below.max_cosine < 0.9
    assert not below.blocks


def test_checks_use_the_in_memory_set_and_never_reread_the_store(config_dir, tmp_path):
    loaded = ConfigManager(config_dir).load()
    table = {"a": [1.0, 0.0], "b": [0.6, 0.8], "c": [0.8, 0.6]}
    gate = _filter(loaded, tmp_path / "sim", table)
    for item, text in (("financial_services-001-01", "a"), ("financial_services-001-02", "b")):
        gate.check_script(item, "financial_services", text, None)
        gate.accept(item, "financial_services", "script")

    def no_reads():
        raise AssertionError("the store was read again")

    gate._store.rows = no_reads  # every later check and accept must work from memory
    near = gate.check_script("financial_services-001-03", "financial_services", "c", None)
    assert near.nearest_id == "financial_services-001-02" and near.max_cosine == pytest.approx(0.96)
    gate.check_script("financial_services-001-01", "financial_services", "a", None)
    gate.accept("financial_services-001-01", "financial_services", "script")  # re-accept keeps its order
    reopened = _filter(loaded, tmp_path / "sim", table)  # a new filter still loads everything from the store
    tie = reopened.check_script("financial_services-001-09", "financial_services", "a", None)
    assert tie.nearest_id == "financial_services-001-01" and tie.max_cosine == pytest.approx(1.0)
