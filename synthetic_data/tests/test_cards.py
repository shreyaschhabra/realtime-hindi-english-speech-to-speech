"""ScenarioBank / ScenarioChecker against the real frozen bank and small synthetic fixtures."""

import copy
import json
import os
import stat
import zipfile
from pathlib import Path

import pytest

from sdg.cli import main
from sdg.cards import ContentRules, ScenarioBank, ScenarioBankError, ScenarioChecker, content_fingerprint
from sdg.config import ConfigManager
from sdg.models import ReviewStatus, SlotType
from sdg.people import PeopleTagger

REPO = Path(__file__).resolve().parents[1]
BANK_DIR = REPO / "data" / "scenarios" / "v1"
ORIGINAL = Path.home() / "Downloads/syntheticdata-main/data/synthetic/combine_scenario"
ARCHIVE = REPO / "combine_scenario.zip"
EXPECTED_RECORDS, EXPECTED_DOMAINS = 924, 21


@pytest.fixture(scope="module")
def domains():
    return [d.name for d in ConfigManager(REPO / "config").load().domains.domains]


@pytest.fixture(scope="module")
def bank(domains):
    b = ScenarioBank(BANK_DIR, "scen-v1", ScenarioChecker(domains))
    b.load()
    return b


def record(sid="telecom-001", domain="telecom", **over):
    base = {
        "scenario_id": sid, "domain": domain, "title": f"title {sid}", "setting": "a shop",
        "scenario": "Some people argue about a bill.",
        "people": [{"role": "customer", "description": "angry"}],
        "entities": [{"type": "amount_inr", "description": "the bill"}],
        "tensions": ["wrong bill"],
        "source": {"model": "m", "prompt": "p", "date": "2026-10-20"},
    }
    base.update(over)
    return base


def write_dir(path: Path, files: dict[str, list]):
    path.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        (path / name).write_text("\n".join(r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                 encoding="utf-8")
    return path


# ---- the real frozen bank ----------------------------------------------- #

def test_all_records_load(bank):
    assert len(bank) == EXPECTED_RECORDS
    assert len({c.scenario_id for c in bank.cards}) == EXPECTED_RECORDS


def test_all_domains_present(bank, domains):
    assert len(bank.domains()) == EXPECTED_DOMAINS
    assert set(bank.domains()) <= set(domains)  # scen-v1 has the 21 original domains; the config adds 3 (scen-v3)
    assert sum(bank.domain_counts().values()) == EXPECTED_RECORDS
    assert bank.domain_counts()["telecom"] == 35


def test_lookup_by_id_and_domain(bank):
    card = bank.get("financial_services-001")
    assert card.title == "ATM took the debit and gave no cash"
    assert card in bank.by_domain("financial_services")
    assert all(c.domain == "financial_services" for c in bank.by_domain("financial_services"))
    with pytest.raises(KeyError):
        bank.get("nope-001")
    with pytest.raises(KeyError):
        bank.by_domain("nope")


def test_select_filters_without_modifying(bank):
    before = bank.cards
    otp = bank.select(entity_type=SlotType.OTP_CODE)
    assert otp and all(any(e.type == SlotType.OTP_CODE for e in c.entities) for c in otp)
    both = bank.select(domain="telecom", entity_type=SlotType.OTP_CODE)
    assert set(both) <= set(otp) and all(c.domain == "telecom" for c in both)
    assert bank.select(ids=["telecom-001", "telecom-002"]) == tuple(c for c in bank.by_domain("telecom")[:2])
    assert bank.select(predicate=lambda c: len(c.people) > 99) == ()
    assert bank.cards == before


def test_records_are_preserved_exactly(bank):
    """Every loaded card dumps back to exactly the JSON object in the file."""
    for path in sorted(BANK_DIR.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            raw = json.loads(line)
            card = bank.get(raw["scenario_id"])
            assert card.model_dump(mode="json", exclude_unset=True) == raw
            assert card.review_status is ReviewStatus.PENDING  # no approval in the source data
            assert "review_status" not in card.model_dump(mode="json")


def test_raw_returns_a_copy(bank):
    r = bank.raw("telecom-001")
    r["title"] = "changed"
    assert bank.raw("telecom-001")["title"] != "changed"


def test_curated_records_keep_curation_and_origin(bank):
    curated = bank.select(predicate=lambda c: c.curation is not None)
    assert len(curated) == 90
    assert all(c.origin is not None and c.curation.human_reviewed is False for c in curated)


def test_manifest_of_frozen_bank(bank):
    m = bank.manifest()
    assert (m.card_count, m.unique_id_count, m.frozen) == (EXPECTED_RECORDS, EXPECTED_RECORDS, True)
    assert m.scenario_set_version == "scen-v1" and len(m.domain_counts) == EXPECTED_DOMAINS
    assert sum(g.count for g in m.source_provenance) == EXPECTED_RECORDS
    assert m.human_review_recorded is False
    assert m.content_fingerprint == content_fingerprint(bank.raw(c.scenario_id) for c in bank.cards)
    # No read-only check here: Git does not keep file modes, so a fresh clone is writable.
    # The manifest hashes are what protect the committed bank.


@pytest.mark.skipif(not ORIGINAL.is_dir(), reason="original collection not on this machine")
def test_snapshot_matches_original_collection_byte_for_byte():
    originals = sorted(ORIGINAL.glob("*.jsonl"))
    assert len(originals) == EXPECTED_DOMAINS
    for src in originals:
        assert (BANK_DIR / src.name).read_bytes() == src.read_bytes()


def test_fingerprint_deterministic_and_order_independent(bank):
    raws = [bank.raw(c.scenario_id) for c in bank.cards]
    assert content_fingerprint(raws) == content_fingerprint(list(reversed(raws)))
    assert content_fingerprint(raws) == bank.manifest().content_fingerprint
    edited = copy.deepcopy(raws)
    edited[0]["scenario"] += " "
    assert content_fingerprint(edited) != content_fingerprint(raws)


def test_loading_makes_no_network_calls(domains):
    # conftest blocks sockets for every test; reloading the real bank must still work.
    assert len(ScenarioBank(BANK_DIR, "scen-v1", ScenarioChecker(domains)).load()) == EXPECTED_RECORDS


# ---- checker -------------------------------------------------------------- #

def codes(report):
    return {(i.severity, i.code) for i in report.issues}


def test_checker_reports_file_and_line(tmp_path):
    d = write_dir(tmp_path / "b", {"telecom.jsonl": [record("telecom-001"), "{not json", record("telecom-003")]})
    report = ScenarioChecker().check_directory(d)
    issue = next(i for i in report.errors if i.code == "malformed_json")
    assert (issue.file, issue.line) == ("telecom.jsonl", 2)
    assert "telecom.jsonl:2" in issue.render()


def test_checker_detects_duplicates(tmp_path):
    d = write_dir(tmp_path / "b", {"telecom.jsonl": [record("telecom-001"), record("telecom-001", title="other")]})
    report = ScenarioChecker().check_directory(d)
    dup = next(i for i in report.errors if i.code == "duplicate_id")
    assert dup.line == 2 and "telecom.jsonl:1" in dup.message


@pytest.mark.parametrize("name,mutate,code", [
    ("missing id", lambda r: r.pop("scenario_id"), "missing_id"),
    ("missing field", lambda r: r.pop("scenario"), "invalid_record"),
    ("people not a list", lambda r: r.update(people="alice"), "invalid_record"),
    ("empty people", lambda r: r.update(people=[]), "invalid_record"),
    ("person without role", lambda r: r.update(people=[{"description": "x"}]), "invalid_record"),
    ("bad entity type", lambda r: r.update(entities=[{"type": "aadhaar", "description": "x"}]), "invalid_record"),
    ("entity as string", lambda r: r.update(entities=["amount"]), "invalid_record"),
    ("tensions not strings", lambda r: r.update(tensions=[1, 2]), "invalid_record"),
    ("tensions a string", lambda r: r.update(tensions="bad"), "invalid_record"),
    ("domain missing", lambda r: r.pop("domain"), "invalid_record"),
    ("unknown domain", lambda r: r.update(domain="cooking", scenario_id="cooking-001"), "unknown_domain"),
    ("id/domain mismatch", lambda r: r.update(scenario_id="education-001"), "invalid_record"),
    ("source not an object", lambda r: r.update(source="grok"), "invalid_record"),
    ("source missing model", lambda r: r["source"].pop("model"), "invalid_record"),
    ("source bad date", lambda r: r["source"].update(date="yesterday"), "invalid_record"),
    ("curation malformed", lambda r: r.update(curation={"status": "x"}), "invalid_record"),
])
def test_invalid_records_are_errors(tmp_path, name, mutate, code):
    rec = record()
    mutate(rec)
    d = write_dir(tmp_path / "b", {"telecom.jsonl": [rec]})
    report = ScenarioChecker(["telecom", "education"]).check_directory(d)
    assert ("error", code) in codes(report), report.issues
    assert not report.ok


def test_domain_must_match_file_name(tmp_path):
    d = write_dir(tmp_path / "b", {"education.jsonl": [record()]})
    assert ("error", "domain_file_mismatch") in codes(ScenarioChecker().check_directory(d))


def test_non_object_and_empty_dir(tmp_path):
    d = write_dir(tmp_path / "b", {"telecom.jsonl": ["[1, 2]"]})
    assert ("error", "not_an_object") in codes(ScenarioChecker().check_directory(d))
    empty = tmp_path / "empty"
    empty.mkdir()
    assert ("error", "no_files") in codes(ScenarioChecker().check_directory(empty))


def test_warnings_are_separate_from_errors(tmp_path):
    rec = record(tensions=[])
    rec.pop("source")
    d = write_dir(tmp_path / "b", {"telecom.jsonl": [rec, record("telecom-002", title="title telecom-001"), record("telecom-002")]})
    report = ScenarioChecker().check_directory(d)
    assert {"missing_provenance", "empty_tensions"} <= {i.code for i in report.warnings}
    assert "duplicate_id" in {i.code for i in report.errors}
    assert not any(i.severity == "warning" for i in report.errors)


def test_checker_does_not_modify_records(tmp_path):
    rows = [record(tensions=[]), "{bad"]
    d = write_dir(tmp_path / "b", {"telecom.jsonl": rows})
    before = (d / "telecom.jsonl").read_bytes()
    ScenarioChecker().check_directory(d)
    assert (d / "telecom.jsonl").read_bytes() == before


# ---- bank lifecycle --------------------------------------------------------- #

def test_load_raises_with_file_and_line(tmp_path):
    d = write_dir(tmp_path / "b", {"telecom.jsonl": [record(), "{oops"]})
    with pytest.raises(ScenarioBankError, match=r"telecom\.jsonl:2"):
        ScenarioBank(d, "t").load()


def test_queries_require_load(tmp_path):
    with pytest.raises(ScenarioBankError, match="load"):
        ScenarioBank(tmp_path, "t").get("telecom-001")


def test_import_freeze_and_tamper_detection(tmp_path):
    src = write_dir(tmp_path / "src", {"telecom.jsonl": [record("telecom-001"), record("telecom-002")],
                                       "education.jsonl": [record("education-001", "education")]})
    src_bytes = {p.name: p.read_bytes() for p in src.glob("*.jsonl")}
    bank = ScenarioBank(tmp_path / "bank", "t-v1")
    bank.import_collection(src)
    manifest = bank.freeze("unit test fixture")
    assert manifest.card_count == 3 and manifest.domain_counts == {"education": 1, "telecom": 2}
    assert {p.name: p.read_bytes() for p in src.glob("*.jsonl")} == src_bytes  # source untouched
    assert {p.name: p.read_bytes() for p in (tmp_path / "bank").glob("*.jsonl")} == src_bytes
    for path in [*(tmp_path / "bank").glob("*.jsonl"), tmp_path / "bank" / "manifest.json"]:
        assert not os.stat(path).st_mode & stat.S_IWUSR  # freeze makes the snapshot read-only
    with pytest.raises(ScenarioBankError, match="already frozen"):
        bank.freeze("again")
    with pytest.raises(ScenarioBankError, match="frozen"):
        bank.import_collection(src)
    assert len(ScenarioBank(tmp_path / "bank", "t-v1").load()) == 3
    with pytest.raises(ScenarioBankError, match="version"):
        ScenarioBank(tmp_path / "bank", "other").load()
    # tamper: replace a file (read-only files can be replaced, but the hash check must catch it)
    victim = tmp_path / "bank" / "telecom.jsonl"
    os.chmod(victim, 0o644)  # Windows refuses to delete a read-only file
    victim.unlink()
    victim.write_text(json.dumps(record("telecom-001", scenario="edited")) + "\n" + json.dumps(record("telecom-002")) + "\n")
    with pytest.raises(ScenarioBankError, match="modified"):
        ScenarioBank(tmp_path / "bank", "t-v1").load()


def test_freeze_refuses_invalid_bank(tmp_path):
    d = write_dir(tmp_path / "b", {"telecom.jsonl": [record(), record()]})
    bank = ScenarioBank(d, "t")
    with pytest.raises(ScenarioBankError, match="duplicate_id"):
        bank.freeze("x")
    assert not bank.is_frozen


def test_import_refuses_to_overwrite(tmp_path):
    src = write_dir(tmp_path / "src", {"telecom.jsonl": [record()]})
    bank = ScenarioBank(tmp_path / "bank", "t")
    bank.import_collection(src)
    with pytest.raises(ScenarioBankError, match="already contains"):
        bank.import_collection(src)


# ---- archive import, immutability, CLI ------------------------------------- #

def test_unknown_top_level_fields_are_kept_with_a_warning(tmp_path):
    rec = record(reviewer_note="check later")
    d = write_dir(tmp_path / "b", {"telecom.jsonl": [rec]})
    report = ScenarioChecker().check_directory(d)
    assert report.ok and ("warning", "unknown_field") in codes(report)
    bank = ScenarioBank(d, "t")
    (card,) = bank.load()
    assert card.model_extra == {"reviewer_note": "check later"}
    assert card.model_dump(mode="json", exclude_unset=True) == rec


def test_cards_cannot_be_mutated(bank):
    card = bank.get("telecom-001")
    with pytest.raises(Exception):
        card.title = "x"
    with pytest.raises(Exception):
        card.source.model = "x"
    assert isinstance(card.people, tuple) and isinstance(card.entities, tuple) and isinstance(bank.cards, tuple)
    with pytest.raises(AttributeError):
        bank.cards.append(card)
    assert bank.get("telecom-001") is card


def test_source_counts_and_curation_in_manifest(bank):
    m = bank.manifest()
    by_model = {}
    for g in m.source_provenance:
        by_model[g.model] = by_model.get(g.model, 0) + g.count
    assert by_model == {"claude-opus-5-5": 504, "grok-4.7": 420}
    assert m.curation_counts == {"accepted_automated_screen; human_reviewed=false": 90}
    assert m.schema_version == "scenario-card-v1" and m.imported_at.tzinfo is not None


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="combine_scenario.zip not in repo root")
def test_frozen_bank_matches_archive():
    b = ScenarioBank(BANK_DIR, "scen-v1")
    m = b.verify_freeze(ARCHIVE)
    assert m.source_archive_sha256 == __import__("hashlib").sha256(ARCHIVE.read_bytes()).hexdigest()
    with zipfile.ZipFile(ARCHIVE) as zf:
        members = {Path(n).name: n for n in zf.namelist() if n.endswith(".jsonl") and not n.startswith("__MACOSX")}
        assert len(members) == EXPECTED_DOMAINS
        for name, member in members.items():
            assert (BANK_DIR / name).read_bytes() == zf.read(member)


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="combine_scenario.zip not in repo root")
def test_archive_import_hash_is_independent_of_time_and_location(tmp_path, domains):
    fps = []
    for name in ("one", "two"):
        b = ScenarioBank(tmp_path / name, "scen-v1", ScenarioChecker(domains))
        b.import_archive(ARCHIVE)
        fps.append(b.freeze("test import"))
    assert fps[0].content_fingerprint == fps[1].content_fingerprint == ScenarioBank(BANK_DIR, "scen-v1").manifest().content_fingerprint
    assert fps[0].files == fps[1].files and len(fps[0].files) == EXPECTED_DOMAINS
    assert fps[0].card_count == EXPECTED_RECORDS and fps[0].source_archive_sha256 == fps[1].source_archive_sha256


def test_import_archive_ignores_macos_metadata_and_paths(tmp_path):
    zpath = tmp_path / "a.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("combine_scenario/telecom.jsonl", json.dumps(record()) + "\n")
        zf.writestr("__MACOSX/combine_scenario/._telecom.jsonl", "junk")
        zf.writestr("../escape.jsonl", "{}")
    bank = ScenarioBank(tmp_path / "bank", "t")
    written = bank.import_archive(zpath)
    assert sorted(p.name for p in written) == ["escape.jsonl", "telecom.jsonl"]
    assert all(p.parent == tmp_path / "bank" for p in written)
    assert not (tmp_path / "escape.jsonl").exists()


def test_bad_archives_are_rejected(tmp_path):
    (tmp_path / "x.zip").write_text("not a zip")
    with pytest.raises(ScenarioBankError, match="not a valid ZIP"):
        ScenarioBank(tmp_path / "b1", "t").import_archive(tmp_path / "x.zip")
    with zipfile.ZipFile(tmp_path / "e.zip", "w") as zf:
        zf.writestr("readme.txt", "hi")
    with pytest.raises(ScenarioBankError, match="no .jsonl"):
        ScenarioBank(tmp_path / "b2", "t").import_archive(tmp_path / "e.zip")


def test_verify_freeze_detects_wrong_archive(tmp_path):
    zpath = tmp_path / "a.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("telecom.jsonl", json.dumps(record()) + "\n")
    bank = ScenarioBank(tmp_path / "bank", "t")
    bank.import_archive(zpath)
    bank.freeze("fixture")
    assert bank.verify_freeze(zpath).card_count == 1
    other = tmp_path / "b.zip"
    with zipfile.ZipFile(other, "w") as zf:
        zf.writestr("telecom.jsonl", json.dumps(record(title="different")) + "\n")
    with pytest.raises(ScenarioBankError, match="archive hash"):
        bank.verify_freeze(other)


def test_cli_scenarios_commands(capsys, config_dir):
    base = ["--config-dir", str(config_dir), "scenarios", "--bank", str(BANK_DIR.parent / "v3")]  # the config points at scen-v3
    assert main(base + ["validate"]) == 0
    assert "0 errors" in capsys.readouterr().out
    assert main(base + ["stats"]) == 0
    out = capsys.readouterr().out
    assert "records=1029 domains=24" in out and "claude-opus-5-5=540" in out and "grok-4.7=378" in out
    assert main(base + ["show", "telecom-001"]) == 0
    assert json.loads(capsys.readouterr().out)["scenario_id"] == "telecom-001"
    assert main(base + ["show", "nope-001"]) == 1
    assert main(base + ["verify-freeze"]) == 0
    assert "OK frozen bank" in capsys.readouterr().out


def test_cli_validate_reports_errors(capsys, config_dir, tmp_path):
    d = write_dir(tmp_path / "bad", {"telecom.jsonl": [record(), "{oops"]})
    assert main(["--config-dir", str(config_dir), "scenarios", "--bank", str(d), "validate"]) == 1
    assert "telecom.jsonl:2" in capsys.readouterr().out


# ---- content rules (warnings only) ---------------------------------------- #

WORDS = lambda n: " ".join(["word"] * n)  # noqa: E731
PEOPLE = lambda n: [{"role": f"role{i}", "description": "x"} for i in range(n)]  # noqa: E731
ENTITIES = lambda n: [{"type": "amount_inr", "description": f"value number {chr(97 + i)}"} for i in range(n)]  # noqa: E731


def good_card(**over):
    fields = {"scenario": WORDS(100), "people": PEOPLE(5), "entities": ENTITIES(8), **over}
    return record(**fields)


def content_codes(tmp_path, rec, **kw):
    d = write_dir(tmp_path / "b", {"telecom.jsonl": [rec]})
    report = ScenarioChecker(None, ContentRules(), **kw).check_directory(d)
    assert report.ok, "content rules must never be errors"
    return {i.code for i in report.warnings}


def test_content_rules_are_off_by_default(tmp_path):
    d = write_dir(tmp_path / "b", {"telecom.jsonl": [record()]})
    assert not {i.code for i in ScenarioChecker().check_directory(d).warnings} & {
        "story_length", "people_count", "few_people", "entity_count", "entity_value_in_description", "unvoiceable_cell"}


def test_a_card_inside_every_rule_has_no_content_warning(tmp_path):
    assert content_codes(tmp_path, good_card()) == set()


@pytest.mark.parametrize("words,flag", [(79, True), (80, False), (120, False), (121, True)])
def test_story_length_range_is_inclusive(tmp_path, words, flag):
    assert ("story_length" in content_codes(tmp_path, good_card(scenario=WORDS(words)))) is flag


@pytest.mark.parametrize("n,code", [(2, "people_count"), (3, "few_people"), (4, None), (6, None), (7, "people_count")])
def test_people_count_rules(tmp_path, n, code):
    codes_ = content_codes(tmp_path, good_card(people=PEOPLE(n)))
    assert (codes_ & {"people_count", "few_people"}) == ({code} if code else set())


@pytest.mark.parametrize("n,flag", [(5, True), (6, False), (10, False), (11, True)])
def test_entity_count_range_is_inclusive(tmp_path, n, flag):
    assert ("entity_count" in content_codes(tmp_path, good_card(entities=ENTITIES(n)))) is flag


@pytest.mark.parametrize("text,flag", [
    ("the bill of 500", True), ("the Sunday visit", True), ("due in March", True),
    ("the bill", False), ("the first instalment", False), ("it may change", False),
])
def test_entity_description_values(tmp_path, text, flag):
    ents = ENTITIES(7) + [{"type": "date", "description": text}]
    assert ("entity_value_in_description" in content_codes(tmp_path, good_card(entities=ents))) is flag


def test_unvoiceable_cell_uses_the_given_function(tmp_path):
    assert "unvoiceable_cell" in content_codes(tmp_path, good_card(), unvoiceable=lambda c: ["female/age_18_30"])
    assert "unvoiceable_cell" not in content_codes(tmp_path, good_card(), unvoiceable=lambda c: [])


def test_content_checker_does_not_change_the_frozen_bank(domains):
    """Warnings never block loading, and loading with the checker still verifies the manifest and fingerprint."""
    b = ScenarioBank(BANK_DIR, "scen-v1", ScenarioChecker(domains, ContentRules()))
    assert len(b.load()) == EXPECTED_RECORDS
    assert b.manifest().content_fingerprint == "c6ee0ee2bc589cf4c0ac7698090f925d4185cf989489660976f4d7763dd5c128"


def test_real_bank_content_warning_counts(domains):
    """The counts measured in the S1 review (30 Oct). A change here means the bank or a rule changed."""
    from sdg.models import AgeBand, Gender
    tagger = PeopleTagger.from_directory(REPO / "data" / "resources")
    cells = lambda c: [f"{g.value}/{a.value}" for g in Gender for a in AgeBand if not tagger.roles_for(c, g, a)]  # noqa: E731
    report = ScenarioChecker(domains, ContentRules(), cells).check_directory(BANK_DIR)
    assert report.ok
    counts = {}
    for i in report.warnings:
        counts[i.code] = counts.get(i.code, 0) + 1
    assert counts == {"story_length": 31, "entity_count": 46, "entity_value_in_description": 42,
                      "people_count": 1, "few_people": 68, "unvoiceable_cell": 10}  # 1 Nov: religious roles marked male


def test_cli_validate_prints_content_warnings_and_still_succeeds(capsys, config_dir):
    base = ["--config-dir", str(config_dir), "scenarios", "--bank", str(BANK_DIR), "validate", "--resources", str(REPO / "data" / "resources")]
    assert main(base) == 0
    out = capsys.readouterr().out
    assert "0 errors, 198 warnings" in out
    assert "story_length" in out and "unvoiceable_cell" in out

