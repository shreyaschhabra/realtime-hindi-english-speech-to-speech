from pathlib import Path

from recpipe.cli import main

CONFIG = str(Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "pipeline_5clip.yaml")


def test_config_command_prints_version_fingerprint_and_pending_decisions(capsys):
    assert main(["--config", CONFIG, "config"]) == 0
    out = capsys.readouterr().out
    assert "config_version=rec-v3-2026-10-30" in out and "fingerprint=" in out
    assert "not decided yet" in out and "provider" in out


def test_size_command_prints_the_plan_numbers(capsys):
    assert main(["--config", CONFIG, "size"]) == 0
    out = capsys.readouterr().out
    assert "823 scenarios, 4115 clips, 40.00 h" in out and "124 scenarios" in out


def test_an_invalid_config_exits_with_one(capsys, tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("config_version: x\n", encoding="utf-8")
    assert main(["--config", str(bad), "config"]) == 1
    assert "INVALID" in capsys.readouterr().err


def test_taxonomy_command_prints_counts_per_domain(capsys):
    tax = str(Path(CONFIG).parents[2] / "config" / "taxonomy.yaml")
    assert main(["--config", CONFIG, "--taxonomy", tax, "taxonomy"]) == 0
    out = capsys.readouterr().out
    assert "29 domains (tier A 0.67, tier B 0.33)" in out
    assert "banking_payments" in out and "main  66" in out and "reserve 10" in out


def test_lexicon_command_prints_sizes_and_the_unreviewed_note(capsys):
    root = Path(CONFIG).parents[2]
    args = ["--config", CONFIG, "--taxonomy", str(root / "config" / "taxonomy.yaml"), "--lexicons", str(root / "data" / "lexicons"), "lexicon"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "lexicon_version=rec-lex-v2-2026-10-30" in out and "first_names=575" in out and "unreviewed" in out
