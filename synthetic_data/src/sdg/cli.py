"""Minimal command line: validate config, show project info, report config version."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from sdg import __version__
from sdg.cards import ContentRules, ScenarioBank, ScenarioBankError, ScenarioChecker
from sdg.config import ConfigError, ConfigManager, LoadedConfig
from sdg.models import AgeBand, Gender, ScenarioCard, SlotPlan
from sdg.people import PeopleError, PeopleTagger
from sdg.planner import Planner, PlannerError
from sdg.storage import RunStore

STAGES = (
    "frozen scenarios -> planner -> context builder (code) -> ONE writer call: plan, then tagged sentences",
    "plan check -> transcript gates -> similarity -> speech (scripts/single_model/)",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sdg", description="Synthetic transcript generation")
    parser.add_argument("--config-dir", type=Path, default=Path("config"), help="directory with pipeline.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate-config", help="validate configuration and print its fingerprint")
    sub.add_parser("config-version", help="print the active configuration version")
    sub.add_parser("info", help="show package version and pipeline stages")
    plan = sub.add_parser("plan", help="plan slots: write slots.jsonl, plan_report.json and a config snapshot")
    plan.add_argument("--run-id", required=True, help="run directory name under --runs-root")
    plan.add_argument("--runs-root", type=Path, default=Path("runs"))
    plan.add_argument("--bank", type=Path, default=Path("data/scenarios/v3"), help="scenario bank directory")
    plan.add_argument("--resources", type=Path, default=Path("data/resources"), help="people gender word lists")
    plan.add_argument("--domain", action="append", help="plan only this domain (repeatable); counts stay the same")
    plan.add_argument("--scenario-ids", type=Path, help="file with one scenario id per line: keep only those cards' slots of the full plan")
    scen = sub.add_parser("scenarios", help="frozen scenario bank commands")
    scen.add_argument("--bank", type=Path, default=Path("data/scenarios/v3"), help="scenario bank directory")
    ssub = scen.add_subparsers(dest="scenarios_command", required=True)
    imp = ssub.add_parser("import", help="import a ZIP (or directory) of <domain>.jsonl files and freeze it")
    src = imp.add_mutually_exclusive_group(required=True)
    src.add_argument("--archive", type=Path, help="ZIP file (only read)")
    src.add_argument("--source", type=Path, help="directory of .jsonl files (only read)")
    imp.add_argument("--source-label", required=True, help="provenance text recorded in the manifest")
    val = ssub.add_parser("validate", help="run the checker (schema and content rules) and print all errors and warnings")
    val.add_argument("--resources", type=Path, default=Path("data/resources"),
                     help="people word lists, for the check that every gender and age can be voiced (skipped if missing)")
    ssub.add_parser("stats", help="counts per domain and per source, plus manifest hashes")
    show = ssub.add_parser("show", help="print one scenario record as stored")
    show.add_argument("scenario_id")
    ver = ssub.add_parser("verify-freeze", help="verify files against the manifest")
    ver.add_argument("--archive", type=Path, help="also verify against this ZIP")
    ppl = ssub.add_parser("people", help="gender tags of scenario people (role words + overrides)")
    ppl.add_argument("--resources", type=Path, default=Path("data/resources"), help="word list and overrides directory")
    ppl.add_argument("--warnings", action="store_true", help="print only the cases a human should review")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "scenarios":
        return _scenario_command(args)
    if args.command == "plan":
        return _plan_command(args)
    if args.command == "info":
        print(f"sdg {__version__}")
        print("Architecture: ARCHITECTURE.md")
        for line in STAGES:
            print(f"  {line}")
        print("Implemented: scenario bank, people tagger, planner and `sdg plan`; the single-model runner is scripts/single_model/bplus_run.py.")
        return 0
    try:
        loaded = ConfigManager(args.config_dir).load()
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    if args.command == "config-version":
        print(loaded.pipeline.config_version)
    else:
        print(f"OK config_version={loaded.pipeline.config_version} status={loaded.pipeline.status}")
        print(f"domains_version={loaded.domains.domains_version} domains={len(loaded.domains.domains)}")
        print(f"fingerprint={loaded.fingerprint}")
        if loaded.pipeline.status != "approved":
            print("NOTE: status is not 'approved'; values are illustrative, not production settings.")
    return 0


def _content_checker(domains: list[str], resources: Path) -> ScenarioChecker:
    """The bank checker with the content-rule warnings; the gender/age voice check needs the people word lists."""
    unvoiceable = None
    if resources.is_dir():
        tagger = PeopleTagger.from_directory(resources)

        def unvoiceable(card):  # noqa: ANN001, ANN202
            return [f"{g.value}/{a.value}" for g in Gender for a in AgeBand if not tagger.roles_for(card, g, a)]
    else:
        print(f"NOTE: {resources} not found; skipping the gender/age voice check", file=sys.stderr)
    return ScenarioChecker(domains, ContentRules(), unvoiceable)


def _scenario_command(args: argparse.Namespace) -> int:
    try:
        loaded = ConfigManager(args.config_dir).load()
        checker = ScenarioChecker([d.name for d in loaded.domains.domains])
        if args.scenarios_command == "validate":
            checker = _content_checker([d.name for d in loaded.domains.domains], args.resources)
        manifest_file = Path(args.bank) / "manifest.json"
        # A frozen bank names its own version (scen-v1 or scen-v2), so either can be verified whichever one the config points at;
        # `sdg plan` and `sdg run` still insist on the config's version.
        version = json.loads(manifest_file.read_text(encoding="utf-8"))["scenario_set_version"] if manifest_file.is_file() else loaded.pipeline.scenario_set_version
        bank = ScenarioBank(args.bank, version, checker)
        cmd = args.scenarios_command
        if cmd == "import":
            if args.archive:
                bank.import_archive(args.archive)
            else:
                bank.import_collection(args.source)
            m = bank.freeze(args.source_label)
            print(f"frozen {m.card_count} records in {len(m.domain_counts)} domains")
            print(f"content_fingerprint={m.content_fingerprint}")
            print(f"source_archive_sha256={m.source_archive_sha256}")
        elif cmd == "validate":
            report = bank.check()
            for issue in report.issues:
                print(issue.render())
            print(f"{len(report.errors)} errors, {len(report.warnings)} warnings")
            return 0 if report.ok else 1
        elif cmd == "stats":
            bank.load()
            print(f"records={len(bank)} domains={len(bank.domains())}")
            for domain, n in bank.domain_counts().items():
                print(f"  {domain}: {n}")
            m = bank.manifest()
            models: Counter[str] = Counter()
            for g in m.source_provenance:
                models[g.model] += g.count
            print("by source model: " + ", ".join(f"{k}={v}" for k, v in sorted(models.items())))
            print(f"curation: {m.curation_counts or 'none'}; human_review_recorded={m.human_review_recorded}")
            print(f"content_fingerprint={m.content_fingerprint}")
        elif cmd == "show":
            bank.load()
            print(json.dumps(bank.raw(args.scenario_id), ensure_ascii=False, indent=2))
        elif cmd == "people":
            return _people_command(bank.load(), PeopleTagger.from_directory(args.resources), args.warnings)
        elif cmd == "verify-freeze":
            m = bank.verify_freeze(args.archive)
            print(f"OK frozen bank {m.scenario_set_version}: {m.card_count} records, "
                  f"content_fingerprint={m.content_fingerprint}")
            if args.archive:
                print(f"matches archive sha256={m.source_archive_sha256}")
        return 0
    except KeyError as exc:
        print(f"NOT FOUND: {exc.args[0]}", file=sys.stderr)
        return 1
    except (ConfigError, ScenarioBankError, PeopleError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1


def _plan_command(args: argparse.Namespace) -> int:
    try:
        mgr = ConfigManager(args.config_dir)
        loaded = mgr.load()
        checker = ScenarioChecker([d.name for d in loaded.domains.domains])
        bank = ScenarioBank(args.bank, loaded.pipeline.scenario_set_version, checker)
        cards = bank.load()
        tagger = PeopleTagger.from_directory(args.resources)
        tagger.check_overrides(cards)
        if args.domain:
            unknown = set(args.domain) - {c.domain for c in cards}
            if unknown:
                raise ConfigError(f"unknown domains {sorted(unknown)}")
            cards = tuple(c for c in cards if c.domain in set(args.domain))
        store = RunStore(args.runs_root, args.run_id)
        if store.run_dir.exists():
            raise ConfigError(f"{store.run_dir} already exists; runs are append-only, pick a new --run-id")
        planner = Planner(loaded, tagger)
        only = _read_ids(args.scenario_ids) if args.scenario_ids else None
        plans = planner.plan(cards, bank_counts=bank.manifest().domain_counts, only=only)
        report = planner.report(plans, cards)
        _write_run_atomically(store, loaded, plans, report)
    except (ConfigError, ScenarioBankError, PeopleError, PlannerError, ValueError, OSError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    print(f"planned {len(plans)} slots in {len(report['domains'])} domains -> {store.run_dir}")
    print(f"hours from targets={report['hours_from_targets']} (hours_total={report['hours_total']}, "
          f"cap={report['hours_cap']}) mean_target_s={report['mean_target_s']}")
    for domain, d in report["domains"].items():
        print(f"  {domain}: {d['slots']} slots, {d['scenarios']} scenarios, {d['hours']} h")
    print(f"warnings={report['warning_count']} (see plan_report.json)")
    if loaded.pipeline.status != "approved":
        print("NOTE: status is not 'approved'; values are illustrative, not production settings.")
    return 0


def _read_ids(path: Path) -> set[str]:
    """Scenario ids from a text file, one per line; blank lines and lines starting with # are ignored."""
    ids = {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")}
    if not ids:
        raise ValueError(f"{path} lists no scenario ids")
    return ids


def _write_run_atomically(store: RunStore, loaded: LoadedConfig, plans: tuple[SlotPlan, ...],
                          report: dict[str, Any]) -> None:
    """Write the snapshot, slots and report into a hidden staging folder, then rename it to the run folder.

    A run is either complete or absent: a crash part-way leaves only the staging folder (removed on error), and
    the run id stays free to use again.
    """
    store.run_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{store.run_dir.name}.", suffix=".partial", dir=store.run_dir.parent))
    try:
        ConfigManager.write_snapshot(loaded, staging / "config_snapshot.json")
        RunStore(staging.parent, staging.name).append_slot_plans(plans)
        (staging / "plan_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        staging.rename(store.run_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _people_command(cards: tuple[ScenarioCard, ...], tagger: PeopleTagger, warnings_only: bool) -> int:
    tagger.check_overrides(cards)
    counts: Counter[str] = Counter()
    warnings: list[str] = []
    for card in cards:
        for tag in tagger.tag(card):
            counts[tag.gender.value] += 1
            if not warnings_only:
                words = ",".join(tag.words) or "-"
                print(f"{card.scenario_id}\t{tag.role}\t{tag.gender.value}\t{tag.basis}\t{words}\t{tag.pronoun_hint or '-'}")
        warnings.extend(tagger.warnings(card))
        warnings.extend(f"{card.scenario_id}: no person fits a {g.value} speaker"
                        for g in Gender if not tagger.roles_for(card, g))
        warnings.extend(f"{card.scenario_id}: no person fits a {g.value} speaker aged {a.value}"
                        for g in Gender for a in AgeBand if not tagger.roles_for(card, g, a))
    if warnings_only:
        for line in warnings:
            print(line)
    print(f"people={sum(counts.values())} " + " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
          + f" warnings={len(warnings)} fingerprint={tagger.fingerprint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
