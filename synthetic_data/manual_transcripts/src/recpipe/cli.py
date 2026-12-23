"""Command line for Pipeline R. Only the commands that exist so far: ``rec config`` and ``rec size``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from recpipe import __version__
from recpipe.config import ConfigError, load_config
from recpipe.sizing import compute_sizing
from recpipe.lexicon import load_lexicons, summary
from recpipe.planner import Planner, PlannerError
from recpipe.runs import RunError, write_plan
from recpipe.taxonomy import check_against_config, domain_counts, load_taxonomy, tier_share

DEFAULT_CONFIG = Path("config/pipeline.yaml")
DEFAULT_TAXONOMY = Path("config/taxonomy.yaml")
DEFAULT_LEXICONS = Path("data/lexicons")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rec", description="Pipeline R: transcripts for manual recording")
    parser.add_argument("--version", action="version", version=f"recpipe {__version__}")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to pipeline.yaml")
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY, help="path to taxonomy.yaml")
    parser.add_argument("--lexicons", type=Path, default=DEFAULT_LEXICONS, help="folder with the lexicon files")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("config", help="validate the config and print its version and fingerprint")
    sub.add_parser("size", help="print how many scenarios and clips the hours target needs")
    sub.add_parser("taxonomy", help="validate the taxonomy against the config and print scenarios per domain")
    sub.add_parser("lexicon", help="validate the lexicons against the taxonomy and print sizes and the fingerprint")
    plan = sub.add_parser("plan", help="deal every clip axis exactly and write a plan run (no model, no network)")
    plan.add_argument("--run-id", required=True, help="new folder name under --runs-root; an existing run is never overwritten")
    plan.add_argument("--runs-root", type=Path, default=Path("runs"))
    run = sub.add_parser("run", help="single-call writer: one model call writes the four clips of a scenario (the pipeline used for the recordings)")
    run.add_argument("--out", type=Path, required=True, help="run folder, for example transcripts/run-001 (resumable: finished scenarios are skipped, answered calls replayed)")
    run.add_argument("--scenarios", type=int, default=None, help="how many scenarios (round-robin over domains); default: every scenario of the pool")
    run.add_argument("--scenario-ids", nargs="*", default=None)
    run.add_argument("--pool", choices=("main", "reserve", "all"), default="main")
    run.add_argument("--workers", type=int, default=12, help="parallel model calls")
    run.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    run.add_argument("--key-env", default="OPENROUTER_API_KEY", help="NAME of the environment variable holding the key (never the key itself)")
    run.add_argument("--model", default=None, help="override generation.clip_writer_model")
    run.add_argument("--temperature", type=float, default=None)
    run.add_argument("--max-tokens", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        loaded = load_config(args.config)
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    cfg = loaded.pipeline
    if args.command == "config":
        print(f"OK config_version={cfg.config_version} status={cfg.status}")
        print(f"fingerprint={loaded.fingerprint}")
        if cfg.status != "approved":
            print("NOTE: status is not 'approved'; every value is provisional.")
        undecided = [k for k, v in cfg.generation.model_dump().items() if v is None]
        if undecided:
            print("NOTE: generation settings not decided yet: " + ", ".join(undecided))
        return 0
    if args.command == "taxonomy":
        try:
            lt = load_taxonomy(args.taxonomy)
        except ConfigError as exc:
            print(f"INVALID: {exc}", file=sys.stderr)
            return 1
        problems = check_against_config(lt.taxonomy, cfg)
        if problems:
            print("INVALID: " + "; ".join(problems), file=sys.stderr)
            return 1
        tax, sz = lt.taxonomy, compute_sizing(cfg)
        print(f"OK taxonomy_version={tax.taxonomy_version} status={tax.status}")
        print(f"fingerprint={lt.fingerprint}")
        print(f"{len(tax.domains)} domains (tier A {tier_share(tax, 'A'):.2f}, tier B {tier_share(tax, 'B'):.2f}), "
              f"{len(tax.situation_types)} situation types, {len(tax.moment_types)} moment types, "
              f"{len(tax.phenomena)} phenomena, {len(tax.entity_classes)} entity classes")
        main_counts, reserve_counts = domain_counts(tax, sz.scenarios_main), domain_counts(tax, sz.scenarios_reserve)
        print(f"scenarios per domain (main {sz.scenarios_main}, reserve {sz.scenarios_reserve}):")
        for d in tax.domains:
            print(f"  {d.id:24} tier {d.tier}  weight {d.weight:.2f}  main {main_counts[d.id]:>3}  reserve {reserve_counts[d.id]:>2}")
        return 0
    if args.command == "lexicon":
        try:
            ll = load_lexicons(args.lexicons, load_taxonomy(args.taxonomy).taxonomy)
        except ConfigError as exc:
            print(f"INVALID: {exc}", file=sys.stderr)
            return 1
        print(f"OK lexicon_version={ll.lexicons.version}")
        print(f"fingerprint={ll.fingerprint}")
        print(", ".join(f"{k}={v}" for k, v in summary(ll.lexicons).items()))
        print("NOTE: every lexicon file is unreviewed (see data/lexicons/REVIEW.md); none may be used for the full run until signed off.")
        return 0
    if args.command == "plan":
        try:
            lt = load_taxonomy(args.taxonomy)
            problems = check_against_config(lt.taxonomy, cfg)
            if problems:
                raise ConfigError("; ".join(problems))
            ll = load_lexicons(args.lexicons, lt.taxonomy)
            sz = compute_sizing(cfg)
            plan = Planner(cfg, lt.taxonomy, ll.lexicons.verb_pairs).plan(sz.scenarios_main, sz.scenarios_reserve)
            snapshot = {"config_version": cfg.config_version, "config_fingerprint": loaded.fingerprint, "taxonomy_version": lt.taxonomy.taxonomy_version,
                        "taxonomy_fingerprint": lt.fingerprint, "lexicon_version": ll.lexicons.version, "lexicon_fingerprint": ll.fingerprint,
                        "planner_version": plan.report["planner_version"], "planner_seed": cfg.planner.seed,
                        "lexicons_reviewed": False, "config_status": cfg.status}
            target = write_plan(args.runs_root, args.run_id, plan, snapshot)
        except (ConfigError, PlannerError, RunError, OSError) as exc:
            print(f"INVALID: {exc}", file=sys.stderr)
            return 1
        rep = plan.report
        print(f"planned {rep['scenarios']} scenarios, {rep['clips']} clips -> {target}")
        for pool, v in rep["pools"].items():
            print(f"  {pool}: {v['scenarios']} scenarios, {v['clips']} clips, {v['hours_from_targets']:.2f} h from targets, mean {v['mean_target_s']:.2f} s")
        print(f"  max share gap {max(a['max_share_gap'] for a in rep['axes'].values() if a['max_share_gap'] is not None):.5f}; "
              f"entities {rep['entity_count_mean']:.2f} per clip, {rep['entities_per_minute']:.1f} per minute")
        print(f"  moments within {rep['moments']['max_gap_from_even']:.1f} of even; contrast pairs {rep['contrast_pairs']['pairs']} (enabled={rep['contrast_pairs']['enabled']})")
        print(f"plan_fingerprint={plan.fingerprint}")
        print("NOTE: lexicons are unreviewed and every config value is provisional; this plan is not approved.")
        return 0
    if args.command == "run":
        return _run_single(args, cfg)
    s = compute_sizing(cfg)
    print(f"mean target {s.mean_target_s:g} s; {cfg.budget.clips_per_scenario} clips per scenario")
    print(f"main:    {s.scenarios_main} scenarios, {s.clips_main} clips, {s.hours_main:.2f} h")
    print(f"reserve: {s.scenarios_reserve} scenarios, {s.clips_reserve} clips, {s.hours_reserve:.2f} h")
    for band in cfg.duration_bands:
        print(f"  {band.name}: {s.band_clips[band.name]} clips ({band.lo:g}-{band.hi:g} s, entities {band.entities[0]}-{band.entities[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def _run_single(args: argparse.Namespace, cfg) -> int:  # type: ignore[no-untyped-def]
    from dataclasses import replace

    from recpipe import live, single
    from recpipe.providers import OpenAICompatible, ProviderError

    try:
        lt = load_taxonomy(args.taxonomy)
        lex = load_lexicons(args.lexicons, lt.taxonomy).lexicons
        settings = single.settings_from_config(cfg)
        settings = replace(settings, model=args.model or settings.model, temperature=settings.temperature if args.temperature is None else args.temperature,
                           max_output_tokens=args.max_tokens or settings.max_output_tokens)
        scenarios, slots = live.make_plan(cfg, lt.taxonomy, lex)
        pool = [s for s in scenarios if args.pool == "all" or s.pool == args.pool]
        chosen = live.pick_scenarios(pool, args.scenarios if args.scenarios is not None else len(pool), args.scenario_ids)
        live.save_settings(args.out, settings, args.base_url, args.key_env, cfg)
        print(f"{len(chosen)} scenarios ({sum(len(slots[s.scenario_id]) for s in chosen)} clips), model {settings.model}, {args.workers} workers -> {args.out}", flush=True)
        client = OpenAICompatible(args.base_url, args.key_env)
        for attempt in range(1, 31):  # the run is resumable: after a provider outage that outlasts the client's own retries, wait and carry on where it stopped
            try:
                rep = single.run_stage(client, settings, chosen, slots, cfg, lt.taxonomy, lex, args.out, args.workers, lambda m: print(m, flush=True))
                break
            except (ProviderError, OSError) as exc:
                print(f"provider error ({exc}); waiting 90 s and resuming (attempt {attempt} of 30)", flush=True)
                time.sleep(90)
        else:
            raise ProviderError("the provider stayed unreachable for 30 resume attempts")
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        (args.out / "finished").write_text("done\n", encoding="utf-8")  # tells scripts/upload_batches.py that no more clips will come
        return 0
    except (ConfigError, ProviderError, single.NotConfigured, ValueError, OSError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
