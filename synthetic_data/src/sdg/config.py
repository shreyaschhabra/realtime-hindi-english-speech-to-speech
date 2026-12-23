"""Versioned configuration: loading, validation, fingerprinting, frozen snapshots.

``pipeline.yaml`` holds every quantitative generation setting; ``domains.yaml`` holds
the domain list and hour shares. Nothing here has defaults for required settings:
a missing or invalid value raises :class:`ConfigError`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, ValidationError

from sdg.models import (
    AgeBand,
    Contract,
    DisfluencyType,
    DomainConfig,
    Gender,
    HardCaseType,
    Mode,
    PairKind,
    Position,
    Register,
    DigitStyle,
)

SHARE_TOLERANCE = 1e-6  # float slack when checking that shares sum to 1
MAX_CLIP_SECONDS = 60  # PS constraint: one speaker per clip, <= 60 s
MINIMAL_PAIR_KEY = "minimal_pair_half"  # hard-case deck entry for minimal-pair halves
LLM_ROLES = ("writer",)  # one call writes the plan and the script; there is no brief call and no judge call
PROMPT_ROLES = ("writer",)


class ConfigError(ValueError):
    """Raised for any missing, malformed or inconsistent configuration."""


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #


class Budget(Contract):
    hours_total: float = Field(gt=0)
    hours_cap: float = Field(gt=0)
    max_scripts_per_scenario: int = Field(gt=0)  # cap; the count per scenario is set by hours (ARCHITECTURE.md §3)
    voices_per_script: int = Field(gt=0)
    words_per_second: float = Field(gt=0)
    minimal_pair_share_cap: float = Field(ge=0, le=1)


class DurationBand(Contract):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    min_s: float = Field(gt=0)
    max_s: float = Field(gt=0)
    share: float = Field(gt=0, le=1)
    target_max_s: float | None = Field(default=None, gt=0)  # caps per-slot targets below max_s (TTS overshoot room)

    @property
    def midpoint_s(self) -> float:
        return (self.min_s + self.max_s) / 2

    @property
    def target_range(self) -> tuple[float, float]:
        """Range the planner spreads per-slot ``target_s`` over."""
        return self.min_s, self.target_max_s if self.target_max_s is not None else self.max_s

    @property
    def target_midpoint_s(self) -> float:
        low, high = self.target_range
        return (low + high) / 2


class DisfluencyBand(Contract):
    min_count: int = Field(ge=0)
    max_count: int = Field(ge=0)
    allowed: tuple[DisfluencyType, ...]


class Quotas(Contract):
    gender: dict[Gender, float]
    speech_register: dict[Register, float]
    age_band: dict[AgeBand, float]
    mode: dict[Mode, float]
    hard_case: dict[str, float]  # HardCaseType values plus MINIMAL_PAIR_KEY
    pair_differs_in: dict[PairKind, float] | None = None  # dealt over minimal pairs; required when pairs have a share
    position: dict[Position, float]
    digit_style: dict[DigitStyle, float]


class ValidationSettings(Contract):
    max_attempts: int = Field(gt=0)  # hard cap on writer calls per slot, whatever the reason for regenerating
    word_count_tolerance: float = Field(gt=0, lt=1)
    word_count_tolerance_over: float | None = Field(default=None, gt=0, lt=1)  # tighter upper side (1 Nov 2026): long clips must stay under 60 s


class SimilaritySettings(Contract):
    model: str = Field(min_length=1)
    mode: Literal["record_only", "enforce"]
    threshold_script: float | None = Field(ge=-1, le=1)
    calibration_version: str | None
    max_script_retries: int = Field(ge=0)
    min_shared_4grams: int = Field(default=0, ge=0)  # enforce: also require this many shared masked 4-word runs (1 Nov 2026)


class LLMRoleSettings(Contract):
    temperature: float = Field(ge=0)
    max_output_tokens: int = Field(gt=0)


class PipelineConfig(Contract):
    config_version: str = Field(min_length=1)
    status: Literal["illustrative", "approved"]
    planner_version: str = Field(min_length=1)
    scenario_set_version: str = Field(min_length=1)
    budget: Budget
    duration_bands: tuple[DurationBand, ...] = Field(min_length=1)
    entities_per_band: dict[str, tuple[int, int]]
    disfluency_per_band: dict[str, DisfluencyBand]
    quotas: Quotas
    mode_allowed_bands: dict[Mode, tuple[str, ...]]
    validation: ValidationSettings
    similarity: SimilaritySettings
    llm: dict[str, LLMRoleSettings]
    prompts: dict[str, str]


class DomainsFile(Contract):
    domains_version: str = Field(min_length=1)
    domains: tuple[DomainConfig, ...] = Field(min_length=1)


class LoadedConfig(Contract):
    """Everything a run depends on, plus the fingerprint that identifies it."""

    pipeline: PipelineConfig
    domains: DomainsFile
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")


# --------------------------------------------------------------------------- #
# Cross-field checks that need no scenario data
# --------------------------------------------------------------------------- #


def _check_shares(label: str, shares: dict, errors: list[str]) -> None:
    if not shares:
        errors.append(f"{label}: no entries")
        return
    if any(v <= 0 for v in shares.values()):
        errors.append(f"{label}: every share must be > 0 (drop the key instead of using 0)")
    total = math.fsum(shares.values())
    if abs(total - 1.0) > SHARE_TOLERANCE:
        errors.append(f"{label}: shares sum to {total:.6f}, expected 1")


def collect_pipeline_errors(cfg: PipelineConfig) -> list[str]:
    """All detectable inconsistencies in ``cfg`` (empty list means valid)."""
    errors: list[str] = []
    b = cfg.budget
    if b.hours_total > b.hours_cap:
        errors.append(f"budget: hours_total {b.hours_total} exceeds hours_cap {b.hours_cap}")

    bands = cfg.duration_bands
    names = [d.name for d in bands]
    if len(set(names)) != len(names):
        errors.append("duration_bands: duplicate band names")
    _check_shares("duration_bands", {d.name: d.share for d in bands}, errors)
    for band in bands:
        if band.min_s >= band.max_s:
            errors.append(f"duration_bands.{band.name}: min_s must be < max_s")
        if band.max_s > MAX_CLIP_SECONDS:
            errors.append(f"duration_bands.{band.name}: max_s {band.max_s} exceeds {MAX_CLIP_SECONDS} s clip limit")
        if band.target_max_s is not None and not band.min_s < band.target_max_s <= band.max_s:
            errors.append(f"duration_bands.{band.name}: need min_s < target_max_s <= max_s")
    for prev, nxt in zip(bands, bands[1:]):
        if nxt.min_s != prev.max_s:
            errors.append(f"duration_bands: {prev.name}->{nxt.name} not contiguous ({prev.max_s} != {nxt.min_s})")

    band_set = set(names)
    if set(cfg.entities_per_band) != band_set:
        errors.append("entities_per_band: keys must equal duration band names")
    for name, (low, high) in cfg.entities_per_band.items():
        if not 0 < low <= high:
            errors.append(f"entities_per_band.{name}: need 0 < min <= max, got [{low}, {high}]")
    if set(cfg.disfluency_per_band) != band_set:
        errors.append("disfluency_per_band: keys must equal duration band names")
    for name, d in cfg.disfluency_per_band.items():
        if d.min_count > d.max_count:
            errors.append(f"disfluency_per_band.{name}: min_count {d.min_count} is above max_count {d.max_count}")
        if (d.min_count > 0 or d.max_count > 0) and not d.allowed:
            errors.append(f"disfluency_per_band.{name}: max_count > 0 needs allowed types")
        if len(set(d.allowed)) != len(d.allowed):
            errors.append(f"disfluency_per_band.{name}: duplicate allowed types")

    q = cfg.quotas
    for label, shares in (
        ("quotas.gender", q.gender), ("quotas.speech_register", q.speech_register), 
        ("quotas.mode", q.mode), ("quotas.hard_case", q.hard_case), ("quotas.position", q.position),
        ("quotas.digit_style", q.digit_style), ("quotas.age_band", q.age_band),
    ):
        _check_shares(label, shares, errors)
    valid_hard = {h.value for h in HardCaseType} | {MINIMAL_PAIR_KEY}
    for key in q.hard_case:
        if key not in valid_hard:
            errors.append(f"quotas.hard_case: unknown key {key!r}")
    pair_share = q.hard_case.get(MINIMAL_PAIR_KEY, 0.0)
    if q.pair_differs_in is not None:
        _check_shares("quotas.pair_differs_in", q.pair_differs_in, errors)
    elif pair_share > 0:
        errors.append(f"quotas.pair_differs_in is required when quotas.hard_case.{MINIMAL_PAIR_KEY} has a share")
    if pair_share > b.minimal_pair_share_cap + SHARE_TOLERANCE:
        errors.append(
            f"quotas.hard_case.{MINIMAL_PAIR_KEY} {pair_share} exceeds minimal_pair_share_cap {b.minimal_pair_share_cap}"
        )

    for mode, allowed in cfg.mode_allowed_bands.items():
        unknown = set(allowed) - band_set
        if unknown:
            errors.append(f"mode_allowed_bands.{mode.value}: unknown bands {sorted(unknown)}")
        if not allowed:
            errors.append(f"mode_allowed_bands.{mode.value}: empty list makes the mode impossible")
    # Every non-trivial hard case needs an entity in every band it may land in.
    # Entities are >= 1 everywhere (checked above), so the only remaining impossible
    # case is a mode restricted to bands the config does not give any share.
    for mode in q.mode:
        restricted = cfg.mode_allowed_bands.get(mode)
        if restricted is not None and not set(restricted) & band_set:
            errors.append(f"mode {mode.value}: no usable duration band")

    v = cfg.validation
    s = cfg.similarity
    # Writer calls on the similarity path: the first one and one per script rewrite. If that exceeds max_attempts the
    # later rewrites can never run (they become REJECT).
    needed = 1 + s.max_script_retries
    if needed > v.max_attempts:
        errors.append(
            f"similarity retries can never all be used: 1 + max_script_retries {s.max_script_retries} = {needed} writer calls, "
            f"but validation.max_attempts {v.max_attempts} caps all regeneration")
    if s.mode == "enforce":
        if s.threshold_script is None or s.calibration_version is None:
            errors.append("similarity.mode=enforce requires threshold_script and calibration_version")
    elif cfg.status == "approved" and s.threshold_script is None:
        errors.append("an approved config must carry a calibrated script similarity threshold")

    if set(cfg.llm) != set(LLM_ROLES):
        errors.append(f"llm: keys must be exactly {sorted(LLM_ROLES)}")
    if set(cfg.prompts) != set(PROMPT_ROLES):
        errors.append(f"prompts: keys must be exactly {sorted(PROMPT_ROLES)}")
    return errors


def collect_domain_errors(domains: DomainsFile) -> list[str]:
    errors: list[str] = []
    names = [d.name for d in domains.domains]
    if len(set(names)) != len(names):
        errors.append("domains: duplicate domain names")
    _check_shares("domains", {d.name: d.share for d in domains.domains}, errors)
    return errors


# --------------------------------------------------------------------------- #
# Manager
# --------------------------------------------------------------------------- #


class ConfigManager:
    """Loads, validates and fingerprints configuration from a config directory.

    Public interface::

        mgr = ConfigManager(Path("config"))
        loaded = mgr.load()                  # LoadedConfig, raises ConfigError
        mgr.write_snapshot(loaded, path)     # freeze for a run
        ConfigManager.load_snapshot(path)    # verified LoadedConfig
        mgr.prompt_hashes(loaded)            # {file name: sha256}
    """

    PIPELINE_FILE = "pipeline.yaml"
    DOMAINS_FILE = "domains.yaml"
    PROMPTS_DIR = "prompts"

    def __init__(self, config_dir: Path) -> None:
        self._dir = Path(config_dir)

    @property
    def config_dir(self) -> Path:
        return self._dir

    def load(self) -> LoadedConfig:
        pipeline = self._parse(self._dir / self.PIPELINE_FILE, PipelineConfig)
        domains = self._parse(self._dir / self.DOMAINS_FILE, DomainsFile)
        errors = collect_pipeline_errors(pipeline) + collect_domain_errors(domains)
        if errors:
            raise ConfigError("invalid configuration:\n  - " + "\n  - ".join(errors))
        return LoadedConfig(
            pipeline=pipeline, domains=domains, fingerprint=self.compute_fingerprint(pipeline, domains)
        )

    @staticmethod
    def compute_fingerprint(pipeline: PipelineConfig, domains: DomainsFile) -> str:
        """Stable SHA-256 over the parsed (not raw) config, so YAML comments/order don't matter."""
        payload = {"pipeline": pipeline.model_dump(mode="json"), "domains": domains.model_dump(mode="json")}
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def write_snapshot(loaded: LoadedConfig, path: Path) -> None:
        """Write a frozen copy of the resolved configuration (refuses to overwrite)."""
        path = Path(path)
        if path.exists():
            raise ConfigError(f"snapshot already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(loaded.model_dump_json(indent=2), encoding="utf-8")

    @staticmethod
    def load_snapshot(path: Path) -> LoadedConfig:
        """Load a snapshot and verify its fingerprint and consistency."""
        try:
            loaded = LoadedConfig.model_validate_json(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise ConfigError(f"cannot load snapshot {path}: {exc}") from exc
        expected = ConfigManager.compute_fingerprint(loaded.pipeline, loaded.domains)
        if expected != loaded.fingerprint:
            raise ConfigError(f"snapshot {path} was modified: fingerprint mismatch")
        errors = collect_pipeline_errors(loaded.pipeline) + collect_domain_errors(loaded.domains)
        if errors:
            raise ConfigError("invalid snapshot:\n  - " + "\n  - ".join(errors))
        return loaded

    def prompt_hashes(self, loaded: LoadedConfig) -> dict[str, str]:
        """SHA-256 of each configured prompt file, keyed by file name."""
        hashes: dict[str, str] = {}
        for role in PROMPT_ROLES:
            name = loaded.pipeline.prompts[role]
            path = self._dir / self.PROMPTS_DIR / name
            if not path.is_file():
                raise ConfigError(f"prompt for role {role!r} not found: {path}")
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return hashes

    @staticmethod
    def _parse(path: Path, model: type[Contract]):
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"cannot read {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: expected a mapping at top level")
        try:
            return model.model_validate(raw)
        except ValidationError as exc:
            raise ConfigError(f"{path}: {exc}") from exc
