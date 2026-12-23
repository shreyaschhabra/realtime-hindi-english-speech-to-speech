"""Typed, validated, fingerprinted config for Pipeline R.

The YAML is read once, validated field by field (pydantic) and then across fields (``collect_errors``). The fingerprint is a
SHA-256 over the canonical JSON of the validated config, so it does not depend on key order, comments or whitespace.
``tests/test_config.py`` ties each ``config_version`` label to a recorded fingerprint, so a value cannot change silently.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

SHARE_TOLERANCE = 1e-9


class ConfigError(ValueError):
    """The config is unreadable or breaks a rule; the message lists every problem."""


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Budget(Contract):
    hours_target: float = Field(gt=0)
    clips_per_scenario: int = Field(ge=1)
    reserve_share: float = Field(ge=0, lt=1)
    hours_cap_ps: float = Field(gt=0)


class DurationBand(Contract):
    name: str = Field(min_length=1)
    lo: float = Field(gt=0)
    hi: float = Field(gt=0)
    share: float = Field(gt=0, le=1)
    entities: tuple[int, int]

    @property
    def mid(self) -> float:
        return (self.lo + self.hi) / 2


class Words(Contract):
    per_second: float = Field(gt=0)
    tolerance: float = Field(gt=0, lt=1)


class AudioLimits(Contract):
    min_seconds: float = Field(gt=0)
    max_seconds: float = Field(gt=0)


class Quotas(Contract):
    gender: dict[str, float]
    age_band: dict[str, float]
    speech_register: dict[str, float]
    tech_familiarity: dict[str, float]
    listener: dict[str, float]
    code_mix: dict[str, float]
    digit_style: dict[str, float]
    position: dict[str, float]
    phenomenon: dict[str, float]
    occupation: Literal["even"]
    situation_type: Literal["even"]
    moment_type: Literal["even"]


class ContrastPairs(Contract):
    enabled: bool
    scenario_share: float = Field(ge=0, le=1)


class Planner(Contract):
    seed: str = Field(min_length=1)


class FactSheet(Contract):
    min_facts: int = Field(ge=1)
    min_numeric_facts: int = Field(ge=0)
    max_shared_values_between_clips: int = Field(ge=0)
    max_clips_per_value: int = Field(ge=1)


class Coverage(Contract):
    min_distinct_classes: int = Field(ge=1)
    max_class_share: float = Field(gt=0, le=1)
    min_numeric_entities: int = Field(ge=0)
    digit_string_clip_share: float = Field(ge=0, le=1)
    person_or_org_clip_share: float = Field(ge=0, le=1)
    otp_pin_entity_share_max: float = Field(ge=0, le=1)
    max_entity_word_share: float = Field(gt=0, le=1)


class ReaderText(Contract):
    max_sentence_words: int = Field(ge=1)
    max_consecutive_number_words: int = Field(ge=1)
    max_digit_string_length: int = Field(ge=1)
    max_unbroken_sentence_seconds: float = Field(gt=0)


class Overlap(Contract):
    seed_vs_cards_cosine_max: float = Field(gt=0, le=1)
    clip_vs_clip_domain_cosine_max: float = Field(gt=0, le=1)
    clip_vs_scenario_siblings_cosine_max: float = Field(gt=0, le=1)
    clip_vs_synthetic_cosine_max: float = Field(gt=0, le=1)
    clip_vs_synthetic_ngram6_share_max: float = Field(ge=0, le=1)
    shared_digit_strings_with_synthetic_max: int = Field(ge=0)
    name_use_max: int = Field(ge=1)
    org_or_place_class_share_max: float = Field(gt=0, le=1)
    opener4_share_max: float = Field(gt=0, le=1)
    phrase6_share_max: float = Field(gt=0, le=1)


class Readers(Contract):
    min_readers_per_scenario: int = Field(ge=1)
    max_hours_per_reader: float = Field(gt=0)
    asr_cer_max: float = Field(ge=0, le=1)


class Generation(Contract):
    """Model settings. ``None`` means the owner has not decided yet; steps that need a value stop and ask."""

    provider: str | None
    seed_writer_model: str | None
    clip_writer_model: str | None
    temperature: float | None
    max_output_tokens: int | None
    max_script_retries: int = Field(ge=0)
    reasoning_max_tokens: int | None = None


class PipelineConfig(Contract):
    config_version: str = Field(min_length=1)
    status: str
    budget: Budget
    duration_bands: tuple[DurationBand, ...] = Field(min_length=1)
    words: Words
    audio: AudioLimits
    quotas: Quotas
    contrast_pairs: ContrastPairs
    planner: Planner
    fact_sheet: FactSheet
    coverage: Coverage
    reader_text: ReaderText
    overlap: Overlap
    readers: Readers
    generation: Generation


class LoadedConfig(Contract):
    pipeline: PipelineConfig
    fingerprint: str


def _check_shares(label: str, shares: dict[str, float], errors: list[str]) -> None:
    if not shares:
        errors.append(f"{label}: no values")
        return
    bad = [k for k, v in shares.items() if not 0 < v <= 1]
    if bad:
        errors.append(f"{label}: shares must be in (0, 1], got {bad}")
    total = sum(shares.values())
    if abs(total - 1) > SHARE_TOLERANCE:
        errors.append(f"{label}: shares sum to {total}, not 1")


def collect_errors(cfg: PipelineConfig) -> list[str]:
    """Rules that span fields. Returns every problem found; an empty list means the config is consistent."""
    errors: list[str] = []
    if cfg.status not in ("provisional", "approved"):
        errors.append(f"status must be 'provisional' or 'approved', got {cfg.status!r}")

    bands = cfg.duration_bands
    names = [b.name for b in bands]
    if len(set(names)) != len(names):
        errors.append("duration_bands: duplicate band names")
    for b in bands:
        if b.lo >= b.hi:
            errors.append(f"duration_bands.{b.name}: lo {b.lo} must be below hi {b.hi}")
        lo_e, hi_e = b.entities
        if lo_e < 1 or lo_e > hi_e:
            errors.append(f"duration_bands.{b.name}: entities {list(b.entities)} must satisfy 1 <= min <= max")
    ordered = sorted(bands, key=lambda b: b.lo)
    for prev, nxt in zip(ordered, ordered[1:]):
        if prev.hi != nxt.lo:
            errors.append(f"duration_bands: {prev.name} ends at {prev.hi} but {nxt.name} starts at {nxt.lo} (bands must touch)")
    _check_shares("duration_bands (shares)", {b.name: b.share for b in bands}, errors)
    if ordered and (ordered[0].lo < cfg.audio.min_seconds or ordered[-1].hi > cfg.audio.max_seconds):
        errors.append(f"duration_bands span {ordered[0].lo}-{ordered[-1].hi} s but audio accepts {cfg.audio.min_seconds}-{cfg.audio.max_seconds} s")
    if cfg.audio.min_seconds >= cfg.audio.max_seconds:
        errors.append("audio: min_seconds must be below max_seconds")
    if cfg.audio.max_seconds > 60:
        errors.append("audio.max_seconds is above the PS cap of 60 s")

    for axis, shares in cfg.quotas.model_dump().items():
        if shares != "even":
            _check_shares(f"quotas.{axis}", shares, errors)

    if cfg.fact_sheet.min_numeric_facts > cfg.fact_sheet.min_facts:
        errors.append("fact_sheet: min_numeric_facts is above min_facts")
    if cfg.fact_sheet.max_clips_per_value > cfg.budget.clips_per_scenario:
        errors.append("fact_sheet: max_clips_per_value is above clips_per_scenario")
    if cfg.budget.hours_target > cfg.budget.hours_cap_ps:
        errors.append("budget: hours_target is above the PS cap")
    if cfg.coverage.min_distinct_classes > 10:
        errors.append("coverage: min_distinct_classes is above the number of entity classes (10)")
    if cfg.generation.temperature is not None and not 0 <= cfg.generation.temperature <= 2:
        errors.append("generation.temperature must be between 0 and 2")
    return errors


def fingerprint_of(cfg: PipelineConfig) -> str:
    dump = cfg.model_dump(mode="json")
    if dump["generation"].get("reasoning_max_tokens") is None:
        dump["generation"].pop("reasoning_max_tokens", None)  # a field added later does not change the fingerprint of configs that leave it unset
    text = json.dumps(dump, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(path: Path) -> LoadedConfig:
    """Read, validate and fingerprint ``pipeline.yaml``. Raises ``ConfigError`` listing every problem."""
    path = Path(path)
    try:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    try:
        cfg = PipelineConfig.model_validate(raw)
    except ValidationError as exc:
        lines = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        raise ConfigError(f"{path}: {len(lines)} problem(s)\n  " + "\n  ".join(lines)) from exc
    errors = collect_errors(cfg)
    if errors:
        raise ConfigError(f"{path}: {len(errors)} problem(s)\n  " + "\n  ".join(errors))
    return LoadedConfig(pipeline=cfg, fingerprint=fingerprint_of(cfg))


def mean_target_seconds(cfg: PipelineConfig) -> float:
    """Share-weighted mean of the band midpoints, rounded to remove float noise."""
    return round(math.fsum(b.share * b.mid for b in cfg.duration_bands), 9)
