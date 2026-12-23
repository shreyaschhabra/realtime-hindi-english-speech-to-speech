"""Typed, validated, fingerprinted taxonomy for Pipeline R (domains, situations, moments, phenomena, entity classes)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, ValidationError

from recpipe.config import SHARE_TOLERANCE, ConfigError, Contract, PipelineConfig, _check_shares
from recpipe.sizing import largest_remainder


class Domain(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    tier: str
    weight: float = Field(gt=0, le=1)
    label: str = Field(min_length=1)
    topics: str = Field(min_length=1)
    entity_focus: tuple[str, ...] = Field(min_length=1)


class Item(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str = Field(min_length=1)


class Phenomenon(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str = Field(min_length=1)
    definition: str = Field(min_length=1)


class EntityClass(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str = Field(min_length=1)
    numeric: bool
    digit_string: bool
    repairable: bool
    subforms: tuple[str, ...] = ()
    rare_subforms: tuple[str, ...] = ()


class ValueForm(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    applies_to: tuple[str, ...] = Field(min_length=1)
    example_kind: str = Field(min_length=1)


class Taxonomy(Contract):
    taxonomy_version: str = Field(min_length=1)
    status: str
    domains: tuple[Domain, ...] = Field(min_length=1)
    situation_types: tuple[Item, ...] = Field(min_length=1)
    moment_types: tuple[Item, ...] = Field(min_length=1)
    occupations: tuple[str, ...] = Field(min_length=1)
    phenomena: tuple[Phenomenon, ...] = Field(min_length=1)
    entity_classes: tuple[EntityClass, ...] = Field(min_length=1)
    otp_pin_entity_share_max: float = Field(ge=0, le=1)
    value_forms: tuple[ValueForm, ...] = ()


class LoadedTaxonomy(Contract):
    taxonomy: Taxonomy
    fingerprint: str


def _dupes(ids: list[str]) -> list[str]:
    return sorted({i for i in ids if ids.count(i) > 1})


def collect_errors(tax: Taxonomy) -> list[str]:
    errors: list[str] = []
    if tax.status not in ("provisional", "approved"):
        errors.append(f"status must be 'provisional' or 'approved', got {tax.status!r}")
    for label, ids in (("domains", [d.id for d in tax.domains]), ("situation_types", [i.id for i in tax.situation_types]),
                       ("moment_types", [i.id for i in tax.moment_types]), ("phenomena", [p.id for p in tax.phenomena]),
                       ("entity_classes", [e.id for e in tax.entity_classes]), ("value_forms", [v.id for v in tax.value_forms])):
        if _dupes(ids):
            errors.append(f"{label}: duplicate ids {_dupes(ids)}")
    if _dupes(list(tax.occupations)):
        errors.append(f"occupations: duplicates {_dupes(list(tax.occupations))}")
    _check_shares("domains (weights)", {d.id: d.weight for d in tax.domains}, errors)
    bad_tier = sorted({d.tier for d in tax.domains} - {"A", "B"})
    if bad_tier:
        errors.append(f"domains: tier must be A or B, got {bad_tier}")
    classes = {e.id for e in tax.entity_classes}
    for d in tax.domains:
        unknown = [c for c in d.entity_focus if c not in classes]
        if unknown:
            errors.append(f"domain {d.id}: entity_focus names unknown classes {unknown}")
    for e in tax.entity_classes:
        if e.digit_string and not e.numeric:
            errors.append(f"entity class {e.id}: digit_string requires numeric")
        if e.repairable and not e.numeric:
            errors.append(f"entity class {e.id}: repairable requires numeric")
        extra = [s for s in e.rare_subforms if s not in e.subforms]
        if extra:
            errors.append(f"entity class {e.id}: rare_subforms {extra} are not subforms")
    for v in tax.value_forms:
        unknown = [c for c in v.applies_to if c not in classes]
        if unknown:
            errors.append(f"value form {v.id}: applies_to unknown classes {unknown}")
    if "none" not in {p.id for p in tax.phenomena}:
        errors.append("phenomena: the plain case 'none' is required")
    return errors


def check_against_config(tax: Taxonomy, cfg: PipelineConfig) -> list[str]:
    """The config and the taxonomy must agree on the names they share."""
    errors: list[str] = []
    if set(cfg.quotas.phenomenon) != {p.id for p in tax.phenomena}:
        errors.append(f"config quotas.phenomenon keys {sorted(cfg.quotas.phenomenon)} differ from taxonomy phenomena "
                      f"{sorted(p.id for p in tax.phenomena)}")
    if abs(tax.otp_pin_entity_share_max - cfg.coverage.otp_pin_entity_share_max) > SHARE_TOLERANCE:
        errors.append("otp_pin_entity_share_max differs between taxonomy.yaml and pipeline.yaml")
    if cfg.coverage.min_distinct_classes > len(tax.entity_classes):
        errors.append("config coverage.min_distinct_classes exceeds the number of entity classes")
    return errors


def fingerprint_of(tax: Taxonomy) -> str:
    text = json.dumps(tax.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_taxonomy(path: Path) -> LoadedTaxonomy:
    path = Path(path)
    try:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    try:
        tax = Taxonomy.model_validate(raw)
    except ValidationError as exc:
        lines = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        raise ConfigError(f"{path}: {len(lines)} problem(s)\n  " + "\n  ".join(lines)) from exc
    errors = collect_errors(tax)
    if errors:
        raise ConfigError(f"{path}: {len(errors)} problem(s)\n  " + "\n  ".join(errors))
    return LoadedTaxonomy(taxonomy=tax, fingerprint=fingerprint_of(tax))


def domain_counts(tax: Taxonomy, total: int) -> dict[str, int]:
    """Scenarios per domain for ``total`` scenarios: weights dealt by largest remainder, so the parts sum exactly."""
    return largest_remainder(total, {d.id: d.weight for d in tax.domains})


def tier_share(tax: Taxonomy, tier: str) -> float:
    return round(math.fsum(d.weight for d in tax.domains if d.tier == tier), 9)
