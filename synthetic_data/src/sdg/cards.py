"""Stage 1: the versioned, freezable scenario bank (ARCHITECTURE.md §5).

``ScenarioChecker`` finds problems in raw records; ``ScenarioBank`` imports, freezes,
loads and queries them. Narratives are never edited or interpreted: free text is
carried through byte-for-byte and the planner will build explicit specs later.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import zipfile
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from sdg.models import (
    CheckIssue,
    CheckReport,
    SCENARIO_SCHEMA_VERSION,
    GeneratorCount,
    RawRecord,
    ScenarioCard,
    ScenarioSetManifest,
    SlotType,
)

MANIFEST_NAME = "manifest.json"
READ_ONLY_MODE = 0o444  # frozen snapshot files are made read-only on disk


class ScenarioBankError(ValueError):
    """Raised when records are invalid, or a frozen snapshot is inconsistent or misused."""


def _error(code: str, message: str, file: str | None = None, line: int | None = None) -> CheckIssue:
    return CheckIssue(severity="error", code=code, message=message, file=file, line=line)


def _warning(code: str, message: str, file: str | None = None, line: int | None = None) -> CheckIssue:
    return CheckIssue(severity="warning", code=code, message=message, file=file, line=line)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def content_fingerprint(records: Iterable[dict[str, Any]]) -> str:
    """SHA-256 over the records sorted by scenario_id. Independent of file layout and key order."""
    ordered = sorted(records, key=lambda r: r["scenario_id"])
    text = json.dumps(ordered, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl_dir(directory: Path) -> tuple[list[RawRecord], list[CheckIssue]]:
    """Parse every ``*.jsonl`` file (sorted by name) into raw records, reporting file:line problems."""
    records: list[RawRecord] = []
    issues: list[CheckIssue] = []
    files = sorted(Path(directory).glob("*.jsonl"))
    if not files:
        issues.append(_error("no_files", f"no .jsonl files in {directory}"))
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            issues.append(_error("unreadable_file", str(exc), path.name))
            continue
        for number, text in enumerate(lines, start=1):
            if not text.strip():
                issues.append(_warning("blank_line", "blank line ignored", path.name, number))
                continue
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                issues.append(_error("malformed_json", f"{exc.msg} (column {exc.colno})", path.name, number))
                continue
            if not isinstance(data, dict):
                issues.append(_error("not_an_object", f"expected a JSON object, got {type(data).__name__}", path.name, number))
                continue
            records.append(RawRecord(file=path.name, line=number, data=data))
    return records, issues


# --------------------------------------------------------------------------- #
# Checker
# --------------------------------------------------------------------------- #

_VALUE_IN_DESCRIPTION = re.compile(
    r"\d|\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|june|july"
    r"|august|september|october|november|december)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ContentRules:
    """The content rules of ARCHITECTURE.md section 5, as inclusive ranges. Checked as warnings, never as errors.

    Story 80-120 words, 3-6 people, 6-10 entities, and no digits, weekdays or months in entity descriptions.
    ``few_people_below`` also reports cards that are inside the people range but have fewer than that many people.
    The limits are code constants, not config, so changing them does not change ``config_version``.
    """

    story_words: tuple[int, int] = (80, 120)
    people: tuple[int, int] = (3, 6)
    entities: tuple[int, int] = (6, 10)
    few_people_below: int = 4



class ScenarioChecker:
    """Deterministic checks on raw records. Reports errors and warnings; never repairs anything.

    Errors: malformed JSONL, schema violations (missing fields, bad people / entities /
    tensions / provenance), duplicate or missing ids, unknown domains, a domain that
    differs from its file name. Warnings: unknown extra top-level fields, missing provenance, empty tensions, repeated
    titles in a domain, repeated roles or entities inside one record.

    With ``content_rules`` it also warns about cards that break the documented content rules (story length, people
    and entity counts, values in entity descriptions: codes ``story_length``, ``people_count``, ``few_people``,
    ``entity_count``, ``entity_value_in_description``). With ``unvoiceable`` (a function from a card to the
    gender/age cells no role can voice, for example ``["female/age_18_30"]``) it adds ``unvoiceable_cell``.
    Without them the checks are off, so fixtures and frozen-bank loading are unchanged.
    """

    def __init__(
        self,
        known_domains: Collection[str] | None = None,
        content_rules: ContentRules | None = None,
        unvoiceable: Callable[[ScenarioCard], Sequence[str]] | None = None,
    ) -> None:
        self._known = frozenset(known_domains) if known_domains is not None else None
        self._rules = content_rules
        self._unvoiceable = unvoiceable

    def check_directory(self, directory: Path) -> CheckReport:
        records, read_issues = read_jsonl_dir(directory)
        return self.check_records(records, read_issues)

    def check_records(self, records: Sequence[RawRecord], prior_issues: Iterable[CheckIssue] = ()) -> CheckReport:
        issues = list(prior_issues)
        first_seen: dict[str, RawRecord] = {}
        titles: dict[tuple[str, str], RawRecord] = {}
        for rec in records:
            issues.extend(self._check_one(rec))
            sid = rec.data.get("scenario_id")
            if isinstance(sid, str):
                if sid in first_seen:
                    prev = first_seen[sid]
                    issues.append(_error("duplicate_id", f"{sid!r} already defined at {prev.file}:{prev.line}", rec.file, rec.line))
                else:
                    first_seen[sid] = rec
            domain, title = rec.data.get("domain"), rec.data.get("title")
            if isinstance(domain, str) and isinstance(title, str):
                key = (domain, title)
                if key in titles:
                    prev = titles[key]
                    issues.append(_warning("duplicate_title", f"same title as {prev.file}:{prev.line}", rec.file, rec.line))
                else:
                    titles[key] = rec
        return CheckReport(issues=tuple(issues))

    def _check_one(self, rec: RawRecord) -> list[CheckIssue]:
        loc = (rec.file, rec.line)
        out: list[CheckIssue] = []
        if not isinstance(rec.data.get("scenario_id"), str) or not rec.data.get("scenario_id"):
            out.append(_error("missing_id", "scenario_id is missing or not a string", *loc))
        try:
            card = ScenarioCard.model_validate(rec.data)
        except ValidationError as exc:
            for err in exc.errors():
                field = ".".join(str(p) for p in err["loc"]) or "<record>"
                out.append(_error("invalid_record", f"{field}: {err['msg']}", *loc))
            return out
        domain = card.domain
        if self._known is not None and domain not in self._known:
            out.append(_error("unknown_domain", f"domain {domain!r} is not in the configured domain list", *loc))
        if domain != Path(rec.file).stem:
            out.append(_error("domain_file_mismatch", f"domain {domain!r} does not match file {rec.file!r}", *loc))
        if card.model_extra:
            out.append(_warning("unknown_field", f"unknown top-level fields kept as-is: {sorted(card.model_extra)}", *loc))
        if card.source is None:
            out.append(_warning("missing_provenance", "record has no source field", *loc))
        if not card.tensions:
            out.append(_warning("empty_tensions", "tensions is empty", *loc))
        roles = Counter(p.role for p in card.people)
        if any(n > 1 for n in roles.values()):
            out.append(_warning("repeated_role", f"roles repeated: {sorted(r for r, n in roles.items() if n > 1)}", *loc))
        pairs = Counter((e.type, e.description) for e in card.entities)
        if any(n > 1 for n in pairs.values()):
            out.append(_warning("repeated_entity", "identical entity (type, description) listed more than once", *loc))
        out.extend(self._content_issues(card, loc))
        return out

    def _content_issues(self, card: ScenarioCard, loc: tuple[str, int]) -> list[CheckIssue]:
        out: list[CheckIssue] = []
        rules = self._rules
        if rules is not None:
            words = len(card.scenario.split())
            low, high = rules.story_words
            if not low <= words <= high:
                out.append(_warning("story_length", f"story has {words} words, documented range {low}-{high}", *loc))
            people = len(card.people)
            low, high = rules.people
            if not low <= people <= high:
                out.append(_warning("people_count", f"{people} people, documented range {low}-{high}", *loc))
            elif people < rules.few_people_below:
                out.append(_warning("few_people", f"{people} people (fewer than {rules.few_people_below})", *loc))
            entities = len(card.entities)
            low, high = rules.entities
            if not low <= entities <= high:
                out.append(_warning("entity_count", f"{entities} entities, documented range {low}-{high}", *loc))
            valued = [e.description for e in card.entities if _VALUE_IN_DESCRIPTION.search(e.description)]
            if valued:
                shown = "; ".join(repr(d) for d in valued[:3])
                out.append(_warning("entity_value_in_description",
                                    f"{len(valued)} entity description(s) hold a digit, weekday or month: {shown}", *loc))
        if self._unvoiceable is not None:
            cells = list(self._unvoiceable(card))
            if cells:
                out.append(_warning("unvoiceable_cell", f"no role can voice: {', '.join(cells)}", *loc))
        return out


# --------------------------------------------------------------------------- #
# Bank
# --------------------------------------------------------------------------- #


class ScenarioBank:
    """A versioned directory of scenario JSONL files, freezable into an immutable snapshot.

    Typical use::

        bank = ScenarioBank(Path("data/scenarios/v1"), "scen-v1", ScenarioChecker(domains))
        bank.import_collection(source_dir)           # byte-for-byte copy, source untouched
        bank.freeze("<where the records came from>")  # manifest + read-only files
        cards = bank.load()                           # validates; verifies the manifest if frozen
        bank.get("telecom-001"); bank.by_domain("telecom"); bank.select(entity_type=SlotType.OTP_CODE)

    Cards are immutable and returned as tuples. No query changes the stored records.
    The source files record no human approval, so every card keeps ``review_status=PENDING``.
    """

    def __init__(self, root: Path, set_version: str, checker: ScenarioChecker | None = None) -> None:
        self._root = Path(root)
        self._set_version = set_version
        self._checker = checker or ScenarioChecker()
        self._archive_sha256: str | None = None
        self._cards: tuple[ScenarioCard, ...] | None = None
        self._raw: dict[str, dict[str, Any]] = {}
        self._by_id: dict[str, ScenarioCard] = {}
        self._by_domain: dict[str, tuple[ScenarioCard, ...]] = {}

    # ---- snapshot lifecycle ------------------------------------------------ #

    @property
    def manifest_path(self) -> Path:
        return self._root / MANIFEST_NAME

    @property
    def is_frozen(self) -> bool:
        return self.manifest_path.is_file()

    def import_collection(self, source_dir: Path) -> tuple[Path, ...]:
        """Copy ``*.jsonl`` files byte-for-byte into the bank directory. The source is only read."""
        source_dir = Path(source_dir)
        if self.is_frozen:
            raise ScenarioBankError(f"{self._root} is frozen; refusing to import")
        if any(self._root.glob("*.jsonl")):
            raise ScenarioBankError(f"{self._root} already contains scenario files; refusing to overwrite")
        sources = sorted(source_dir.glob("*.jsonl"))
        if not sources:
            raise ScenarioBankError(f"no .jsonl files in {source_dir}")
        self._root.mkdir(parents=True, exist_ok=True)
        copied = []
        for src in sources:
            dest = self._root / src.name
            shutil.copyfile(src, dest)
            copied.append(dest)
        self._reset()
        return tuple(copied)

    def import_archive(self, archive: Path) -> tuple[Path, ...]:
        """Extract the ``*.jsonl`` members of a ZIP into the bank directory (the ZIP is only read).

        Only the file's base name is used, so archive paths cannot escape the bank directory;
        macOS ``__MACOSX`` / ``._*`` metadata entries are skipped.
        """
        archive = Path(archive)
        if self.is_frozen:
            raise ScenarioBankError(f"{self._root} is frozen; refusing to import")
        if any(self._root.glob("*.jsonl")):
            raise ScenarioBankError(f"{self._root} already contains scenario files; refusing to overwrite")
        try:
            with zipfile.ZipFile(archive) as zf:
                members = [
                    n for n in zf.namelist()
                    if n.endswith(".jsonl") and not n.startswith("__MACOSX/") and not Path(n).name.startswith("._")
                ]
                names = [Path(n).name for n in members]
                if not members:
                    raise ScenarioBankError(f"no .jsonl files in {archive}")
                if len(set(names)) != len(names):
                    raise ScenarioBankError(f"duplicate file names in {archive}")
                self._root.mkdir(parents=True, exist_ok=True)
                written = []
                for member, name in zip(members, names):
                    dest = self._root / name
                    dest.write_bytes(zf.read(member))
                    written.append(dest)
        except zipfile.BadZipFile as exc:
            raise ScenarioBankError(f"{archive} is not a valid ZIP: {exc}") from exc
        self._archive_sha256 = _sha256_file(archive)
        self._reset()
        return tuple(written)

    def freeze(self, source_collection: str) -> ScenarioSetManifest:
        """Validate, write ``manifest.json`` and make the files read-only. Fails if any error exists."""
        if self.is_frozen:
            raise ScenarioBankError(f"{self._root} is already frozen")
        cards = self._load_checked()
        raw = list(self._raw.values())
        files = {p.name: _sha256_file(p) for p in sorted(self._root.glob("*.jsonl"))}
        gens = Counter((c.source.model, c.source.prompt, c.source.date) for c in cards if c.source)
        cur = Counter(f"{c.curation.status}; human_reviewed={str(c.curation.human_reviewed).lower()}" for c in cards if c.curation)
        manifest = ScenarioSetManifest(
            scenario_set_version=self._set_version,
            frozen=True,
            schema_version=SCENARIO_SCHEMA_VERSION,
            card_count=len(cards),
            unique_id_count=len({c.scenario_id for c in cards}),
            domain_counts=dict(sorted(Counter(c.domain for c in cards).items())),
            source_collection=source_collection,
            source_archive_sha256=self._archive_sha256,
            imported_at=datetime.now(UTC),
            source_provenance=tuple(
                GeneratorCount(model=m, prompt=p, date=d, count=n) for (m, p, d), n in sorted(gens.items())
            ),
            curation_counts=dict(sorted(cur.items())),
            human_review_recorded=any(c.curation and c.curation.human_reviewed for c in cards),
            files=files,
            content_fingerprint=content_fingerprint(raw),
        )
        self.manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        for path in [*self._root.glob("*.jsonl"), self.manifest_path]:
            os.chmod(path, READ_ONLY_MODE)
        return manifest

    def manifest(self) -> ScenarioSetManifest:
        """The stored manifest of a frozen bank."""
        if not self.is_frozen:
            raise ScenarioBankError(f"{self._root} is not frozen (no {MANIFEST_NAME})")
        try:
            return ScenarioSetManifest.model_validate_json(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise ScenarioBankError(f"unreadable manifest {self.manifest_path}: {exc}") from exc

    # ---- loading ----------------------------------------------------------- #

    def load(self) -> tuple[ScenarioCard, ...]:
        """Validate and load all cards. If frozen, also verify files, counts and fingerprint."""
        cards = self._load_checked()
        if self.is_frozen:
            self._verify_manifest(self.manifest())
        return cards

    def verify_freeze(self, archive: Path | None = None) -> ScenarioSetManifest:
        """Re-verify a frozen bank; with ``archive``, also prove it still matches that ZIP."""
        manifest = self.manifest()
        self.load()
        if manifest.schema_version != SCENARIO_SCHEMA_VERSION:
            raise ScenarioBankError(f"schema_version {manifest.schema_version!r} != {SCENARIO_SCHEMA_VERSION!r}")
        if archive is not None:
            archive = Path(archive)
            if manifest.source_archive_sha256 != _sha256_file(archive):
                raise ScenarioBankError(f"{archive} does not match the archive hash recorded in the manifest")
            with zipfile.ZipFile(archive) as zf:
                for name in zf.namelist():
                    if name.endswith(".jsonl") and not name.startswith("__MACOSX/") and not Path(name).name.startswith("._"):
                        if (self._root / Path(name).name).read_bytes() != zf.read(name):
                            raise ScenarioBankError(f"{Path(name).name} differs from the archive member")
        return manifest

    def check(self) -> CheckReport:
        """Run the checker on the bank directory without loading."""
        return self._checker.check_directory(self._root)

    def _load_checked(self) -> tuple[ScenarioCard, ...]:
        records, read_issues = read_jsonl_dir(self._root)
        report = self._checker.check_records(records, read_issues)
        if not report.ok:
            lines = [i.render() for i in report.errors]
            shown = "\n  ".join(lines[:20])
            more = f"\n  ... and {len(lines) - 20} more" if len(lines) > 20 else ""
            raise ScenarioBankError(f"{len(lines)} error(s) in {self._root}:\n  {shown}{more}")
        cards = tuple(ScenarioCard.model_validate(r.data) for r in records)
        self._cards = cards
        self._raw = {r.data["scenario_id"]: r.data for r in records}
        self._by_id = {c.scenario_id: c for c in cards}
        grouped: dict[str, list[ScenarioCard]] = {}
        for c in cards:
            grouped.setdefault(c.domain, []).append(c)
        self._by_domain = {d: tuple(v) for d, v in sorted(grouped.items())}
        return cards

    def _verify_manifest(self, manifest: ScenarioSetManifest) -> None:
        problems = []
        if manifest.scenario_set_version != self._set_version:
            problems.append(f"manifest version {manifest.scenario_set_version!r} != {self._set_version!r}")
        actual_files = {p.name: _sha256_file(p) for p in sorted(self._root.glob("*.jsonl"))}
        if actual_files != manifest.files:
            changed = sorted(set(actual_files.items()) ^ set(manifest.files.items()))
            problems.append(f"file hashes differ from manifest ({len({n for n, _ in changed})} file(s))")
        if len(self._by_id) != manifest.card_count:
            problems.append(f"{len(self._by_id)} records, manifest says {manifest.card_count}")
        if content_fingerprint(self._raw.values()) != manifest.content_fingerprint:
            problems.append("content fingerprint differs from manifest")
        if problems:
            raise ScenarioBankError("frozen snapshot was modified: " + "; ".join(problems))

    def _reset(self) -> None:
        self._cards = None
        self._raw, self._by_id, self._by_domain = {}, {}, {}

    # ---- queries (read-only) ------------------------------------------------ #

    def _loaded(self) -> tuple[ScenarioCard, ...]:
        if self._cards is None:
            raise ScenarioBankError("scenario bank not loaded; call load() first")
        return self._cards

    def __len__(self) -> int:
        return len(self._loaded())

    @property
    def cards(self) -> tuple[ScenarioCard, ...]:
        return self._loaded()

    def get(self, scenario_id: str) -> ScenarioCard:
        self._loaded()
        try:
            return self._by_id[scenario_id]
        except KeyError:
            raise KeyError(f"unknown scenario_id {scenario_id!r}") from None

    def raw(self, scenario_id: str) -> dict[str, Any]:
        """The record as parsed from the file (a copy, so callers cannot alter the bank)."""
        self.get(scenario_id)
        return json.loads(json.dumps(self._raw[scenario_id], ensure_ascii=False))

    def domains(self) -> tuple[str, ...]:
        self._loaded()
        return tuple(self._by_domain)

    def by_domain(self, domain: str) -> tuple[ScenarioCard, ...]:
        self._loaded()
        try:
            return self._by_domain[domain]
        except KeyError:
            raise KeyError(f"unknown domain {domain!r}") from None

    def domain_counts(self) -> dict[str, int]:
        self._loaded()
        return {d: len(v) for d, v in self._by_domain.items()}

    def select(
        self,
        *,
        domain: str | None = None,
        ids: Collection[str] | None = None,
        entity_type: SlotType | None = None,
        predicate: Callable[[ScenarioCard], bool] | None = None,
    ) -> tuple[ScenarioCard, ...]:
        """Cards matching every given filter, in bank order. Nothing is modified."""
        chosen = self.by_domain(domain) if domain is not None else self._loaded()
        id_set = set(ids) if ids is not None else None
        return tuple(
            c
            for c in chosen
            if (id_set is None or c.scenario_id in id_set)
            and (entity_type is None or any(e.type == entity_type for e in c.entities))
            and (predicate is None or predicate(c))
        )
