"""Typed data contracts shared by every pipeline stage (ARCHITECTURE.md §4-§13).

All models are immutable (``frozen``), reject unknown fields and use tuples for
sequences, so a value that has been validated cannot change afterwards. JSON
round-trips are exact: ``Model.model_validate_json(m.model_dump_json()) == m``.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Iterator, Literal, Protocol, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------- #
# Base
# --------------------------------------------------------------------------- #


class Contract(BaseModel):
    """Base for every schema: immutable, strict about unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    def canonical_json(self) -> str:
        """Deterministic JSON (sorted keys, UTF-8 kept readable) used for hashing."""
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )

    def content_hash(self) -> str:
        """SHA-256 of :meth:`canonical_json`."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Vocabularies (ARCHITECTURE.md §4, §6.2, §8)
# --------------------------------------------------------------------------- #


class SlotType(StrEnum):
    """B1's 18 slot types (registries/slot_types.yaml)."""

    AMOUNT_INR = "amount_inr"
    QUANTITY_UNIT = "quantity_unit"
    PERCENTAGE = "percentage"
    COUNT_OR_ORDINAL = "count_or_ordinal"
    PHONE_NUMBER = "phone_number"
    REFERENCE_ID = "reference_id"
    OTP_CODE = "otp_code"
    PIN_CODE = "pin_code"
    PERSON_NAME = "person_name"
    RELATION = "relation"
    ORGANIZATION = "organization"
    PLACE = "place"
    EVENT = "event"
    ITEM_PRODUCT = "item_product"
    DOCUMENT_OR_SCHEME = "document_or_scheme"
    MEDIA_ENTITY = "media_entity"
    DATE = "date"
    TIME = "time"


# Spoken from a curated list. A brief names one id, or a new surface when none fits.
LIST_SLOT_ORDER: tuple[SlotType, ...] = (
    SlotType.PERSON_NAME,
    SlotType.RELATION,
    SlotType.ORGANIZATION,
    SlotType.PLACE,
    SlotType.EVENT,
    SlotType.ITEM_PRODUCT,
    SlotType.DOCUMENT_OR_SCHEME,
    SlotType.MEDIA_ENTITY,
)
LIST_SLOT_TYPES = frozenset(LIST_SLOT_ORDER)


# Types a self-correction or condition may target (§7 brief checks).
REPAIRABLE_SLOT_TYPES = frozenset(
    {
        SlotType.AMOUNT_INR,
        SlotType.QUANTITY_UNIT,
        SlotType.COUNT_OR_ORDINAL,
        SlotType.PERCENTAGE,
        SlotType.DATE,
        SlotType.TIME,
        SlotType.PHONE_NUMBER,
        SlotType.REFERENCE_ID,
        SlotType.OTP_CODE,
        SlotType.PIN_CODE,
    }
)


class Gender(StrEnum):
    FEMALE = "female"
    MALE = "male"


class Register(StrEnum):
    FORMAL = "formal"
    CASUAL = "casual"


class Mode(StrEnum):
    STRAIGHT = "straight"
    ALREADY_TALKING = "already_talking"
    QUESTION = "question"
    COMPLAINT = "complaint"
    SHORT_HELLO = "short_hello"
    ANNOUNCEMENT = "announcement"
    VOICE_NOTE = "voice_note"


class DigitStyle(StrEnum):
    ENGLISH_NAMES = "english_names"
    HINDI_NAMES = "hindi_names"
    GROUPED = "grouped"              # Hindi two-digit groups: सैंतीस
    ENGLISH_GROUPED = "english_grouped"  # English two-digit groups: थर्टी सेवन


class AgeBand(StrEnum):
    YOUNG = "age_18_30"
    ADULT = "age_31_50"
    SENIOR = "age_51_plus"


class Position(StrEnum):
    EARLY = "early"
    MID = "mid"
    LATE = "late"


class HardCaseType(StrEnum):
    NONE = "none"
    NEGATION = "negation"
    CONDITION = "condition"
    SELF_CORRECTION_ENTITY = "self_correction_entity"
    REFUSAL_CONFIRMATION = "refusal_confirmation"  # added 31 Oct 2026: the speaker clearly refuses, or clearly confirms
    APPROXIMATE_RELATIVE = "approximate_relative"  # added 31 Oct 2026: an amount, time or date said approximately or relative to now


class DisfluencyType(StrEnum):
    """Disfluency catalog (§8.4). Group A = surface, group B = structural."""

    FILLED_PAUSE = "filled_pause"
    DISCOURSE_FILLER = "discourse_filler"
    REPETITION = "repetition"
    PART_WORD_STUTTER = "part_word_stutter"
    PROLONGATION = "prolongation"
    SILENT_PAUSE = "silent_pause"
    FALSE_START = "false_start"
    SELF_CORRECTION = "self_correction"

    @property
    def group(self) -> Literal["A", "B"]:
        return "B" if self in (DisfluencyType.FALSE_START, DisfluencyType.SELF_CORRECTION) else "A"


class ReviewStatus(StrEnum):
    """Human review outcome for a scenario (§5). The frozen bank stays pending. A strike is skipped."""

    PENDING = "pending"
    STRIKE = "strike"


# --------------------------------------------------------------------------- #
# Configuration records that other contracts depend on
# --------------------------------------------------------------------------- #


class DomainConfig(Contract):
    """One domain family and its share of the hour budget (§4.1)."""

    name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    share: float = Field(gt=0, le=1)


# --------------------------------------------------------------------------- #
# Scenario card (§5)
# --------------------------------------------------------------------------- #


class ScenarioPerson(Contract):
    role: str = Field(min_length=1)
    description: str = Field(min_length=1)


class ScenarioEntity(Contract):
    """An entity described in words only; values are chosen later by code."""

    type: SlotType
    description: str = Field(min_length=1)


class ScenarioSource(Contract):
    """Who or what produced the record (``source`` field of the scenario files)."""

    model: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class ScenarioCuration(Contract):
    """Automated or human curation note carried by some records. Kept as found."""

    status: str = Field(min_length=1)
    human_reviewed: bool
    screen: str = Field(min_length=1)
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class ScenarioOrigin(Contract):
    """Where a curated record was taken from."""

    file: str = Field(min_length=1)
    folder: str = Field(min_length=1)
    line: int = Field(gt=0, strict=True)
    scenario_id: str = Field(min_length=1)


SCENARIO_SCHEMA_VERSION = "scenario-card-v1"


class ScenarioCard(Contract):
    """One scenario record exactly as stored; ``model_dump(exclude_unset=True)`` reproduces the source.

    Known fields are validated strictly. Unknown top-level fields are kept (``model_extra``)
    rather than discarded; the checker reports them as warnings.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    scenario_id: str = Field(pattern=r"^[a-z][a-z0-9_]*-\d{3}$")
    domain: str
    title: str = Field(min_length=1)
    setting: str = Field(min_length=1)
    scenario: str = Field(min_length=1)
    people: tuple[ScenarioPerson, ...] = Field(min_length=1)
    entities: tuple[ScenarioEntity, ...] = Field(min_length=1)
    tensions: tuple[str, ...] = ()
    source: ScenarioSource | None = None
    curation: ScenarioCuration | None = None
    origin: ScenarioOrigin | None = None
    # In-memory only, never serialized: the source files record no human approval,
    # so every loaded card is PENDING.
    review_status: ReviewStatus = Field(default=ReviewStatus.PENDING, exclude=True)

    @model_validator(mode="after")
    def _id_matches_domain(self) -> ScenarioCard:
        if not self.scenario_id.startswith(f"{self.domain}-"):
            raise ValueError(f"scenario_id {self.scenario_id!r} does not start with domain {self.domain!r}")
        return self


class RoleGender(StrEnum):
    """Gender a scenario person's role implies (§7). Neutral roles can be voiced by either gender."""

    FEMALE = "female"
    MALE = "male"
    NEUTRAL = "neutral"

    def fits(self, gender: Gender) -> bool:
        return self is RoleGender.NEUTRAL or self.value == gender.value


class PersonTag(Contract):
    """Gender tag of one scenario person, derived by code; the frozen card is never changed.

    ``basis`` says where the tag came from: a gendered word in the role name, a human override, or
    nothing (neutral). ``pronoun_hint`` comes from the description's pronouns and is only a review hint.
    """

    role: str = Field(min_length=1)
    gender: RoleGender
    basis: Literal["role_word", "override", "none"]
    words: tuple[str, ...] = ()  # the role words that decided it
    pronoun_hint: Literal["female", "male", "mixed"] | None = None


class RawRecord(Contract):
    """A parsed JSONL line with its location, before schema validation."""

    file: str
    line: int = Field(gt=0)
    data: dict[str, Any]


class CheckIssue(Contract):
    severity: Literal["error", "warning"]
    code: str = Field(min_length=1)
    message: str
    file: str | None = None
    line: int | None = None

    def render(self) -> str:
        where = f"{self.file}:{self.line}: " if self.file and self.line else (f"{self.file}: " if self.file else "")
        return f"[{self.severity}] {where}{self.code}: {self.message}"


class CheckReport(Contract):
    issues: tuple[CheckIssue, ...] = ()

    @property
    def errors(self) -> tuple[CheckIssue, ...]:
        return tuple(i for i in self.issues if i.severity == "error")

    @property
    def warnings(self) -> tuple[CheckIssue, ...]:
        return tuple(i for i in self.issues if i.severity == "warning")

    @property
    def ok(self) -> bool:
        return not self.errors


class GeneratorCount(Contract):
    """How many records came from one (model, prompt, date) source."""

    model: str
    prompt: str
    date: str
    count: int = Field(gt=0)


class ScenarioSetManifest(Contract):
    """Identity of a frozen scenario bank. Hashes are deterministic; ``imported_at`` is not hashed."""

    scenario_set_version: str = Field(min_length=1)
    frozen: bool
    card_count: int = Field(ge=0)
    schema_version: str = Field(min_length=1)
    unique_id_count: int = Field(ge=0)
    domain_counts: dict[str, int]
    source_collection: str = Field(min_length=1)  # where the records were imported from
    source_archive_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")  # None for directory imports
    imported_at: datetime  # informational only; excluded from every hash
    source_provenance: tuple[GeneratorCount, ...]
    curation_counts: dict[str, int]  # "<status>; human_reviewed=<bool>" -> records
    human_review_recorded: bool  # True only if some record says human_reviewed=true
    files: dict[str, str]  # jsonl file name -> sha256 of its bytes
    content_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")


# --------------------------------------------------------------------------- #
# Planner output and generation specification (§6, §7, §8)
# --------------------------------------------------------------------------- #


class CanonicalValue(Contract):
    """Value chosen by code plus its spoken Level-1 surface (§8.1).

    ``value`` is the canonical text (Decimal string, digit string with leading zeros,
    ISO date, 24 h time, romanized name ...). ``attributes`` records how it was chosen and
    rendered (style, unit, gender, region ...) so it can be re-rendered or audited.
    The surface must be Level-1 text: no ASCII letters or digits.
    """

    type: SlotType
    value: str = Field(min_length=1)
    surface: str = Field(min_length=1)
    attributes: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _surface_is_level1(self) -> CanonicalValue:
        if re.search(r"[A-Za-z0-9]", self.surface):
            raise ValueError(f"surface {self.surface!r} contains ASCII letters or digits")
        return self


class EntityContext(Contract):
    """Optional hints for value selection: scenario domain and speaker/region metadata."""

    domain: str | None = None
    person_gender: Gender | None = None  # restricts person_name / relation choices
    region: str | None = None  # north | south | east | west | central


class EntitySlot(Contract):
    """A canonical value bound to a stable id used by transcript annotations."""

    slot_id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    value: CanonicalValue
    source_description: str = Field(min_length=1)  # the brief's ``from`` text
    value_label: str | None = Field(default=None, min_length=1)  # the brief's ``value_label``, if any


class SpeakerProfile(Contract):
    gender: Gender
    age_band: AgeBand
    speech_register: Register


PairKind = Literal["negation", "self_correction", "condition"]
ListenerGender = Literal["female", "male", "group"]  # "group": plural address (public, family_group)

# Hard-case type of each half of a minimal pair (variant a, variant b); see HardCaseBuilder.build_minimal_pair.
PAIR_HALF_TYPES: dict[str, tuple[HardCaseType, HardCaseType]] = {
    "negation": (HardCaseType.NEGATION, HardCaseType.NEGATION),  # denied vs affirmed
    "self_correction": (HardCaseType.SELF_CORRECTION_ENTITY, HardCaseType.NONE),  # with vs without the correction
    "condition": (HardCaseType.CONDITION, HardCaseType.CONDITION),  # antecedent met vs not met
}


class SlotPlan(Contract):
    """One planner row: quota axes only, no entity values (§6.1 step 4).

    Every axis the config deals as a deck has a field here, so ``slots.jsonl`` records it: profile, mode,
    duration band with the slot's ``target_s``, hard case, digit style and the (soft) hard-part position. A minimal-pair half sets
    ``variant_group_id``, ``pair_differs_in`` and ``pair_half`` together, and its ``hard_case_type`` must be
    the one ``PAIR_HALF_TYPES`` gives for that half.
    """

    slot_id: str = Field(min_length=1)
    scenario_id: str
    domain: str
    profile: SpeakerProfile
    mode: Mode
    duration_band: str = Field(min_length=1)  # planned bucket: a target, re-bucketed by measured length after TTS
    target_s: float = Field(gt=0, le=60)  # this slot's duration target inside the band's target range
    hard_case_type: HardCaseType
    digit_style: DigitStyle
    position: Position | None = None  # requested hard-part position; soft, recorded only
    entity_count_range: tuple[int, int]
    variant_group_id: str | None = None
    pair_differs_in: PairKind | None = None
    pair_half: Literal["a", "b"] | None = None
    seed: str = Field(min_length=1)

    @model_validator(mode="after")
    def _range_ok(self) -> SlotPlan:
        low, high = self.entity_count_range
        if not 0 <= low <= high or high == 0:
            raise ValueError(f"invalid entity_count_range {self.entity_count_range}")
        pair = (self.variant_group_id, self.pair_differs_in, self.pair_half)
        if any(p is not None for p in pair) and any(p is None for p in pair):
            raise ValueError("variant_group_id, pair_differs_in and pair_half are set together")
        if self.pair_differs_in is not None:
            expected = PAIR_HALF_TYPES[self.pair_differs_in][0 if self.pair_half == "a" else 1]
            if self.hard_case_type is not expected:
                raise ValueError(
                    f"half {self.pair_half} of a {self.pair_differs_in} pair has hard_case_type {expected.value}")
        return self


class BriefEntity(Contract):
    """One value the script will carry.

    A scenario description often names several values ("the policy number, the claim number and
    the GST number"), so ``source`` alone does not say which one is meant. ``value_label`` names
    exactly one value in words ("the claim number"). For a list type, ``catalog_id`` is the curated
    row to speak, or ``created_surface`` is a new Devanagari name when no row fits. The two are not
    both set. Entities with the same type, source, label and choice are the same value.
    """

    type: SlotType
    source: str = Field(min_length=1)  # the scenario entity description it draws on (brief JSON: "from")
    value_label: str | None = Field(default=None, min_length=1)  # one value within ``source`` (brief JSON: "value_label")
    # Gender of the named person, chosen by the brief writer from the story (person_name only). None lets the
    # catalog read the entity text (father, mother ...) or pick any name; the speaker's gender is never assumed.
    person_gender: Gender | None = None
    catalog_id: str | None = Field(default=None, min_length=1)  # roman id of one curated row
    created_surface: str | None = Field(default=None, min_length=1)  # spoken Devanagari, when no row fits
    created_value: str | None = Field(default=None, min_length=1)  # short English gloss of created_surface

    @model_validator(mode="after")
    def _gender_only_for_names(self) -> BriefEntity:
        if self.person_gender is not None and self.type is not SlotType.PERSON_NAME:
            raise ValueError("person_gender applies to person_name entities only")
        if self.created_value is not None and self.created_surface is None:
            raise ValueError("created_value needs a created_surface")
        return self

    @property
    def hint(self) -> str:
        """Text the entity catalog matches on: the label if given, else the whole description."""
        return self.value_label or self.source


class Brief(Contract):
    """Free-form story choices made by the brief stage (§7)."""

    speaker_role: str = Field(min_length=1)
    listener_role: str = Field(min_length=1)
    moment: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    entities: tuple[BriefEntity, ...]
    hard_case_target: SlotType | None = None
    # Who the speaker addresses, for Hindi agreement with the listener ("आप आई थीं"): female or male for one
    # person, "group" for public or family_group. A gendered listener role (mother, father) must agree with it.
    listener_gender: ListenerGender | None = None


class BriefIssue(Contract):
    """One reason a brief failed the brief checks (ARCHITECTURE.md §7)."""

    code: str = Field(min_length=1)
    detail: str = Field(min_length=1)

    def render(self) -> str:
        return f"{self.code}: {self.detail}"


class CorrectionKind(StrEnum):
    """How a wrong (reparandum) value relates to the correct one (§8.2)."""

    SCALE_SWAP = "scale_swap"  # same head, different magnitude word: हज़ार -> लाख
    NEARBY_NUMBER = "nearby_number"  # confusable nearby Hindi number: पंद्रह -> पचास
    FRACTION_CHANGE = "fraction_change"  # डेढ़ <-> ढाई, सवा <-> साढ़े
    DATE_CHANGE = "date_change"
    TIME_CHANGE = "time_change"
    DIGIT_SUBSTITUTION = "digit_substitution"
    DIGIT_TRANSPOSITION = "digit_transposition"
    UNIT_SWAP = "unit_swap"  # same number, other measure: किलो -> लीटर, किलो -> ग्राम


_NUMERIC = (CorrectionKind.SCALE_SWAP, CorrectionKind.NEARBY_NUMBER, CorrectionKind.FRACTION_CHANGE)
_DIGITS = (CorrectionKind.DIGIT_SUBSTITUTION, CorrectionKind.DIGIT_TRANSPOSITION)

# Correction kinds that make sense for each repairable slot type.
CORRECTION_KINDS_BY_TYPE: dict[SlotType, tuple[CorrectionKind, ...]] = {
    SlotType.AMOUNT_INR: _NUMERIC,
    SlotType.QUANTITY_UNIT: (*_NUMERIC, CorrectionKind.UNIT_SWAP),
    SlotType.PERCENTAGE: (CorrectionKind.NEARBY_NUMBER, CorrectionKind.FRACTION_CHANGE),
    SlotType.COUNT_OR_ORDINAL: (CorrectionKind.NEARBY_NUMBER,),
    SlotType.DATE: (CorrectionKind.DATE_CHANGE,),
    SlotType.TIME: (CorrectionKind.TIME_CHANGE,),
    SlotType.PHONE_NUMBER: _DIGITS,
    SlotType.REFERENCE_ID: _DIGITS,
    SlotType.OTP_CODE: _DIGITS,
    SlotType.PIN_CODE: _DIGITS,
}


class NegatedAction(StrEnum):
    """Curated claims that can be denied or affirmed."""

    PAID = "paid"
    SENT = "sent"
    RECEIVED = "received"
    REFUNDED = "refunded"
    APPROVED = "approved"
    ORDERED = "ordered"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"
    BOOKED = "booked"
    SIGNED = "signed"
    SHARED = "shared"
    APPLIED = "applied"
    CALLED = "called"
    AGREED = "agreed"


class NegationSpec(Contract):
    """An explicit claim and whether the speaker denies or affirms it."""

    action: NegatedAction
    object_slot_id: str | None = None  # entity the claim is about, if any
    polarity: Literal["negated", "affirmed"]


class Comparator(StrEnum):
    BY = "by"  # date/time: no later than
    BEFORE = "before"
    AFTER = "after"
    AT_LEAST = "at_least"  # amount / quantity / count / percentage
    AT_MOST = "at_most"
    MATCHES = "matches"  # digit strings
    DIFFERS = "differs"


class ConsequentAction(StrEnum):
    """Curated results a condition can lead to."""

    WILL_CANCEL = "will_cancel"
    WILL_PAY = "will_pay"
    WILL_COMPLAIN = "will_complain"
    WILL_WAIT = "will_wait"
    WILL_REFUND = "will_refund"
    WILL_RESCHEDULE = "will_reschedule"
    WILL_ESCALATE = "will_escalate"
    WILL_PROCEED = "will_proceed"
    WILL_NOT_PROCEED = "will_not_proceed"


class ConditionSpec(Contract):
    """If <target entity satisfies comparator> then <consequent>. Relation is explicit.

    ``unless`` already negates the antecedent, so ``unless`` with ``not_met`` (a double negative such as
    "unless it does not arrive by the fifteenth") is not allowed.
    """

    relation: Literal["if_then", "unless"]
    comparator: Comparator
    antecedent_polarity: Literal["met", "not_met"]
    consequent: ConsequentAction

    @model_validator(mode="after")
    def _no_double_negative(self) -> ConditionSpec:
        if self.relation == "unless" and self.antecedent_polarity == "not_met":
            raise ValueError("'unless' with antecedent_polarity 'not_met' is a double negative; use 'if_then'")
        return self


COMPARATORS_BY_TYPE: dict[SlotType, tuple[Comparator, ...]] = {
    SlotType.DATE: (Comparator.BY, Comparator.BEFORE, Comparator.AFTER),
    SlotType.TIME: (Comparator.BY, Comparator.BEFORE, Comparator.AFTER),
    SlotType.AMOUNT_INR: (Comparator.AT_LEAST, Comparator.AT_MOST),
    SlotType.QUANTITY_UNIT: (Comparator.AT_LEAST, Comparator.AT_MOST),
    SlotType.PERCENTAGE: (Comparator.AT_LEAST, Comparator.AT_MOST),
    SlotType.COUNT_OR_ORDINAL: (Comparator.AT_LEAST, Comparator.AT_MOST),
    SlotType.PHONE_NUMBER: (Comparator.MATCHES, Comparator.DIFFERS),
    SlotType.REFERENCE_ID: (Comparator.MATCHES, Comparator.DIFFERS),
    SlotType.OTP_CODE: (Comparator.MATCHES, Comparator.DIFFERS),
    SlotType.PIN_CODE: (Comparator.MATCHES, Comparator.DIFFERS),
}

_C = ConsequentAction
_WHEN = (_C.WILL_CANCEL, _C.WILL_RESCHEDULE, _C.WILL_WAIT, _C.WILL_COMPLAIN, _C.WILL_ESCALATE, _C.WILL_PROCEED,
         _C.WILL_NOT_PROCEED, _C.WILL_PAY)
_HOW_MUCH = (_C.WILL_PAY, _C.WILL_REFUND, _C.WILL_COMPLAIN, _C.WILL_PROCEED, _C.WILL_NOT_PROCEED, _C.WILL_CANCEL)
_CODE = (_C.WILL_PROCEED, _C.WILL_NOT_PROCEED, _C.WILL_COMPLAIN, _C.WILL_ESCALATE, _C.WILL_CANCEL)

# Consequents that make sense after a condition on each slot type (an OTP that matches does not lead to a refund).
CONSEQUENTS_BY_TYPE: dict[SlotType, tuple[ConsequentAction, ...]] = {
    SlotType.DATE: _WHEN,
    SlotType.TIME: _WHEN,
    SlotType.AMOUNT_INR: (*_HOW_MUCH, _C.WILL_ESCALATE),
    SlotType.QUANTITY_UNIT: _HOW_MUCH,
    SlotType.PERCENTAGE: _HOW_MUCH,
    SlotType.COUNT_OR_ORDINAL: _HOW_MUCH,
    SlotType.PHONE_NUMBER: _CODE,
    SlotType.REFERENCE_ID: _CODE,
    SlotType.OTP_CODE: _CODE,
    SlotType.PIN_CODE: _CODE,
}


class HardCaseSpec(Contract):
    """Hard case built by code on a target entity (§8.2). Semantics only; no transcript text."""

    type: HardCaseType
    target_slot_id: str | None = None
    wrong: CanonicalValue | None = None  # self-correction reparandum value
    correction_kind: CorrectionKind | None = None
    edit_term: str | None = None  # e.g. "सॉरी"; None means no editing term
    negation: NegationSpec | None = None
    condition: ConditionSpec | None = None
    act: Literal["refuse", "confirm"] | None = None  # refusal_confirmation only
    position: Position | None = None

    @model_validator(mode="after")
    def _fields_match_type(self) -> HardCaseSpec:
        t = self.type
        used = {
            "target_slot_id": self.target_slot_id, "wrong": self.wrong, "correction_kind": self.correction_kind,
            "edit_term": self.edit_term, "negation": self.negation, "condition": self.condition, "act": self.act,
        }
        allowed: set[str] = {
            HardCaseType.NONE: set(),
            HardCaseType.SELF_CORRECTION_ENTITY: {"target_slot_id", "wrong", "correction_kind", "edit_term"},
            HardCaseType.NEGATION: {"target_slot_id", "negation"},
            HardCaseType.CONDITION: {"target_slot_id", "condition"},
            HardCaseType.REFUSAL_CONFIRMATION: {"act"},
            HardCaseType.APPROXIMATE_RELATIVE: {"target_slot_id"},
        }[t]
        extra = sorted(k for k, v in used.items() if v is not None and k not in allowed)
        if extra:
            raise ValueError(f"hard case {t.value!r} must not carry {extra}")
        if t is HardCaseType.SELF_CORRECTION_ENTITY and (
            not self.target_slot_id or self.wrong is None or self.correction_kind is None
        ):
            raise ValueError("self_correction_entity requires target_slot_id, wrong and correction_kind")
        if t is HardCaseType.REFUSAL_CONFIRMATION and self.act is None:
            raise ValueError("refusal_confirmation requires act")
        if t is HardCaseType.APPROXIMATE_RELATIVE and not self.target_slot_id:
            raise ValueError("approximate_relative requires target_slot_id")
        if t is HardCaseType.NEGATION and self.negation is None:
            raise ValueError("negation requires a NegationSpec")
        if t is HardCaseType.CONDITION and (not self.target_slot_id or self.condition is None):
            raise ValueError("condition requires target_slot_id and a ConditionSpec")
        if t is HardCaseType.NEGATION and self.target_slot_id != (self.negation.object_slot_id if self.negation else None):
            raise ValueError("negation target_slot_id must equal negation.object_slot_id")
        return self


class DisfluencyBudget(Contract):
    """``min_count`` is the floor. ``count`` is the ceiling."""

    min_count: int = Field(default=0, ge=0)
    count: int = Field(ge=0)
    allowed: tuple[DisfluencyType, ...]

    @model_validator(mode="after")
    def _consistent(self) -> DisfluencyBudget:
        if self.min_count > self.count:
            raise ValueError("disfluency min_count is above the ceiling")
        if self.count > 0 and not self.allowed:
            raise ValueError("a positive disfluency count needs at least one allowed type")
        if len(set(self.allowed)) != len(self.allowed):
            raise ValueError("allowed disfluency types must be unique")
        return self


class GenerationSpec(Contract):
    """Everything the writer needs, frozen before any transcript is written (§8.5).

    The spec is immutable and hashable by content: ``spec.content_hash()`` is stored
    in provenance so a replayed run can prove it used the identical spec.
    """

    script_id: str = Field(min_length=1)
    scenario_id: str
    scenario_set_version: str
    domain: str
    brief: Brief
    profile: SpeakerProfile
    mode: Mode
    duration_band: str
    word_target: int = Field(gt=0)
    slots: tuple[EntitySlot, ...] = Field(min_length=1)
    hard_case: HardCaseSpec
    digit_style: DigitStyle
    disfluency_budget: DisfluencyBudget
    variant_group_id: str | None = None
    listener_gender: ListenerGender | None = None  # resolved from the people tags and the brief; None if not known
    seed: str = Field(min_length=1)
    config_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    planner_version: str = Field(min_length=1)

    @model_validator(mode="after")
    def _internally_consistent(self) -> GenerationSpec:
        ids = [s.slot_id for s in self.slots]
        if len(set(ids)) != len(ids):
            raise ValueError("slot_ids must be unique")
        if not self.script_id.startswith(f"{self.scenario_id}-"):
            raise ValueError("script_id must start with scenario_id")
        target = self.hard_case.target_slot_id
        if target is not None:
            slot = next((s for s in self.slots if s.slot_id == target), None)
            if slot is None:
                raise ValueError(f"hard_case target {target!r} is not a slot")
            if self.hard_case.wrong is not None and self.hard_case.wrong.type != slot.value.type:
                raise ValueError("hard_case wrong value type differs from target slot type")
            if self.hard_case.type in (HardCaseType.SELF_CORRECTION_ENTITY, HardCaseType.CONDITION) and (
                slot.value.type not in REPAIRABLE_SLOT_TYPES
            ):
                raise ValueError(f"slot type {slot.value.type} cannot take {self.hard_case.type}")
            kind = self.hard_case.correction_kind
            if kind is not None and kind not in CORRECTION_KINDS_BY_TYPE.get(slot.value.type, ()):
                raise ValueError(f"correction kind {kind} is not compatible with {slot.value.type}")
            cond = self.hard_case.condition
            if cond is not None and cond.comparator not in COMPARATORS_BY_TYPE.get(slot.value.type, ()):
                raise ValueError(f"comparator {cond.comparator} is not compatible with {slot.value.type}")
            if cond is not None and cond.consequent not in CONSEQUENTS_BY_TYPE.get(slot.value.type, ()):
                raise ValueError(f"consequent {cond.consequent} is not compatible with {slot.value.type}")
        neg = self.hard_case.negation
        if neg is not None and neg.object_slot_id is not None and neg.object_slot_id not in ids:
            raise ValueError(f"negation object {neg.object_slot_id!r} is not a slot")
        return self

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, text: str) -> GenerationSpec:
        return cls.model_validate_json(text)


# --------------------------------------------------------------------------- #
# Annotated transcript (§9). Segment kinds are a discriminated union.
# --------------------------------------------------------------------------- #


#: Bracket tags the speech model would either speak or treat as markup. They belong in a delivery segment.
_MARKUP_IN_SPEECH = re.compile(r"\[[A-Za-z][^\[\]]*\]")


def _reject_markup(value: str, where: str) -> str:
    if _MARKUP_IN_SPEECH.search(value):
        raise ValueError(f"markup in {where} would be spoken or would enter the verbatim line; use a delivery segment")
    return value


class TextSegment(Contract):
    kind: Literal["text"] = "text"
    t: str = Field(min_length=1)

    @model_validator(mode="after")
    def _spoken_text_has_no_markup(self) -> TextSegment:
        _reject_markup(self.t, "text")
        return self


class EntitySegment(Contract):
    """Spoken occurrence of a spec slot; ``wrong`` marks a reparandum value."""

    kind: Literal["entity"] = "entity"
    slot_id: str = Field(min_length=1)
    t: str = Field(min_length=1)
    variant: Literal["correct", "wrong"] = "correct"

    @model_validator(mode="after")
    def _surface_has_no_markup(self) -> EntitySegment:
        _reject_markup(self.t, "entity")
        return self


class DisfluencySegment(Contract):
    """Surface (group A) disfluency or a false start. Pauses and repairs have own kinds."""

    kind: Literal["disfluency"] = "disfluency"
    type: DisfluencyType
    t: str = Field(min_length=1)

    @model_validator(mode="after")
    def _not_a_dedicated_kind(self) -> DisfluencySegment:
        if self.type in (DisfluencyType.SILENT_PAUSE, DisfluencyType.SELF_CORRECTION):
            raise ValueError(f"{self.type} has its own segment kind (pause / repair)")
        _reject_markup(self.t, "disfluency")
        return self


class PauseSegment(Contract):
    """Silent pause: no spoken text, omitted from verbatim, becomes a pause tag on the speech line."""

    kind: Literal["pause"] = "pause"
    duration_ms: int = Field(gt=0)


class DeliverySegment(Contract):
    """Gemini TTS markup. Omitted from the verbatim line. The speech model hears the sound, the style, or the pause.

    Tags that the model speaks as English words ([scared], [curious], [bored]) and [robotic] are not in this list.
    """

    kind: Literal["delivery"] = "delivery"
    tag: Literal[
        "[sigh]",
        "[laughing]",
        "[uhm]",
        "[sarcasm]",
        "[shouting]",
        "[whispering]",
        "[extremely fast]",
        "[short pause]",
        "[medium pause]",
        "[long pause]",
    ]


LeafSegment = Annotated[
    Union[TextSegment, EntitySegment, DisfluencySegment], Field(discriminator="kind")
]


class RepairSegment(Contract):
    """Self-correction: wrong value, editing term, corrected value (§8.2, §9)."""

    kind: Literal["repair"] = "repair"
    reparandum: tuple[LeafSegment, ...] = Field(min_length=1)
    edit: str | None = None
    repair: tuple[LeafSegment, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _entity_variants(self) -> RepairSegment:
        if any(isinstance(s, EntitySegment) and s.variant != "wrong" for s in self.reparandum):
            raise ValueError("entities inside a reparandum must have variant='wrong'")
        if any(isinstance(s, EntitySegment) and s.variant != "correct" for s in self.repair):
            raise ValueError("entities inside a repair must have variant='correct'")
        if self.edit is not None:
            _reject_markup(self.edit, "repair edit")
        return self


class NegationSegment(Contract):
    """A claim and its polarity. The words stay in verbatim and in the clean translation view."""

    kind: Literal["negation"] = "negation"
    polarity: Literal["negated", "affirmed"]
    object_slot_id: str | None = None
    segments: tuple[LeafSegment, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _object_is_inside(self) -> NegationSegment:
        if self.object_slot_id is None:
            return self
        ids = [s.slot_id for s in self.segments if isinstance(s, EntitySegment)]
        if self.object_slot_id not in ids:
            raise ValueError("negation object_slot_id must appear as an entity inside the claim")
        return self


class ConditionSegment(Contract):
    """An if-then or unless. Both halves stay in verbatim and in the clean translation view."""

    kind: Literal["condition"] = "condition"
    relation: Literal["if_then", "unless"]
    target_slot_id: str = Field(min_length=1)
    antecedent: tuple[LeafSegment, ...] = Field(min_length=1)
    consequent: tuple[LeafSegment, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _target_is_in_antecedent(self) -> ConditionSegment:
        ids = [s.slot_id for s in self.antecedent if isinstance(s, EntitySegment)]
        if self.target_slot_id not in ids:
            raise ValueError("condition target_slot_id must appear as an entity inside the antecedent")
        return self


Segment = Annotated[
    Union[
        TextSegment, EntitySegment, DisfluencySegment, PauseSegment, DeliverySegment,
        RepairSegment, NegationSegment, ConditionSegment,
    ],
    Field(discriminator="kind"),
]


class Sentence(Contract):
    segments: tuple[Segment, ...] = Field(min_length=1)


class AnnotatedTranscript(Contract):
    """Single source of truth; every downstream view is derived from these tags."""

    sentences: tuple[Sentence, ...] = Field(min_length=1)
    speaker_gender_used: Gender
    mode_used: Mode

    def iter_segments(self) -> Iterator[Segment | LeafSegment]:
        """Depth-first walk including the parts inside repairs, negations and conditions."""
        for sentence in self.sentences:
            for seg in sentence.segments:
                yield seg
                if isinstance(seg, RepairSegment):
                    yield from seg.reparandum
                    yield from seg.repair
                elif isinstance(seg, NegationSegment):
                    yield from seg.segments
                elif isinstance(seg, ConditionSegment):
                    yield from seg.antecedent
                    yield from seg.consequent


# --------------------------------------------------------------------------- #
# Views (§11)
# --------------------------------------------------------------------------- #


class EntitySpan(Contract):
    slot_id: str
    type: SlotType
    value: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)  # character offsets into verbatim_l1
    variant: Literal["correct", "wrong"] = "correct"  # "wrong" is the reparandum of a self-correction

    @model_validator(mode="after")
    def _ordered(self) -> EntitySpan:
        if self.end <= self.start:
            raise ValueError("span end must be after start")
        return self


class TTSChunk(Contract):
    text: str = Field(min_length=1)
    pause_after_ms: int = Field(ge=0, default=0)


class TranscriptViews(Contract):
    verbatim_l1: str
    clean_for_mt: str
    tts_input: tuple[TTSChunk, ...]
    entity_spans: tuple[EntitySpan, ...]
    sim_text: str
    sentence_ends: tuple[int, ...] = ()  # character offset just after each sentence's last character in verbatim_l1
    tts_spoken: str = ""  # verbatim plus delivery tags and pause tags; this is the speech-model input


# --------------------------------------------------------------------------- #
# Validation (§10): deterministic checks, similarity (§12) and the decision policy.
# No LLM validates transcripts. Similarity is kept apart from the checks.
# --------------------------------------------------------------------------- #


class CheckName(StrEnum):
    """The deterministic check catalog. Meaning rules are not in this list; the judge reads those."""

    SCHEMA = "schema"  # the writer output parses into AnnotatedTranscript
    ENTITY_PRESENCE = "entity_presence"  # every spec slot occurs, exact surface after normalization
    ENTITY_VALUES_EXACT = "entity_values_exact"  # entity text equals the spec surface; no unplanned entity values
    SLOT_REFERENCES = "slot_references"  # every entity tag points to a spec slot
    REPAIR_ORDER = "repair_order"  # wrong value -> editing term -> correct value, as specified
    HARD_CASE_STRUCTURE = "hard_case_structure"  # required tags/structure for the specified hard case exist
    NEGATION_SEMANTICS = "negation_semantics"  # code can only gather evidence: always REVIEW
    CONDITION_SEMANTICS = "condition_semantics"  # code can only gather evidence: always REVIEW
    DISFLUENCY_TAGS = "disfluency_tags"  # catalog types only, between the floor and the ceiling
    LEVEL1_FORMAT = "level1_format"  # no digits or Latin letters; sentences end with । or ?
    WORD_COUNT = "word_count"  # inside the tolerance band around word_target
    PROFILE_METADATA = "profile_metadata"  # self-reported speaker_gender_used / mode_used echo the spec (not agreement in the text)
    POSITION_RECORDED = "position_recorded"  # requested hard-part position is recorded; soft, never fails
    LOANWORD_SPELLING = "loanword_spelling"  # no refused variant spelling of a common English loanword


class CheckStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"  # provably wrong: regenerate
    REVIEW = "review"  # code cannot decide: a human must interpret


class CheckOutcome(Contract):
    name: CheckName
    status: CheckStatus
    detail: str = ""

    @model_validator(mode="after")
    def _detail_when_not_passing(self) -> CheckOutcome:
        if self.status is not CheckStatus.PASS and not self.detail.strip():
            raise ValueError("failing or review outcomes must say why")
        return self

    @property
    def passed(self) -> bool:
        return self.status is CheckStatus.PASS


class SimilarityResult(Contract):
    """BGE-M3 similarity of one brief or script to the accepted items of its domain (§12)."""

    scope: Literal["brief", "script"]
    model: str = Field(min_length=1)
    mode: Literal["record_only", "enforce"]
    max_cosine: float | None = Field(default=None, ge=-1, le=1)  # None while nothing is accepted yet
    nearest_id: str | None = None
    threshold: float | None = Field(default=None, ge=-1, le=1)
    threshold_version: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> SimilarityResult:
        if (self.max_cosine is None) != (self.nearest_id is None):
            raise ValueError("max_cosine and nearest_id are set together")
        if self.mode == "enforce" and (self.threshold is None or self.threshold_version is None):
            raise ValueError("enforce mode needs a calibrated threshold and threshold_version")
        return self

    @property
    def blocks(self) -> bool:
        """Enforce mode and the cosine reaches the cutoff. Record-only mode never blocks."""
        return (
            self.mode == "enforce"
            and self.max_cosine is not None
            and self.threshold is not None
            and self.max_cosine >= self.threshold
        )


# --------------------------------------------------------------------------- #
# Provenance and run manifest (§13)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Provider contract (requirement 4): the only way components reach an LLM.
# --------------------------------------------------------------------------- #


class LLMRequest(Contract):
    role: Literal["brief", "writer", "judge"]
    prompt: str = Field(min_length=1)
    temperature: float = Field(ge=0)
    max_output_tokens: int = Field(gt=0)
    seed: str


class LLMResponse(Contract):
    text: str
    model: str = Field(min_length=1)
    raw: dict[str, Any] = Field(default_factory=dict)  # provider payload, archived verbatim


class LLMClient(Protocol):
    """Implemented outside this package (or by test doubles). No provider is built in."""

    def complete(self, request: LLMRequest) -> LLMResponse: ...
