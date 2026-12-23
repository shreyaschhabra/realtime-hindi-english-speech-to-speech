"""Gender tags for scenario people (ARCHITECTURE.md §7), derived by code from the role name.

Scenario roles are not gender-neutral: "father", "wife", "widow" can only be voiced by one gender.
Roles are snake_case ids (``groom_mother``, ``woman_customer``). Only the *head phrase* counts:

- it stops at a word such as "of", "with" or "who" (``member_with_daughter`` -> member);
- "-in-law" is dropped and apostrophe possessives are skipped ("son's teacher" -> teacher);
- a head word (wife, son, father ...) decides only as the LAST word: ``groom_mother`` -> female,
  ``wife_lawyer`` (her lawyer) -> neutral;
- a modifier (woman, man, boy, widow ...) counts anywhere: ``woman_customer`` -> female;
- the head wins a conflict (``boy_aunt`` -> female); two modifiers of different genders give neutral.

Pronouns in the description are recorded as a hint for human review and never decide a tag:
in "the shopkeeper who sold his son a phone", "his" does not make the shopkeeper male.
Human corrections live in an overrides file and win over the word lists.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError

from sdg.models import AgeBand, Contract, Gender, PersonTag, RoleGender, ScenarioCard

WORDS_FILE = "people_gender.yaml"
OVERRIDES_FILE = "people_gender_overrides.yaml"
AGE_FILE = "people_age.yaml"
ALL_AGES = frozenset(AgeBand)

_TOKEN = re.compile(r"[a-z]+(?:'s|s')?")
_IN_LAW = re.compile(r"[\s_-]+in[\s_-]+laws?(?![a-z])")


class PeopleError(ValueError):
    """Malformed word lists or an override that names an unknown scenario or role."""


class _GenderWords(Contract):
    female: tuple[str, ...] = Field(min_length=1)
    male: tuple[str, ...] = Field(min_length=1)


class _WordsFile(Contract):
    version: str = Field(min_length=1)
    head_words: _GenderWords
    modifiers: _GenderWords
    head_stops: tuple[str, ...]
    pronouns: _GenderWords


class _OverridesFile(Contract):
    version: str = Field(min_length=1)
    overrides: dict[str, dict[str, RoleGender]]


class _AgeFile(Contract):
    version: str = Field(min_length=1)
    minor_roles: tuple[str, ...]
    minor_last_words: tuple[str, ...]
    minor_words: tuple[str, ...]
    senior_roles: tuple[str, ...]
    senior_modifiers: tuple[str, ...]
    young_modifiers: tuple[str, ...]
    senior_head: tuple[str, ...]
    young_head: tuple[str, ...]
    adult_head: tuple[str, ...]
    overrides: dict[str, dict[str, tuple[AgeBand, ...]]]


class PeopleTagger:
    """Tags every person of a card female / male / neutral.

    Public interface::

        tagger = PeopleTagger.from_directory(Path("data/resources"))
        tagger.tag(card)                      # tuple[PersonTag, ...], in card.people order
        tagger.roles_for(card, Gender.FEMALE)  # roles that fit a female speaker
        tagger.roles_for(card, Gender.FEMALE, AgeBand.SENIOR)  # ... who can also be 51 or older
        tagger.age_bands("grandmother")        # frozenset of the age bands the role can voice
        tagger.check_overrides(cards)         # unknown scenario or role -> PeopleError
        tagger.fingerprint                    # sha256 of both files
    """

    def __init__(self, words: _WordsFile, overrides: _OverridesFile, age: _AgeFile, fingerprint: str) -> None:
        self._words, self._overrides, self._age, self.fingerprint = words, overrides, age, fingerprint
        self._head = self._by_gender(words.head_words)
        self._modifier = self._by_gender(words.modifiers)
        if set(self._head) & set(self._modifier):
            raise PeopleError(f"words listed as head and modifier: {sorted(set(self._head) & set(self._modifier))}")
        self._stops = frozenset(words.head_stops)
        self._pronoun: dict[str, Literal["female", "male"]] = {
            **{w: "female" for w in words.pronouns.female}, **{w: "male" for w in words.pronouns.male}}

    @classmethod
    def from_directory(cls, directory: Path) -> PeopleTagger:
        directory = Path(directory)
        digest = hashlib.sha256()

        def load(name: str) -> Any:
            path = directory / name
            try:
                raw = path.read_bytes()
                data = yaml.safe_load(raw)
            except (OSError, yaml.YAMLError) as exc:
                raise PeopleError(f"cannot load {path}: {exc}") from exc
            digest.update(name.encode() + b"\0" + raw + b"\0")
            return data

        words_raw, overrides_raw, age_raw = load(WORDS_FILE), load(OVERRIDES_FILE), load(AGE_FILE)
        try:
            words = _WordsFile.model_validate(words_raw)
        except ValidationError as exc:
            raise PeopleError(f"cannot load {directory / WORDS_FILE}: {exc}") from exc
        try:
            overrides = _OverridesFile.model_validate(overrides_raw)
        except ValidationError as exc:
            raise PeopleError(f"cannot load {directory / OVERRIDES_FILE}: {exc}") from exc
        try:
            age = _AgeFile.model_validate(age_raw)
        except ValidationError as exc:
            raise PeopleError(f"cannot load {directory / AGE_FILE}: {exc}") from exc
        return cls(words, overrides, age, digest.hexdigest())

    @property
    def versions(self) -> dict[str, str]:
        return {"words": self._words.version, "overrides": self._overrides.version, "age": self._age.version}

    # ---- tagging ---------------------------------------------------------- #

    def head_words(self, role: str) -> tuple[str, ...]:
        """Words of the role's head phrase, possessives removed."""
        text = _IN_LAW.sub("", role.lower().replace("’", "'"))
        words: list[str] = []
        for token in _TOKEN.findall(text):
            if token in self._stops:
                break
            if not token.endswith(("'s", "s'")):
                words.append(token)
        return tuple(words)

    def tag_role(self, role: str, description: str = "") -> PersonTag:
        words = self.head_words(role)
        gender: RoleGender = RoleGender.NEUTRAL
        decided_by: tuple[str, ...] = ()
        head = self._head.get(words[-1]) if words else None
        if head is not None:
            gender, decided_by = head, (words[-1],)
        else:
            mods = [(w, self._modifier[w]) for w in words if w in self._modifier]
            if len({g for _, g in mods}) == 1:
                gender, decided_by = mods[0][1], tuple(w for w, _ in mods)
        basis: Literal["role_word", "none"] = "none" if gender is RoleGender.NEUTRAL else "role_word"
        return PersonTag(role=role, gender=gender, basis=basis, words=decided_by, pronoun_hint=self._hint(description))

    def tag(self, card: ScenarioCard) -> tuple[PersonTag, ...]:
        override = self._overrides.overrides.get(card.scenario_id, {})
        tags = []
        for person in card.people:
            tag = self.tag_role(person.role, person.description)
            if person.role in override:
                tag = tag.model_copy(update={"gender": override[person.role], "basis": "override", "words": ()})
            tags.append(tag)
        return tuple(tags)

    def roles_for(self, card: ScenarioCard, gender: Gender | None, age_band: AgeBand | None = None) -> tuple[str, ...]:
        """Roles a speaker of ``gender`` and ``age_band`` can take in this scenario (neutral roles always fit
        a gender; a role with no age words fits every band). ``None`` leaves that axis open."""
        return tuple(t.role for t in self.tag(card)
                     if (gender is None or t.gender.fits(gender))
                     and (age_band is None or age_band in self.age_bands(t.role, card.scenario_id)))

    def age_bands(self, role: str, scenario_id: str | None = None) -> frozenset[AgeBand]:
        """Age bands a speaker in ``role`` can have. Empty: the role is a minor and is never a speaker."""
        override = self._age.overrides.get(scenario_id or "", {}).get(role)
        if override is not None:
            return frozenset(override)
        a = self._age
        words = self.head_words(role)
        if not words:
            return ALL_AGES
        if (role.lower() in a.minor_roles or words[-1] in a.minor_last_words
                or any(w in a.minor_words for w in words)):
            return frozenset()
        senior, young = frozenset({AgeBand.SENIOR}), frozenset({AgeBand.YOUNG})
        if role.lower() in a.senior_roles or any(w in a.senior_modifiers for w in words):
            return senior
        if any(w in a.young_modifiers for w in words):
            return young
        last = words[-1]
        if last in a.senior_head:
            return senior
        if last in a.young_head:
            return young
        if last in a.adult_head:
            return frozenset({AgeBand.ADULT, AgeBand.SENIOR})
        return ALL_AGES

    def warnings(self, card: ScenarioCard) -> tuple[str, ...]:
        """Cases a human should look at: a neutral role whose description uses one gender's pronouns,
        or a gendered role whose description points the other way."""
        out = []
        for t in self.tag(card):
            if t.basis == "override" or t.pronoun_hint in (None, "mixed"):
                continue
            if t.gender is RoleGender.NEUTRAL:
                out.append(f"{card.scenario_id}: {t.role!r} is neutral but its description uses {t.pronoun_hint} pronouns")
            elif t.gender.value != t.pronoun_hint:
                out.append(f"{card.scenario_id}: {t.role!r} is {t.gender.value} but its description uses "
                           f"{t.pronoun_hint} pronouns")
        return tuple(out)

    def check_overrides(self, cards: tuple[ScenarioCard, ...]) -> None:
        by_id = {c.scenario_id: c for c in cards}
        for scenario_id, roles in self._overrides.overrides.items():
            card = by_id.get(scenario_id)
            if card is None:
                raise PeopleError(f"override names unknown scenario {scenario_id!r}")
            unknown = set(roles) - {p.role for p in card.people}
            if unknown:
                raise PeopleError(f"override for {scenario_id} names unknown roles {sorted(unknown)}")

    @staticmethod
    def _by_gender(words: _GenderWords) -> dict[str, RoleGender]:
        both = set(words.female) & set(words.male)
        if both:
            raise PeopleError(f"words listed for both genders: {sorted(both)}")
        return {**{w: RoleGender.FEMALE for w in words.female}, **{w: RoleGender.MALE for w in words.male}}

    def _hint(self, description: str) -> Literal["female", "male", "mixed"] | None:
        found = {self._pronoun[w] for w in re.findall(r"[a-z]+", description.lower()) if w in self._pronoun}
        if not found:
            return None
        return found.pop() if len(found) == 1 else "mixed"
