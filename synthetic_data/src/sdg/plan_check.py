"""The plan check: does the model's chosen speaker, listener, entities and hard-case target fit the slot and its scenario?

The single-model runner builds a ``Brief`` from the writer's plan (roles are set by code, entities and goal by the model) and runs this checker on it
before the transcript is looked at. The speaker, listener and gender rules still apply because a role that fails them is a bug in the context builder.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from sdg.entities import EntityRequestError
from sdg.models import (
    COMPARATORS_BY_TYPE,
    REPAIRABLE_SLOT_TYPES,
    Brief,
    BriefEntity,
    BriefIssue,
    HardCaseType,
    ListenerGender,
    ScenarioCard,
    SlotPlan,
    SlotType,
)
from sdg.prompts import AGE_BAND_TEXT


#: Listeners that are not a named person of the scenario (announcements, voice notes).
ALLOWED_LISTENERS = frozenset({"public", "self", "family_group"})


GROUP_LISTENERS = frozenset({"public", "family_group"})  # addressed in the plural


SELF_LISTENER = "self"


#: Words that would fix a value in the brief text. "one", "two", "first", "second", "once", "twice", "half" and
#: "quarter" are everyday words ("one of the two neighbours", "half the amount") and are allowed.
VALUE_WORDS = frozenset(
    "zero three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand lakh lakhs crore "
    "crores dozen".split()
)


#: A capitalised word with a lower-case letter in it: Ramesh, WhatsApp, PhonePe. All-caps words (UPI, OTP) are not names.
NAME_WORD = re.compile(r"\b[A-Z][A-Za-z]*[a-z][A-Za-z]*\b")


#: Weekday and month names. "may" and "march" are left out: they are common verbs.
DATE_WORDS = frozenset(
    "monday tuesday wednesday thursday friday saturday sunday january february april june july august "
    "september october november december".split()
)


def _names(text: str) -> list[str]:
    """Capitalised words that are not the first word of a sentence: possible invented names."""
    return [m.group(0) for m in NAME_WORD.finditer(text)
            if (before := text[: m.start()].rstrip()) and not before.endswith((".", "!", "?"))]


def _norm(text: str | None) -> str:
    return " ".join((text or "").lower().split())


class BriefChecker:
    """Checks one brief against its slot and its scenario. Returns every problem found; empty means usable.

    The checks (ARCHITECTURE.md §7): the speaker and listener are people of the scenario (or an allowed
    listener), the speaker's gender tag does not conflict with the slot gender, every entity type and its
    ``from`` text come from the scenario, the number of distinct entities is inside the slot's range, a
    self-correction or condition has a fitting ``hard_case_target``, the catalog supports every entity, a
    list entity is a catalog id or a created surface when a catalog is wired, and the free text carries no
    digits, number words, dates or invented names. The speaker-role soft cap is a
    report, not a check, and is not enforced here.
    """

    def __init__(
        self,
        tagger=None,  # PeopleTagger | None; imported lazily by the caller to keep this module free of people.py
        supports: Callable[[SlotType, str], object] | None = None,
        catalog=None,  # EntityCatalog | None: when set, a list entity must be selected or created
    ) -> None:
        self._tagger = tagger
        self._supports = supports
        self._catalog = catalog

    def _choice(self, entity: BriefEntity, add, digit_style=None) -> None:
        """A list entity is a catalog id, or a new surface. With no catalog wired, this stays quiet."""
        if self._catalog is None:
            return
        try:
            chosen = self._catalog.value_from_brief(entity, digit_style)
        except EntityRequestError as exc:
            add("catalog_choice", str(exc))
            return
        if chosen is None:
            add("catalog_choice",
                f"{entity.type.value} needs created_surface and created_value; write the spoken words")

    def listener_gender(self, brief: Brief, plan: SlotPlan, card: ScenarioCard) -> ListenerGender | None:
        """The gender the script must agree with for the listener. Call after :meth:`check` passed.

        ``public`` and ``family_group`` are a group; ``self`` is the speaker; a gendered role (mother, father)
        decides by its tag; any other person takes the brief's ``listener_gender``.
        """
        if brief.listener_role in GROUP_LISTENERS:
            return "group"
        if brief.listener_role == SELF_LISTENER:
            return plan.profile.gender.value
        tag = self._listener_tag(brief, card)
        if tag is not None and tag.value != "neutral":
            return tag.value
        return brief.listener_gender if brief.listener_gender in ("female", "male") else None

    def _listener_tag(self, brief: Brief, card: ScenarioCard):  # -> RoleGender | None
        if self._tagger is None:
            return None
        return next((t.gender for t in self._tagger.tag(card) if t.role == brief.listener_role), None)

    def _listener_problem(self, brief: Brief, plan: SlotPlan, card: ScenarioCard) -> str | None:
        stated = brief.listener_gender
        if brief.listener_role in GROUP_LISTENERS:
            return None if stated in (None, "group") else f"{brief.listener_role} is a group; give listener_gender 'group'"
        if brief.listener_role == SELF_LISTENER:
            if stated not in (None, plan.profile.gender.value):
                return f"a note to self has the speaker's gender ({plan.profile.gender.value}), not {stated!r}"
            return None
        if stated == "group":
            return f"{brief.listener_role!r} is one person; give listener_gender 'female' or 'male'"
        tag = self._listener_tag(brief, card)
        if tag is not None and tag.value != "neutral":
            if stated is not None and stated != tag.value:
                return f"{brief.listener_role!r} is {tag.value}, but listener_gender is {stated!r}"
            return None
        if stated is None:
            return f"give listener_gender 'female' or 'male' for {brief.listener_role!r}"
        return None

    def check(self, brief: Brief, plan: SlotPlan, card: ScenarioCard) -> tuple[BriefIssue, ...]:
        issues: list[BriefIssue] = []

        def add(code: str, detail: str) -> None:
            issues.append(BriefIssue(code=code, detail=detail))

        roles = {person.role for person in card.people}

        if brief.speaker_role not in roles:
            add("speaker_role", f"{brief.speaker_role!r} is not a person of this scenario; use one of {sorted(roles)}")
        elif self._tagger is not None:
            tag = next(t for t in self._tagger.tag(card) if t.role == brief.speaker_role)
            if not tag.gender.fits(plan.profile.gender):
                add("speaker_gender", f"{brief.speaker_role!r} is {tag.gender.value} but the slot speaker is {plan.profile.gender.value}")
            if plan.profile.age_band not in self._tagger.age_bands(brief.speaker_role, card.scenario_id):
                add("speaker_age", f"{brief.speaker_role!r} cannot be a speaker aged {AGE_BAND_TEXT[plan.profile.age_band]}")
        if brief.listener_role == brief.speaker_role and brief.speaker_role in roles:
            add("listener_role", f"{brief.listener_role!r} cannot be both speaker and listener; use 'self' for a note to self")
        elif brief.listener_role not in roles and brief.listener_role not in ALLOWED_LISTENERS:
            add("listener_role", f"{brief.listener_role!r} is not a person of this scenario or one of {sorted(ALLOWED_LISTENERS)}")
        else:
            problem = self._listener_problem(brief, plan, card)
            if problem:
                add("listener_gender", problem)

        by_type: dict[SlotType, set[str]] = {}
        for described in card.entities:
            by_type.setdefault(described.type, set()).add(_norm(described.description))
        for entity in brief.entities:
            if entity.type not in by_type:
                add("entity_type", f"{entity.type.value} is not an entity type of this scenario")
            elif _norm(entity.source) not in by_type[entity.type]:
                add("entity_source", f"'from' text for {entity.type.value} is not copied from the scenario: {entity.source!r}")
            if self._supports is not None:
                result = self._supports(entity.type, entity.hint)
                if not getattr(result, "supported", True):
                    add("entity_unsupported", f"{entity.type.value} {entity.hint!r}: {getattr(result, 'reason', 'not supported')}")
            self._choice(entity, add, plan.digit_style)

        distinct = {
            (e.type, _norm(e.source), _norm(e.value_label), _norm(e.catalog_id), _norm(e.created_surface))
            for e in brief.entities
        }
        low, high = plan.entity_count_range
        slack = 1 if high >= 3 else 0  # pilot, 1 Nov 2026: one extra entity in a longer clip is still a correct transcript
        if not low <= len(distinct) <= high + slack:
            add("entity_count", f"{len(distinct)} distinct entities, the slot needs {low} to {high}")

        target, kind = brief.hard_case_target, plan.hard_case_type
        types = {e.type for e in brief.entities}
        if kind in (HardCaseType.SELF_CORRECTION_ENTITY, HardCaseType.CONDITION):
            fits = REPAIRABLE_SLOT_TYPES if kind is HardCaseType.SELF_CORRECTION_ENTITY else set(COMPARATORS_BY_TYPE)
            if target is None:
                add("hard_case_target", f"{kind.value} needs a hard_case_target")
            elif target not in fits:
                add("hard_case_target", f"{target.value} cannot take {kind.value}")
            elif target not in types:
                add("hard_case_target", f"hard_case_target {target.value} is not among the brief's entities")
        elif target is not None and target not in types:
            add("hard_case_target", f"hard_case_target {target.value} is not among the brief's entities")

        scenario_words = [card.scenario, card.title, card.setting, *(p.description for p in card.people),
                          *(e.description for e in card.entities)]
        known = set(re.findall(r"[a-z]+", " ".join(scenario_words).lower()))
        texts = {"speaker_role": brief.speaker_role, "listener_role": brief.listener_role, "moment": brief.moment,
                 "goal": brief.goal, **{f"value_label[{i}]": e.value_label for i, e in enumerate(brief.entities) if e.value_label}}
        for field, text in texts.items():
            if re.search(r"\d", text):
                add("no_values", f"{field} contains a digit: {text!r}")
            words = re.findall(r"[a-z]+", text.lower())
            bad = sorted({w for w in words if w in VALUE_WORDS or w in DATE_WORDS})
            if bad:
                add("no_values", f"{field} contains a number or date word {bad}")
            if field not in ("speaker_role", "listener_role"):
                names = sorted({name for name in _names(text) if name.lower() not in known | VALUE_WORDS | DATE_WORDS})
                if names:
                    add("no_values", f"{field} names someone or something not in the scenario: {names}")
        return tuple(issues)
