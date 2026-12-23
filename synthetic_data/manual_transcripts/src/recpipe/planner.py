"""The clip planner: deals every axis of every clip of every scenario as an exact deck. No model, no network.

Written fresh for Pipeline R (the synthetic pipeline's planner is not used or copied). The pattern: a global deck of exact counts per
axis value (largest remainder), split over domains and then over scenarios by exact matrix rounding (``rounding.matrix_round``), so
that the global counts are exact, each domain is within one of its proportional share, and each scenario is within one of its own.
Every random choice (shuffles, jitter, tie breaks) derives from ``planner.seed`` and the names of the things being dealt, so the same
inputs always give byte-identical plans.

What a plan holds: ``ScenarioPlan`` (one per scenario: domain, situation, occupation, the verb pair for decisive-verb clips) and
``ClipSlot`` (five per scenario: moment, speaker profile, listener, register, code-mix level, duration band and target seconds, word
target, entity count and range, primary phenomenon, position, digit-string flag and digit style, person-or-org flag, contrast pair).
The planner never writes text and never chooses entity values (step R5 does).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from itertools import permutations
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from pydantic import Field

from recpipe.config import Contract, DurationBand, PipelineConfig
from recpipe.lexicon import VerbPair
from recpipe.rounding import distinct_assignment, largest_remainder, matrix_round
from recpipe.taxonomy import Taxonomy, domain_counts

PLANNER_VERSION = "rec-planner-v1"

# Soft preference: which moments suit which primary phenomenon (a clip prefers a moment from its list when one is free).
MOMENT_PREFERENCE: dict[str, tuple[str, ...]] = {
    "none": (),
    "negation": ("escalation", "status_follow_up", "explain_background"),
    "condition": ("ask_conditions",),
    "self_correction": ("correction", "dictate_details"),
    "refusal_or_confirmation": ("accept_or_refuse", "thank_and_confirm"),
    "role_swap": ("relay_for_someone", "escalation"),
    "decisive_final_verb": ("opening_report", "explain_background", "escalation"),
    "approximate_or_relative": ("explain_background", "status_follow_up"),
    "dictation": ("dictate_details",),
    "question_vs_statement": ("ask_conditions", "status_follow_up"),
}
# Contrast pair kinds: which phenomena the two clips carry, and the deck weights.
PAIR_KINDS: dict[str, tuple[str, str]] = {
    "verb": ("decisive_final_verb", "decisive_final_verb"),
    "role": ("role_swap", "role_swap"),
    "refusal": ("refusal_or_confirmation", "refusal_or_confirmation"),
    "negation": ("negation", "none"),
}
PAIR_KIND_WEIGHTS = {"verb": 0.4, "role": 0.2, "refusal": 0.2, "negation": 0.2}
# What a contrast pair copies from its first clip to its second (everything except the phenomenon).
PAIR_COPIED = ("band", "target_s", "word_target", "word_min", "word_max", "entity_count", "gender", "age_band", "speech_register",
               "tech_familiarity", "listener", "code_mix", "digit_string", "digit_style", "person_or_org", "moment")


class PlannerError(ValueError):
    """The plan cannot be dealt from the given config, taxonomy and lexicon."""


class ClipSlot(Contract):
    clip_id: str
    scenario_id: str
    clip_index: int = Field(ge=1)
    domain: str
    pool: str
    moment: str
    gender: str
    age_band: str
    speech_register: str
    tech_familiarity: str
    listener: str
    code_mix: str
    band: str
    target_s: float
    word_target: int
    word_min: int
    word_max: int
    entity_range: tuple[int, int]
    entity_count: int
    phenomenon: str
    position: str | None
    digit_string: bool
    digit_style: str | None
    person_or_org: bool
    pair_id: str | None
    pair_kind: str | None
    pair_role: str | None


class ScenarioPlan(Contract):
    scenario_id: str
    domain: str
    pool: str
    situation_type: str
    occupation: str
    verb_pair_id: str | None
    clip_ids: tuple[str, ...]
    has_contrast_pair: bool


@dataclass
class _Scn:
    id: str
    domain: str
    pool: str
    index: int
    attrs: dict[str, Any] = field(default_factory=dict)
    clips: list[_Clip] = field(default_factory=list)


@dataclass
class _Clip:
    scn: _Scn
    k: int
    a: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    scenarios: tuple[ScenarioPlan, ...]
    clips: tuple[ClipSlot, ...]
    report: dict[str, Any]
    fingerprint: str


def _to_json(models: Sequence[Contract]) -> list[dict[str, Any]]:
    return [m.model_dump(mode="json") for m in models]


def plan_fingerprint(scenarios: Sequence[ScenarioPlan], clips: Sequence[ClipSlot]) -> str:
    text = json.dumps({"scenarios": _to_json(scenarios), "clips": _to_json(clips)}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Planner:
    def __init__(self, cfg: PipelineConfig, taxonomy: Taxonomy, verb_pairs: Sequence[VerbPair]) -> None:
        self._cfg = cfg
        self._tax = taxonomy
        self._pairs = tuple(verb_pairs)
        self._domains = [d.id for d in taxonomy.domains]
        self._per = cfg.budget.clips_per_scenario
        self._seed = cfg.planner.seed

    # ---- randomness ------------------------------------------------------------------------------------------------ #

    def _rng(self, *parts: str) -> random.Random:
        digest = hashlib.sha256("|".join([self._seed, PLANNER_VERSION, *parts]).encode("utf-8")).hexdigest()
        return random.Random(int(digest, 16))

    # ---- exact dealing --------------------------------------------------------------------------------------------- #

    def _deal(self, clips: Sequence[_Clip], axis: str, counts: Mapping[Any, int], label: str) -> None:
        """Give every clip a value for ``axis``: global counts exact, each domain and each scenario within one of proportional."""
        values = list(counts)
        if sum(counts.values()) != len(clips):
            raise PlannerError(f"{axis}: counts {dict(counts)} do not add up to {len(clips)} clips")
        by_domain: dict[str, list[_Clip]] = defaultdict(list)
        for clip in clips:
            by_domain[clip.scn.domain].append(clip)
        domains = [d for d in self._domains if by_domain.get(d)]
        level1 = matrix_round([len(by_domain[d]) for d in domains], [counts[v] for v in values])
        for di, domain in enumerate(domains):
            groups: dict[str, list[_Clip]] = defaultdict(list)
            for clip in by_domain[domain]:
                groups[clip.scn.id].append(clip)
            ordered = list(groups.values())
            # Rounding breaks ties in row order, so without this shuffle the low-numbered scenarios would always receive the same cells and
            # any sample of "the first scenarios" (a pilot) would not be representative. The totals are exact either way.
            self._rng(label, axis, domain, "scenario-order").shuffle(ordered)
            level2 = matrix_round([len(g) for g in ordered], level1[di])
            for gi, group in enumerate(ordered):
                dealt = [v for vi, v in enumerate(values) for _ in range(level2[gi][vi])]
                self._rng(label, axis, domain, group[0].scn.id).shuffle(dealt)
                for clip, value in zip(group, dealt):
                    clip.a[axis] = value

    def _deal_scenarios(self, scns: Sequence[_Scn], axis: str, values: Sequence[str], label: str) -> None:
        """Even deal of one value per scenario: global counts exact, each domain within one of even."""
        counts = largest_remainder(len(scns), {v: 1.0 for v in values})
        by_domain: dict[str, list[_Scn]] = defaultdict(list)
        for s in scns:
            by_domain[s.domain].append(s)
        domains = [d for d in self._domains if by_domain.get(d)]
        level1 = matrix_round([len(by_domain[d]) for d in domains], [counts[v] for v in values])
        for di, domain in enumerate(domains):
            dealt = [v for vi, v in enumerate(values) for _ in range(level1[di][vi])]
            self._rng(label, axis, domain).shuffle(dealt)
            for s, value in zip(by_domain[domain], dealt):
                s.attrs[axis] = value

    # ---- one pool (main or reserve) -------------------------------------------------------------------------------- #

    def _build(self, pool: str, per_domain: Mapping[str, int], offset: Mapping[str, int]) -> list[_Scn]:
        scns: list[_Scn] = []
        for domain in self._domains:
            for i in range(per_domain[domain]):
                index = offset[domain] + i + 1
                s = _Scn(id=f"{domain}-{index:03d}", domain=domain, pool=pool, index=index)
                s.clips = [_Clip(s, k) for k in range(self._per)]
                scns.append(s)
        return scns

    def _plan_pool(self, pool: str, per_domain: Mapping[str, int], offset: Mapping[str, int], usage: dict[str, Counter[str]]) -> list[_Scn]:
        cfg, tax = self._cfg, self._tax
        scns = self._build(pool, per_domain, offset)
        clips = [c for s in scns for c in s.clips]
        n = len(clips)
        if n == 0:
            return scns
        # scenario-level axes
        self._deal_scenarios(scns, "situation_type", [x.id for x in tax.situation_types], pool)
        self._deal_scenarios(scns, "occupation", list(tax.occupations), pool)
        # independent clip axes
        bands = {b.name: b for b in cfg.duration_bands}
        self._deal(clips, "band", largest_remainder(n, {b.name: b.share for b in cfg.duration_bands}), pool)
        q = cfg.quotas
        for axis, shares in (("gender", q.gender), ("age_band", q.age_band), ("speech_register", q.speech_register),
                             ("tech_familiarity", q.tech_familiarity), ("listener", q.listener), ("code_mix", q.code_mix)):
            self._deal(clips, axis, largest_remainder(n, shares), pool)
        # primary phenomenon (contrast pairs, when switched on, fix some clips first)
        deck = largest_remainder(n, q.phenomenon)
        pair_scns = self._choose_pairs(pool, scns, deck) if cfg.contrast_pairs.enabled else []
        fixed = {id(c) for s in pair_scns for c in s.clips if "phenomenon" in c.a}
        free = [c for c in clips if id(c) not in fixed]
        self._deal(free, "phenomenon", deck, pool)
        # flags that depend on the phenomenon
        dictation = [c for c in clips if c.a["phenomenon"] == "dictation"]
        rest = [c for c in clips if c.a["phenomenon"] != "dictation"]
        want = int(Fraction(str(cfg.coverage.digit_string_clip_share)) * n + Fraction(1, 2))
        extra = want - len(dictation)
        if extra < 0 or extra > len(rest):
            raise PlannerError(f"digit_string share {cfg.coverage.digit_string_clip_share} cannot hold {len(dictation)} dictation clips")
        for c in dictation:
            c.a["digit_string"] = True
        self._deal(rest, "digit_string", {True: extra, False: len(rest) - extra}, pool)
        # a role swap needs two people, so those clips always carry a person or organisation; the rest are dealt to keep the share exact
        swap = [c for c in clips if c.a["phenomenon"] == "role_swap"]
        others = [c for c in clips if c.a["phenomenon"] != "role_swap"]
        want_po = int(Fraction(str(cfg.coverage.person_or_org_clip_share)) * n + Fraction(1, 2))
        extra_po = want_po - len(swap)
        if extra_po < 0 or extra_po > len(others):
            raise PlannerError(f"person_or_org share {cfg.coverage.person_or_org_clip_share} cannot hold {len(swap)} role-swap clips")
        for c in swap:
            c.a["person_or_org"] = True
        self._deal(others, "person_or_org", {True: extra_po, False: len(others) - extra_po}, pool)
        digit_clips = [c for c in clips if c.a["digit_string"]]
        self._deal(digit_clips, "digit_style", largest_remainder(len(digit_clips), q.digit_style), pool)
        for c in clips:
            c.a.setdefault("digit_style", None)
        hard = [c for c in clips if c.a["phenomenon"] != "none"]
        self._deal(hard, "position", largest_remainder(len(hard), q.position), pool)
        for c in clips:
            c.a.setdefault("position", None)
        # entity count and target seconds inside each band
        for name, band in bands.items():
            inside = [c for c in clips if c.a["band"] == name]
            lo, hi = band.entities
            self._deal(inside, "entity_count", largest_remainder(len(inside), {str(v): 1.0 for v in range(lo, hi + 1)}), f"{pool}-{name}")
            for c in inside:
                c.a["entity_count"] = int(c.a["entity_count"])
            rng = self._rng(pool, "target", name)
            k = len(inside)
            targets = [round(band.lo + (i + rng.random()) / k * (band.hi - band.lo), 1) for i in range(k)] if k else []
            rng.shuffle(targets)
            for c, t in zip(inside, targets):
                t = min(max(t, band.lo), band.hi - 0.1)
                c.a["target_s"] = t
                c.a["word_target"] = max(1, round(t * cfg.words.per_second))
                c.a["word_min"] = math.ceil(c.a["word_target"] * (1 - cfg.words.tolerance))
                c.a["word_max"] = math.floor(c.a["word_target"] * (1 + cfg.words.tolerance))
        self._assign_moments(scns, clips)
        self._assign_verb_pairs(scns, usage)
        for s in pair_scns:
            self._copy_pair(s)
        return scns

    # ---- contrast pairs -------------------------------------------------------------------------------------------- #

    def _choose_pairs(self, pool: str, scns: Sequence[_Scn], deck: dict[str, int]) -> list[_Scn]:
        share = Fraction(str(self._cfg.contrast_pairs.scenario_share))
        total = int(share * len(scns) + Fraction(1, 2))
        weights = {d: sum(1 for s in scns if s.domain == d) for d in self._domains}
        per_domain = largest_remainder(total, {d: float(w) for d, w in weights.items() if w})
        chosen: list[_Scn] = []
        for d in self._domains:
            pool_d = [s for s in scns if s.domain == d]
            if per_domain.get(d):
                picks = self._rng(pool, "pairs", d).sample(pool_d, per_domain[d])
                chosen.extend(sorted(picks, key=lambda s: s.index))
        kinds = largest_remainder(len(chosen), PAIR_KIND_WEIGHTS)
        order = [kind for kind, c in kinds.items() for _ in range(c)]
        self._rng(pool, "pair-kinds").shuffle(order)
        used: Counter[str] = Counter()
        for s, kind in zip(chosen, order):
            first, second = PAIR_KINDS[kind]
            a, b = self._rng(pool, "pair-clips", s.id).sample(s.clips, 2)
            a.a["phenomenon"], b.a["phenomenon"] = first, second
            a.a["pair_role"], b.a["pair_role"] = "a", "b"
            s.attrs["pair_kind"] = kind
            s.attrs["pair_clips"] = (a, b)
            used[first] += 1
            used[second] += 1
        for phenomenon, count in used.items():
            if count > deck.get(phenomenon, 0):
                raise PlannerError(f"contrast pairs need {count} {phenomenon} clips but the deck has {deck.get(phenomenon, 0)}")
            deck[phenomenon] -= count
        return chosen

    def _copy_pair(self, s: _Scn) -> None:
        a, b = s.attrs["pair_clips"]
        for key in PAIR_COPIED:
            b.a[key] = a.a[key]
        b.a["position"] = None if b.a["phenomenon"] == "none" else a.a["position"]

    # ---- moments and verb pairs ------------------------------------------------------------------------------------ #

    def _assign_moments(self, scns: Sequence[_Scn], clips: Sequence[_Clip]) -> None:
        """Five distinct moments per scenario (a contrast pair shares one), exactly even over the pool and within one per domain.

        Totals per domain come from matrix rounding; inside a domain a min-cost flow picks each scenario's set of distinct moments to
        maximise how many of its clips get a moment that fits their phenomenon (``MOMENT_PREFERENCE``); a last small search hands the
        scenario's moments to its clips. Fit is therefore as good as exact evenness allows, never better.
        """
        moments = [m.id for m in self._tax.moment_types]
        free: dict[str, list[_Clip]] = {}
        for s in scns:
            pair = s.attrs.get("pair_clips")
            free[s.id] = [c for c in s.clips if not (pair and c is pair[1])]
        n_free = sum(len(v) for v in free.values())
        totals = largest_remainder(n_free, {m: 1.0 for m in moments})
        domains = [d for d in self._domains if any(s.domain == d for s in scns)]
        rows = [sum(len(free[s.id]) for s in scns if s.domain == d) for d in domains]
        level1 = matrix_round(rows, [totals[m] for m in moments])
        for di, domain in enumerate(domains):
            group = [s for s in scns if s.domain == domain]
            gain = [[sum(m in MOMENT_PREFERENCE.get(c.a["phenomenon"], ()) for c in free[s.id]) for m in moments] for s in group]
            chosen = distinct_assignment([len(free[s.id]) for s in group], level1[di], gain)
            for si, s in enumerate(group):
                picked = [moments[j] for j in range(len(moments)) if chosen[si][j]]
                order = sorted(free[s.id], key=lambda c: c.k)
                best_score, best_perm = -1, picked
                rng = self._rng("moment", s.id)
                perms = list(permutations(picked))
                rng.shuffle(perms)  # ties are broken by the seeded order
                for perm in perms:
                    score = sum(m in MOMENT_PREFERENCE.get(c.a["phenomenon"], ()) for c, m in zip(order, perm))
                    if score > best_score:
                        best_score, best_perm = score, list(perm)
                for c, m in zip(order, best_perm):
                    c.a["moment"] = m
                pair = s.attrs.get("pair_clips")
                if pair:
                    pair[1].a["moment"] = pair[0].a["moment"]

    def _assign_verb_pairs(self, scns: Sequence[_Scn], usage: dict[str, Counter[str]]) -> None:
        for s in scns:
            s.attrs["verb_pair_id"] = None
            if not any(c.a["phenomenon"] == "decisive_final_verb" for c in s.clips):
                continue
            candidates = [p for p in self._pairs if s.domain in p.domains or "any" in p.domains]
            if not candidates:
                raise PlannerError(f"{s.id}: no decisive verb pair fits domain {s.domain}")
            counter = usage.setdefault(s.pool, Counter())
            rng = self._rng("verb-pair", s.id)
            best = min(candidates, key=lambda p: (counter[p.id], rng.random()))
            counter[best.id] += 1
            s.attrs["verb_pair_id"] = best.id

    # ---- the whole plan -------------------------------------------------------------------------------------------- #

    def plan(self, scenarios_main: int, scenarios_reserve: int) -> Plan:
        tax = self._tax
        main_counts = domain_counts(tax, scenarios_main)
        reserve_counts = domain_counts(tax, scenarios_reserve)
        usage: dict[str, Counter[str]] = {}
        main = self._plan_pool("main", main_counts, {d: 0 for d in self._domains}, usage)
        reserve = self._plan_pool("reserve", reserve_counts, main_counts, usage)
        scns, clips = [], []
        for s in [*main, *reserve]:
            ids = []
            pair_clips = s.attrs.get("pair_clips")
            for c in s.clips:
                a = c.a
                pair_role = a.get("pair_role")
                clip_id = f"{s.id}-c{c.k + 1}"
                ids.append(clip_id)
                clips.append(ClipSlot(
                    clip_id=clip_id, scenario_id=s.id, clip_index=c.k + 1, domain=s.domain, pool=s.pool, moment=a["moment"],
                    gender=a["gender"], age_band=a["age_band"], speech_register=a["speech_register"], tech_familiarity=a["tech_familiarity"],
                    listener=a["listener"], code_mix=a["code_mix"], band=a["band"], target_s=a["target_s"], word_target=a["word_target"],
                    word_min=a["word_min"], word_max=a["word_max"], entity_range=self._band(a["band"]).entities,
                    entity_count=a["entity_count"], phenomenon=a["phenomenon"], position=a["position"], digit_string=bool(a["digit_string"]),
                    digit_style=a["digit_style"], person_or_org=bool(a["person_or_org"]),
                    pair_id=f"{s.id}-p1" if pair_role else None, pair_kind=s.attrs.get("pair_kind") if pair_role else None, pair_role=pair_role))
            scns.append(ScenarioPlan(scenario_id=s.id, domain=s.domain, pool=s.pool, situation_type=s.attrs["situation_type"],
                                     occupation=s.attrs["occupation"], verb_pair_id=s.attrs["verb_pair_id"], clip_ids=tuple(ids),
                                     has_contrast_pair=bool(pair_clips)))
        report = self._report(scns, clips)
        return Plan(tuple(scns), tuple(clips), report, plan_fingerprint(scns, clips))

    def _band(self, name: str) -> DurationBand:
        return next(b for b in self._cfg.duration_bands if b.name == name)

    # ---- report ---------------------------------------------------------------------------------------------------- #

    def _report(self, scns: Sequence[ScenarioPlan], clips: Sequence[ClipSlot]) -> dict[str, Any]:
        cfg = self._cfg
        out: dict[str, Any] = {"planner_version": PLANNER_VERSION, "scenarios": len(scns), "clips": len(clips)}
        pools: dict[str, dict[str, Any]] = {}
        for pool in ("main", "reserve"):
            pc = [c for c in clips if c.pool == pool]
            seconds = sum(c.target_s for c in pc)
            pools[pool] = {"scenarios": sum(1 for s in scns if s.pool == pool), "clips": len(pc), "hours_from_targets": round(seconds / 3600, 3),
                           "mean_target_s": round(seconds / len(pc), 3) if pc else 0.0}
        out["pools"] = pools
        axes: dict[str, Any] = {}
        specs: dict[str, dict[str, float] | None] = {
            "band": {b.name: b.share for b in cfg.duration_bands}, "gender": cfg.quotas.gender, "age_band": cfg.quotas.age_band,
            "speech_register": cfg.quotas.speech_register, "tech_familiarity": cfg.quotas.tech_familiarity, "listener": cfg.quotas.listener,
            "code_mix": cfg.quotas.code_mix, "phenomenon": cfg.quotas.phenomenon}
        by_scn: dict[str, list[ClipSlot]] = defaultdict(list)
        for c in clips:
            by_scn[c.scenario_id].append(c)
        for axis, shares in specs.items():
            counts = Counter(getattr(c, axis) for c in clips)
            axes[axis] = {"realized": dict(counts), "target_share": shares,
                          "max_share_gap": round(max(abs(counts[k] / len(clips) - v) for k, v in shares.items()), 5) if shares else None,
                          "max_same_value_in_a_scenario": max(max(Counter(getattr(c, axis) for c in group).values()) for group in by_scn.values())}
        out["axes"] = axes
        digit = [c for c in clips if c.digit_string]
        out["digit_string_share"] = round(len(digit) / len(clips), 4)
        out["digit_style"] = dict(Counter(c.digit_style for c in digit))
        hard = [c for c in clips if c.phenomenon != "none"]
        out["position"] = dict(Counter(c.position for c in hard))
        out["person_or_org_share"] = round(sum(c.person_or_org for c in clips) / len(clips), 4)
        out["entity_count_mean"] = round(sum(c.entity_count for c in clips) / len(clips), 3)
        out["entities_per_minute"] = round(sum(c.entity_count for c in clips) / (sum(c.target_s for c in clips) / 60), 2)
        out["words_total"] = sum(c.word_target for c in clips)
        out["domains"] = {d: {"scenarios": sum(1 for s in scns if s.domain == d and s.pool == "main"),
                              "reserve": sum(1 for s in scns if s.domain == d and s.pool == "reserve")} for d in self._domains}
        out["situation_types"] = dict(Counter(s.situation_type for s in scns))
        out["occupations"] = dict(Counter(s.occupation for s in scns))
        moments = Counter(c.moment for c in clips)
        out["moments"] = {"realized": dict(moments), "max_gap_from_even": max(abs(v - len(clips) / len(moments)) for v in moments.values())}
        out["scenarios_with_repeated_moment"] = sum(1 for s in scns if len({c.moment for c in by_scn[s.scenario_id]}) < len(s.clip_ids)
                                                    and not s.has_contrast_pair)
        out["verb_pairs_used"] = dict(Counter(s.verb_pair_id for s in scns if s.verb_pair_id))
        out["scenarios_with_decisive_verb_clip"] = sum(1 for s in scns if s.verb_pair_id)
        out["contrast_pairs"] = {"enabled": cfg.contrast_pairs.enabled, "pairs": sum(1 for s in scns if s.has_contrast_pair)}
        return out
