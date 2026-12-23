"""Stage 2 and spec fill (ARCHITECTURE.md §6, §8).

The planner never calls an LLM.

Planning, per domain (``docs/planner.md`` §2-§5):

1. **Sizing by hours.** ``scripts = hours_total × 3600 / (mean target × voices)``, split over domains by
   ``domain_share`` and then equally over each domain's scenarios (largest remainder). A scenario that would
   need more than ``max_scripts_per_scenario`` is an error.
2. **Exact domain totals, balanced scenarios.** Every axis gets exact domain totals from the config shares
   (largest remainder). Matrix rounding splits them over scenarios so each scenario gets the floor or ceiling
   of its proportional count. A scenario with no person who fits a gender gets no slots of that gender.
3. **Minimal pairs as units.** Both halves share every axis except the hard case.
4. **Cross and fix.** Values are shuffled within each scenario and combined; joint constraints
   (``mode_allowed_bands``) are fixed by swaps inside the scenario, so counts do not change.
5. **Targets.** ``target_s`` is spread over each band's target range, one value per equal sub-interval.

Every random choice is seeded from the planner version, the scenario set and the domain or scenario, so
the same bank and config give the same plan, and a domain planned alone equals its slice of a full plan.
"""

from __future__ import annotations

import functools
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Collection, Hashable, Mapping, Sequence, TypeVar

from sdg.config import MINIMAL_PAIR_KEY, LoadedConfig
from sdg.entities import EntityCatalog
from sdg.models import (
    PAIR_HALF_TYPES,
    AgeBand,
    REPAIRABLE_SLOT_TYPES,
    Brief,
    Contract,
    DisfluencyBudget,
    EntityContext,
    DigitStyle,
    Gender,
    GenerationSpec,
    HardCaseType,
    ListenerGender,
    Mode,
    Position,
    Register,
    ReviewStatus,
    ScenarioCard,
    SlotPlan,
    SlotType,
    SpeakerProfile,
)
from sdg.people import PeopleTagger

AXES = ("gender", "speech_register", "age_band", "mode", "duration_band", "digit_style")
_EPS = 1e-9
K = TypeVar("K", bound=Hashable)  # value key of an apportionment (axis value, scenario index ...)


class PlannerError(ValueError):
    """The config and the bank cannot give a plan that meets the quotas and constraints."""


class DomainSizing(Contract):
    domain: str
    scripts: int
    scenarios: int
    per_scenario: tuple[int, int]  # (min, max) slots per scenario


class Sizing(Contract):
    mean_target_s: float
    scripts_total: int  # over every configured domain
    estimated_hours: float
    domains: dict[str, int]  # domain -> scripts, for every configured domain


def _rng(*parts: str) -> random.Random:
    """Deterministic RNG: ``random.Random`` seeded with a string is stable across platforms."""
    return random.Random("|".join(parts))


def largest_remainder(total: int, weights: Mapping[K, float]) -> dict[K, int]:
    """Integer counts summing to ``total`` in proportion to ``weights``; ties go to the earlier key."""
    if total < 0:
        raise PlannerError(f"cannot apportion a negative total {total}")
    keys = list(weights)
    wsum = math.fsum(weights.values())
    if total and wsum <= 0:
        raise PlannerError("cannot apportion over zero weight")
    quotas = {k: total * weights[k] / wsum if wsum else 0.0 for k in keys}
    counts = {k: math.floor(q + _EPS) for k, q in quotas.items()}
    order = sorted(keys, key=lambda k: (-(quotas[k] - counts[k]), keys.index(k)))
    for k in order[: total - sum(counts.values())]:
        counts[k] += 1
    return counts


def round_matrix(
    rows: Sequence[int],
    cols: Mapping[K, int],
    rng: random.Random,
    forbidden: frozenset[tuple[int, K]] = frozenset(),
) -> list[dict[K, int]]:
    """Integer matrix with the given row and column sums, each cell the floor or ceiling of its ideal.

    The ideal is proportional (``rows[s] × cols[v] / total``), refitted by iterative proportional fitting
    when cells are forbidden (forced to 0). The remaining +1s are placed on the cells with the largest
    fractional parts and completed by augmenting paths, so a solution is found whenever one exists.
    """
    keys = list(cols)
    total = sum(rows)
    if total != sum(cols.values()):
        raise PlannerError(f"row sums {total} != column sums {sum(cols.values())}")
    allowed = [[(s, v) not in forbidden for v in keys] for s in range(len(rows))]
    for s, r in enumerate(rows):
        if r and not any(allowed[s]):
            raise PlannerError(f"row {s} has {r} items but every value is forbidden")
    ideal = [[rows[s] * cols[v] / total if total and allowed[s][j] else 0.0 for j, v in enumerate(keys)]
             for s in range(len(rows))]
    if forbidden:
        for _ in range(500):  # IPF: alternate row and column scaling
            for s, r in enumerate(rows):
                rs = sum(ideal[s])
                if rs > 0:
                    ideal[s] = [x * r / rs for x in ideal[s]]
            for j, v in enumerate(keys):
                cs = sum(ideal[s][j] for s in range(len(rows)))
                if cs > 0:
                    for s in range(len(rows)):
                        ideal[s][j] *= cols[v] / cs
            if all(abs(sum(ideal[s]) - r) < 1e-9 for s, r in enumerate(rows)):
                break
        for j, v in enumerate(keys):
            if cols[v] and sum(ideal[s][j] for s in range(len(rows))) <= 0:
                raise PlannerError(f"value {v!r} has {cols[v]} items but no row may take it")
    ideal = [[round(x, 9) for x in row] for row in ideal]
    out = [[math.floor(x) for x in row] for row in ideal]
    need_r = [rows[s] - sum(out[s]) for s in range(len(rows))]
    need_c = [cols[v] - sum(out[s][j] for s in range(len(rows))) for j, v in enumerate(keys)]
    if any(n < 0 for n in need_r + need_c):
        raise PlannerError("matrix rounding: floors exceed the margins")
    # Candidate +1 cells: fractional ideals only (keeps every cell within floor/ceil).
    cand = [(ideal[s][j] - out[s][j], rng.random(), s, j)
            for s in range(len(rows)) for j in range(len(keys))
            if allowed[s][j] and ideal[s][j] - out[s][j] > 1e-7]
    cand.sort(key=lambda c: (-c[0], c[1]))
    plus = [[False] * len(keys) for _ in rows]
    for _, _, s, j in cand:
        if need_r[s] > 0 and need_c[j] > 0:
            plus[s][j] = True
            need_r[s] -= 1
            need_c[j] -= 1
    edges = {(s, j) for _, _, s, j in cand}
    while any(need_r):  # augmenting paths: row with need -> ... -> column with need
        start = next(s for s, n in enumerate(need_r) if n)
        prev: dict[tuple[str, int], tuple[str, int] | None] = {("r", start): None}
        queue, end = [("r", start)], None
        while queue and end is None:
            kind, i = queue.pop(0)
            if kind == "r":
                for j in range(len(keys)):
                    if (i, j) in edges and not plus[i][j] and ("c", j) not in prev:
                        prev[("c", j)] = (kind, i)
                        if need_c[j] > 0:
                            end = ("c", j)
                            break
                        queue.append(("c", j))
            else:
                for s in range(len(rows)):
                    if plus[s][i] and ("r", s) not in prev:
                        prev[("r", s)] = (kind, i)
                        queue.append(("r", s))
        if end is None:
            raise PlannerError("matrix rounding has no floor/ceiling solution for these margins")
        need_c[end[1]] -= 1
        need_r[start] -= 1
        node: tuple[str, int] | None = end
        while node is not None and prev[node] is not None:
            p = prev[node]
            assert p is not None
            s, j = (p[1], node[1]) if node[0] == "c" else (node[1], p[1])
            plus[s][j] = not plus[s][j]
            node = p
    result = [{v: out[s][j] + int(plus[s][j]) for j, v in enumerate(keys)} for s in range(len(rows))]
    for s, r in enumerate(rows):
        assert sum(result[s].values()) == r
    for v in keys:
        assert sum(row[v] for row in result) == cols[v]
    return result


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #


@dataclass
class _NoRoom(Exception):
    """A minimal pair found no value left twice on this axis (pilot sizes only)."""

    def __init__(self, axis: str) -> None:
        super().__init__(axis)
        self.axis = axis


@dataclass
class _Unit:
    """One single slot or one minimal pair (two slots) while a scenario is being dealt."""

    size: int
    hard: HardCaseType | None = None  # singles
    pair_kind: str | None = None  # pairs
    axes: dict[str, str] = field(default_factory=dict)
    position: Position | None = None
    target_s: float | None = None

    @property
    def is_hard(self) -> bool:
        return self.size == 2 or self.hard is not HardCaseType.NONE


class Planner:
    """Deals exact, seeded decks per axis into ``SlotPlan`` rows (one per transcript)."""

    def __init__(self, config: LoadedConfig, tagger: PeopleTagger) -> None:
        self._config = config
        self._tagger = tagger
        p = config.pipeline
        self._bands = {b.name: b for b in p.duration_bands}
        self._prefix = f"{p.planner_version}|{p.scenario_set_version}"
        q = p.quotas
        self._shares: dict[str, dict[str, float]] = {
            "gender": {k.value: v for k, v in q.gender.items()},
            "speech_register": {k.value: v for k, v in q.speech_register.items()},
            "age_band": {k.value: v for k, v in q.age_band.items()},
            "mode": {k.value: v for k, v in q.mode.items()},
            "duration_band": {b.name: b.share for b in p.duration_bands},
            "digit_style": {k.value: v for k, v in q.digit_style.items()},
        }
        self._allowed_bands = {m.value: tuple(b) for m, b in p.mode_allowed_bands.items()}
        self.notes: list[str] = []  # where a pilot-size plan departed from the exact quotas; reset by every plan()

    # ---- sizing ------------------------------------------------------------ #

    def sizing(self) -> Sizing:
        p = self._config.pipeline
        mean = math.fsum(b.share * b.target_midpoint_s for b in p.duration_bands)
        total = math.floor(p.budget.hours_total * 3600 / (mean * p.budget.voices_per_script) + 0.5)
        shares = {d.name: d.share for d in self._config.domains.domains}
        domains = largest_remainder(total, shares)
        hours = total * mean * p.budget.voices_per_script / 3600
        return Sizing(mean_target_s=round(mean, 6), scripts_total=total, estimated_hours=round(hours, 3),
                      domains={str(k): v for k, v in domains.items()})

    def _per_scenario(self, domain: str, cards: Sequence[ScenarioCard]) -> dict[str, int]:
        total = self.sizing().domains.get(domain)
        if total is None:
            raise PlannerError(f"domain {domain!r} is not in the domain config")
        counts = largest_remainder(total, {c.scenario_id: 1.0 for c in cards})
        cap = self._config.pipeline.budget.max_scripts_per_scenario
        if max(counts.values()) > cap:
            raise PlannerError(f"{domain}: {total} scripts over {len(cards)} scenarios needs {max(counts.values())} "
                               f"per scenario, above max_scripts_per_scenario {cap}")
        return {str(k): v for k, v in counts.items()}

    # ---- planning ---------------------------------------------------------- #

    def plan(
        self,
        cards: Sequence[ScenarioCard],
        *,
        bank_counts: Mapping[str, int],
        only: Collection[str] | None = None,
    ) -> tuple[SlotPlan, ...]:
        """Same cards + same config -> identical output.

        ``cards`` must hold every card of each domain it touches. ``bank_counts`` (the frozen bank's
        ``manifest.domain_counts``) is the check: a domain with fewer cards would spread the whole domain total
        over too few scenarios, so it raises instead. ``only`` returns just the rows of those scenario ids;
        they are dealt with their whole domain, so they equal their slice of a full plan.

        Plans every card except those marked ``ReviewStatus.STRIKE``; the others absorb a struck card's share.
        The frozen bank records no human approval, so cards are ``PENDING`` and are planned as they are
        (ARCHITECTURE.md §5).
        """
        self.notes = []
        if len({c.scenario_id for c in cards}) != len(cards):
            raise PlannerError("duplicate scenario ids")
        given = Counter(c.domain for c in cards)
        for domain, n in sorted(given.items()):
            if domain not in bank_counts:
                raise PlannerError(f"domain {domain!r} is not in the bank counts")
            if n != bank_counts[domain]:
                raise PlannerError(f"{domain}: {n} of {bank_counts[domain]} scenarios given; pass the whole domain "
                                   "and select rows with only=")
        if only is not None:
            unknown = set(only) - {c.scenario_id for c in cards}
            if unknown:
                raise PlannerError(f"only names scenarios that are not in cards: {sorted(unknown)}")
        by_domain: dict[str, list[ScenarioCard]] = defaultdict(list)
        for card in sorted(cards, key=lambda c: c.scenario_id):
            if card.review_status is not ReviewStatus.STRIKE:
                by_domain[card.domain].append(card)
        out: list[SlotPlan] = []
        for domain in sorted(by_domain):
            out.extend(self._plan_domain(domain, by_domain[domain]))
        if only is not None:
            out = [p for p in out if p.scenario_id in only]
        return tuple(out)

    def _plan_domain(self, domain: str, cards: list[ScenarioCard]) -> list[SlotPlan]:
        p = self._config.pipeline
        n = self._per_scenario(domain, cards)
        rows = [n[c.scenario_id] for c in cards]
        total = sum(rows)
        drng = lambda axis: _rng(self._prefix, domain, axis)  # noqa: E731

        # A. minimal pairs
        hard_shares = dict(p.quotas.hard_case)
        pair_share = hard_shares.pop(MINIMAL_PAIR_KEY, 0.0)
        halves = 2 * math.floor(total * pair_share / 2 + 0.5)
        pairs_total = halves // 2
        pair_rows = self._split_pairs(domain, pairs_total, rows)
        pairs_total = sum(pair_rows)
        kinds: list[str] = []
        if pairs_total:
            assert p.quotas.pair_differs_in is not None
            kinds = [k for k, m in largest_remainder(pairs_total, dict(p.quotas.pair_differs_in)).items()
                     for _ in range(m)]
            drng("pair_kind").shuffle(kinds)

        # B. hard case over singles
        singles = [r - 2 * k for r, k in zip(rows, pair_rows)]
        hard_totals = largest_remainder(sum(singles), hard_shares)
        hard = round_matrix(singles, hard_totals, drng("hard_case"))

        # C. other axes over slots
        forbidden = {
            "gender": frozenset((i, g.value) for i, c in enumerate(cards)
                                for g in Gender if not self._tagger.roles_for(c, g)),
            "age_band": frozenset((i, a.value) for i, c in enumerate(cards)
                                  for a in AgeBand if not self._tagger.roles_for(c, None, a)),
        }
        counts: dict[str, list[dict[str, int]]] = {}
        for axis in AXES:
            totals = largest_remainder(total, self._shares[axis])
            counts[axis] = round_matrix(rows, totals, drng(axis), forbidden.get(axis, frozenset()))

        # Units per scenario, with hard cases and axes
        units_by_scenario: list[list[_Unit]] = []
        kind_iter = iter(kinds)
        for i, card in enumerate(cards):
            srng = functools.partial(_rng, self._prefix, card.scenario_id)
            hard_list = [HardCaseType(k) for k, m in hard[i].items() for _ in range(m)]
            srng("hard_case").shuffle(hard_list)
            units = [_Unit(size=2, pair_kind=next(kind_iter)) for _ in range(pair_rows[i])]
            units += [_Unit(size=1, hard=h) for h in hard_list]
            self._cross(card.scenario_id, units, {a: dict(counts[a][i]) for a in AXES}, srng)
            self._repair_joint(card, units)
            units_by_scenario.append(units)

        # D. position over hard-case units
        hard_rows = [sum(u.is_hard for u in units) for units in units_by_scenario]
        pos_shares = {k.value: v for k, v in p.quotas.position.items()}
        pos = round_matrix(hard_rows, largest_remainder(sum(hard_rows), pos_shares), drng("position"))
        for i, units in enumerate(units_by_scenario):
            values = [Position(k) for k, m in pos[i].items() for _ in range(m)]
            _rng(self._prefix, cards[i].scenario_id, "position").shuffle(values)
            for u, v in zip((u for u in units if u.is_hard), values):
                u.position = v

        # F. targets over units, per band
        self._targets(domain, [u for units in units_by_scenario for u in units])

        # G. order, ids, rows
        out: list[SlotPlan] = []
        for card, units in zip(cards, units_by_scenario):
            _rng(self._prefix, card.scenario_id, "order").shuffle(units)
            k = vg = 0
            for u in units:
                halves_of = [("a", None), ("b", None)] if u.size == 2 else [(None, None)]
                group = None
                if u.size == 2:
                    vg += 1
                    group = f"{card.scenario_id}-vg{vg:02d}"
                for half, _ in halves_of:
                    k += 1
                    out.append(self._row(card, k, u, half, group))
        return out

    def _split_pairs(self, domain: str, pairs_total: int, rows: list[int]) -> list[int]:
        """Pairs per scenario, in proportion to its slots, but never more than it can hold (two slots each). At a
        full-size plan every scenario has room and this is the plain proportional split. At a pilot size some
        scenarios are too small: their share moves to scenarios with room, and what no scenario can hold is
        dropped and noted, so a small plan still builds."""
        if not pairs_total:
            return [0] * len(rows)
        room = [r // 2 for r in rows]
        given = largest_remainder(pairs_total, {i: float(r) for i, r in enumerate(rows)})
        pairs = [min(given.get(i, 0), room[i]) for i in range(len(rows))]
        spare = pairs_total - sum(pairs)
        while spare > 0:
            open_ = {i: float(rows[i]) for i in range(len(rows)) if pairs[i] < room[i]}
            if not open_:
                break
            for i, extra in largest_remainder(min(spare, sum(room) - sum(pairs)), open_).items():
                pairs[i] += min(extra, room[i] - pairs[i])
            spare = pairs_total - sum(pairs)
            if spare and all(pairs[i] >= room[i] for i in range(len(rows))):
                break
        if sum(pairs) < pairs_total:
            self.notes.append(f"{domain}: {pairs_total - sum(pairs)} of {pairs_total} minimal pairs do not fit in "
                              "the scenarios at this size and were dropped")
        return pairs

    def _place_pair(self, u: _Unit, left: dict[str, Counter[str]], prng) -> None:
        """Give a pair one value per axis, two of each. Raises ``_NoRoom`` when an axis has no value left twice."""
        for axis in AXES:
            if axis == "duration_band":
                continue
            if axis == "mode":
                options = [m for m in sorted(left["mode"]) if left["mode"][m] >= 2 and any(
                    left["duration_band"][b] >= 2 for b in self._bands_for(m))]
            else:
                options = [v for v in sorted(left[axis]) if left[axis][v] >= 2]
            if not options:
                raise _NoRoom(axis)
            value = prng.choices(options, weights=[left[axis][v] for v in options])[0]
            u.axes[axis] = value
            left[axis][value] -= 2
        bands = [b for b in sorted(left["duration_band"])
                 if left["duration_band"][b] >= 2 and b in self._bands_for(u.axes["mode"])]
        if not bands:
            raise _NoRoom("duration_band")
        band = prng.choices(bands, weights=[left["duration_band"][b] for b in bands])[0]
        u.axes["duration_band"] = band
        left["duration_band"][band] -= 2

    def _repair_joint(self, card: ScenarioCard, units: list[_Unit]) -> None:
        """A gender and an age band can each be voiceable in a scenario while no one person fits both (a scenario whose
        only elder is a grandfather has no woman of 51 or older). Swap age bands between two units of the same size
        until both fit, which keeps every count exact; a pair with no pair to swap with trades its age band with two singles that share one. A unit that
        still cannot be fixed stays; the report counts it."""
        def fits(gender: str, age: str) -> bool:
            return bool(self._tagger.roles_for(card, Gender(gender), AgeBand(age)))

        for u in units:
            if fits(u.axes["gender"], u.axes["age_band"]):
                continue
            fixed = False
            for v in units:
                if v is u or v.size != u.size:
                    continue
                if fits(u.axes["gender"], v.axes["age_band"]) and fits(v.axes["gender"], u.axes["age_band"]):
                    u.axes["age_band"], v.axes["age_band"] = v.axes["age_band"], u.axes["age_band"]
                    fixed = True
                    break
            if fixed or u.size != 2:
                continue
            # A minimal pair (two slots) with no other pair to swap with: swap its age band with two single slots that share
            # one age band. Two slots trade places with two slots, so every count stays exact. (31 Oct: found when the 140 h
            # plan on scen-v2 left 2 slots of social_family-021, a pair on a cell no role can voice, without a speaker.)
            singles = [v for v in units if v.size == 1]
            for i, v1 in enumerate(singles):
                for v2 in singles[i + 1:]:
                    age = v1.axes["age_band"]
                    if v2.axes["age_band"] != age or not fits(u.axes["gender"], age):
                        continue
                    if fits(v1.axes["gender"], u.axes["age_band"]) and fits(v2.axes["gender"], u.axes["age_band"]):
                        u.axes["age_band"], v1.axes["age_band"], v2.axes["age_band"] = age, u.axes["age_band"], u.axes["age_band"]
                        fixed = True
                        break
                if fixed:
                    break

    def _cross(self, scenario_id: str, units: list[_Unit], counts: dict[str, dict[str, int]], srng) -> None:
        """Give every unit one value per axis; pairs take two of a value. Joint constraints are fixed in place.

        At a pilot size a scenario may have no value left twice on some axis. Its pair is then dissolved into two
        plain singles (the counts stay exact; only the pair is lost) and the planner notes it."""
        left = {a: Counter({str(k): v for k, v in c.items() if v}) for a, c in counts.items()}
        prng = srng("pairs")
        for u in [u for u in units if u.size == 2]:
            before = {a: Counter(c) for a, c in left.items()}
            try:
                self._place_pair(u, left, prng)
            except _NoRoom as exc:
                left = before
                at = units.index(u)
                units[at:at + 1] = [_Unit(size=1, hard=HardCaseType.NONE), _Unit(size=1, hard=HardCaseType.NONE)]
                self.notes.append(f"{scenario_id}: no {exc.axis} value left twice, so a minimal pair became two plain "
                                  "slots")
        single = [u for u in units if u.size == 1]
        for axis in AXES:
            values = [v for v, m in sorted(left[axis].items()) for _ in range(m)]
            assert len(values) == len(single)
            srng(axis).shuffle(values)
            for u, v in zip(single, values):
                u.axes[axis] = v
        for u in single:  # joint constraints: swap band, else mode, with another single of this scenario
            if u.axes["duration_band"] in self._bands_for(u.axes["mode"]):
                continue
            for key in ("duration_band", "mode"):
                partner = next((o for o in single if o is not u and self._fits_after_swap(u, o, key)), None)
                if partner is not None:
                    u.axes[key], partner.axes[key] = partner.axes[key], u.axes[key]
                    break
            else:  # a scenario of one or two slots: keep the mode, move the band to the nearest allowed one
                allowed = self._bands_for(u.axes["mode"])
                u.axes["duration_band"] = allowed[0]
                self.notes.append(f"{scenario_id}: mode {u.axes['mode']} could not swap into an allowed band, so its "
                                  f"band became {allowed[0]}")

    def _fits_after_swap(self, u: _Unit, o: _Unit, key: str) -> bool:
        a, b = dict(u.axes), dict(o.axes)
        a[key], b[key] = b[key], a[key]
        return all(x["duration_band"] in self._bands_for(x["mode"]) for x in (a, b))

    def _bands_for(self, mode: str) -> tuple[str, ...]:
        return self._allowed_bands.get(mode, tuple(self._bands))

    def _targets(self, domain: str, units: list[_Unit]) -> None:
        for name, band in self._bands.items():
            members = [u for u in units if u.axes["duration_band"] == name]
            if not members:
                continue
            low, high = band.target_range
            rng = _rng(self._prefix, domain, "target", name)
            k = len(members)
            values = [min(high, max(low, round((low + (i + rng.random()) / k * (high - low)) * 2) / 2))
                      for i in range(k)]
            rng.shuffle(values)
            for u, v in zip(members, values):
                u.target_s = v

    def _row(self, card: ScenarioCard, k: int, u: _Unit, half: str | None, group: str | None) -> SlotPlan:
        p = self._config.pipeline
        slot_id = f"{card.scenario_id}-{k:02d}"
        if u.size == 2:
            assert u.pair_kind is not None and half is not None
            hard = PAIR_HALF_TYPES[u.pair_kind][0 if half == "a" else 1]
        else:
            assert u.hard is not None
            hard = u.hard
        band = u.axes["duration_band"]
        low, high = p.entities_per_band[band]
        assert u.target_s is not None
        return SlotPlan(
            slot_id=slot_id, scenario_id=card.scenario_id, domain=card.domain,
            profile=SpeakerProfile(gender=Gender(u.axes["gender"]), age_band=AgeBand(u.axes["age_band"]),
                                   speech_register=Register(u.axes["speech_register"])),
            mode=Mode(u.axes["mode"]), duration_band=band, target_s=u.target_s, hard_case_type=hard,
            # A pair shares its position, except the plain half of a self-correction pair: it has no hard part.
            digit_style=DigitStyle(u.axes["digit_style"]),
            position=None if hard is HardCaseType.NONE else u.position, entity_count_range=(low, high),
            variant_group_id=group, pair_differs_in=u.pair_kind if u.size == 2 else None,  # type: ignore[arg-type]
            pair_half=half,  # type: ignore[arg-type]
            seed=f"{p.planner_version}:{slot_id}")

    @staticmethod
    def _axis_value(slot: SlotPlan, axis: str) -> str | None:
        if axis in ("gender", "speech_register", "age_band"):
            value: Any = getattr(slot.profile, axis)
        else:
            value = getattr(slot, axis)
        return None if value is None else str(getattr(value, "value", value))

    # ---- report -------------------------------------------------------------- #

    def report(self, plans: tuple[SlotPlan, ...], cards: Sequence[ScenarioCard] = ()) -> dict[str, Any]:
        """Realized counts per axis, per domain and per scenario, hours from the targets, and warnings."""
        p = self._config.pipeline
        sizing = self.sizing()
        card_by_id = {c.scenario_id: c for c in cards}
        by_domain: dict[str, list[SlotPlan]] = defaultdict(list)
        for s in plans:
            by_domain[s.domain].append(s)
        voices = p.budget.voices_per_script
        hours = math.fsum(s.target_s for s in plans) * voices / 3600
        domains: dict[str, Any] = {}
        warnings: list[str] = []
        for domain, slots in sorted(by_domain.items()):
            by_scenario: dict[str, list[SlotPlan]] = defaultdict(list)
            for s in slots:
                by_scenario[s.scenario_id].append(s)
            axes = {axis: dict(sorted(Counter(self._axis_value(s, axis) or "none" for s in slots).items()))
                    for axis in (*AXES, "hard_case_type", "position", "pair_differs_in")}
            # Largest |count - proportional| in any scenario. Hard cases are dealt over singles (pair halves
            # follow their pair kind), so that axis is measured over singles only.
            deviation = {}
            for axis in AXES + ("hard_case_type",):
                pool = [s for s in slots if s.pair_half is None] if axis == "hard_case_type" else slots
                totals = Counter(self._axis_value(s, axis) for s in pool)
                worst = 0.0
                for sc in by_scenario.values():
                    mine = [s for s in sc if s in pool] if axis == "hard_case_type" else sc
                    c = Counter(self._axis_value(s, axis) for s in mine)
                    for v, m in totals.items():
                        worst = max(worst, abs(c.get(v, 0) - len(mine) * m / len(pool)))
                deviation[axis] = round(worst, 3)
            bands = {}
            for name, band in self._bands.items():
                ts = [s.target_s for s in slots if s.duration_band == name]
                if not ts:
                    continue
                low, high = band.target_range
                bins = Counter(min(int((t - low) / (high - low) * 5), 4) for t in ts)
                bands[name] = {"slots": len(ts), "target_min": min(ts), "target_mean": round(sum(ts) / len(ts), 2),
                               "target_max": max(ts), "fifths": [bins.get(i, 0) for i in range(5)]}
            scenarios = {sid: self._scenario_report(sc, card_by_id.get(sid)) for sid, sc in sorted(by_scenario.items())}
            warnings.extend(w for sc in scenarios.values() for w in sc["warnings"])
            domains[domain] = {
                "slots": len(slots), "scenarios": len(by_scenario),
                "hours": round(math.fsum(s.target_s for s in slots) * voices / 3600, 3),
                "planned_scripts": sizing.domains.get(domain), "axes": axes,
                "max_scenario_deviation": deviation, "bands": bands, "scenario_detail": scenarios,
            }
        return {
            "config_version": p.config_version, "config_status": p.status,
            "config_fingerprint": self._config.fingerprint, "planner_version": p.planner_version,
            "scenario_set_version": p.scenario_set_version, "people_tagger_fingerprint": self._tagger.fingerprint,
            "people_tagger_versions": self._tagger.versions,
            "mean_target_s": sizing.mean_target_s, "scripts_total_all_domains": sizing.scripts_total,
            "slots": len(plans), "hours_from_targets": round(hours, 3), "hours_total": p.budget.hours_total,
            "hours_cap": p.budget.hours_cap,
            "flags": {"config_status": p.status},
            "warning_count": len(warnings), "pilot_size_notes": list(self.notes), "domains": domains,
        }

    def _scenario_report(self, slots: list[SlotPlan], card: ScenarioCard | None) -> dict[str, Any]:
        detail: dict[str, Any] = {
            "slots": len(slots), "pairs": len({s.variant_group_id for s in slots if s.variant_group_id}),
            "axes": {axis: dict(sorted(Counter(self._axis_value(s, axis) or "none" for s in slots).items()))
                     for axis in (*AXES, "hard_case_type")},
            "warnings": [],
        }
        if card is None:
            return detail
        sid = card.scenario_id
        roles = {g.value: list(self._tagger.roles_for(card, g)) for g in Gender}
        detail["roles_by_gender"] = roles
        warnings: list[str] = detail["warnings"]
        n_entities = len(card.entities)
        top = max(s.entity_count_range[1] for s in slots)
        if top > n_entities:
            warnings.append(f"{sid}: slots ask for up to {top} entities but the scenario describes {n_entities} "
                            "(value_label can draw several values from one description)")
        repairable = {e.type for e in card.entities} & REPAIRABLE_SLOT_TYPES
        needs = {HardCaseType.SELF_CORRECTION_ENTITY, HardCaseType.CONDITION}
        if len(repairable) <= 1 and any(s.hard_case_type in needs for s in slots):
            warnings.append(f"{sid}: self-correction or condition slots but only {len(repairable)} repairable "
                            "entity type")
        if not ({e.type for e in card.entities} & {SlotType.AMOUNT_INR, SlotType.TIME, SlotType.DATE}):
            n_approx = sum(s.hard_case_type is HardCaseType.APPROXIMATE_RELATIVE for s in slots)
            if n_approx:
                warnings.append(f"{sid}: {n_approx} approximate_relative slots but the card has no amount, time or date entity")
        for g, fitting in roles.items():
            used = sum(s.profile.gender.value == g for s in slots)
            if used and len(fitting) == 1:
                warnings.append(f"{sid}: {used} {g} slots but only one fitting role ({fitting[0]})")
        unfit = [s.slot_id for s in slots if not self._tagger.roles_for(card, s.profile.gender, s.profile.age_band)]
        detail["unfit_gender_age_slots"] = unfit
        if unfit:
            warnings.append(f"{sid}: {len(unfit)} slots have a gender and age no person of the scenario can voice "
                            f"({', '.join(unfit[:3])}{'...' if len(unfit) > 3 else ''})")
        warnings.extend(self._tagger.warnings(card))
        return detail
