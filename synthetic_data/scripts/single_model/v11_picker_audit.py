"""v11 offline audit of the value picker: rule violations over every card of the bank (x seeds), with the v11 picker switches off and on,
and the fact count per clip over a planned slots.jsonl. No network, no model.

    python scripts/single_model/v11_picker_audit.py --bank data/scenarios/v6 --resources data/resources_v6 --seeds 3
    python scripts/single_model/v11_picker_audit.py ... --plan <run>/slots.jsonl --wps 2.1      # adds the fact budget part
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace as N

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v9_features as F  # noqa: E402
import v10_brief as T  # noqa: E402
import v11_values as V  # noqa: E402
from sdg.entities import EntityCatalog  # noqa: E402
from sdg.models import AgeBand, DigitStyle, ScenarioCard, SlotPlan, SlotType  # noqa: E402

V11 = V.SWITCHES


def set_v11(on: bool) -> None:
    for name in V11:
        os.environ[f"SDG_{name}"] = "1" if on else "0"


PERIOD = ("सुबह", "दोपहर", "शाम", "रात")


def value_violations(card, world) -> collections.Counter:
    """Rule -> count of drawn values of this card that break it (only the value types a rule speaks about)."""
    c: collections.Counter = collections.Counter()
    amounts = []
    for i, (ent, meaning) in sorted(world.items()):
        e = card.entities[i]
        hint = e.description.lower()
        t = e.type
        surface = ent.created_surface or ""
        if t is SlotType.TIME and re.match(r"\d\d:\d\d", meaning):
            c["time:checked"] += 1
            mm = int(meaning[3:5])
            if mm not in (0, 15, 30, 45) and not V.SPECIFIC_MINUTE.search(hint):
                c["time_odd_minute"] += 1
            pod = V.part_of_day(hint)
            if pod:
                said = next((w for w in surface.split() if w in PERIOD), None)
                ok = {pod[1]} | ({"शाम"} if "tonight" in hint else set())
                if said not in ok:
                    c["time_part_of_day"] += 1
        elif t is SlotType.PERCENTAGE:
            c["pct:checked"] += 1
            v = float(meaning.split()[0])
            if not V.percent_ok(hint, v):
                c["pct_kind_range"] += 1
        elif t is SlotType.AMOUNT_INR:
            amounts.append((e.description, float(meaning.split()[0])))
        elif t is SlotType.DATE:
            c["date:checked"] += 1
            if V.date_violation(hint, meaning, surface):
                c["date_window"] += 1
        elif t is SlotType.COUNT_OR_ORDINAL:
            c["count:checked"] += 1
            gl = ent.created_value or ""
            form = "year" if gl.startswith("the year") else ("ordinal" if gl.startswith("the ordinal") else "cardinal")
            m = re.match(r"\d+", meaning)
            if V.count_violation(hint, form, int(m.group(0)) if m else None):
                c["count_kind"] += 1
        elif t is SlotType.QUANTITY_UNIT:
            want = F.explicit_unit(hint)
            if want:
                c["unit:checked"] += 1
                if meaning.split()[-1] != want:
                    c["unit_mismatch"] += 1
    if amounts:
        c["amount:checked_cards"] += 1
        for v in V.amount_violations(amounts):
            c["amount_" + v] += 1
        drawn = [(d, v, V.amount_role(d)) for d, v in amounts]
        for d, v, role in drawn:
            if not V.has_relation(d) and role == "part" and V.reference(d, drawn, ("base",)):
                c["amount:parts_with_a_base"] += 1
            if not V.has_relation(d) and role == "ceiling" and any(x[2] == "base" and V._s(V.COVERED, x[0].lower()) for x in drawn):
                c["amount:ceilings_over_purchases"] += 1
    return c


def bank_audit(cards, picker, seeds: int) -> collections.Counter:
    tot: collections.Counter = collections.Counter()
    for card in cards:
        for j in range(seeds):
            plan = N(seed=f"audit{j}|{card.scenario_id}", digit_style=DigitStyle.HINDI_NAMES, domain=card.domain,
                     profile=N(age_band=AgeBand.ADULT))
            tot += value_violations(card, picker.world(card, plan))
    return tot


def plan_audit(cards_by_id, picker, plan_path: Path, wps: float, limit: int | None) -> collections.Counter:
    """Facts per clip over the planned slots (v10 entity cap applied as in Run.fit_plan; the hard-case refit is not replayed)."""
    c: collections.Counter = collections.Counter()
    hist: collections.Counter = collections.Counter()
    # speed: one value world per card (seeded by the card, not the slot). The fact COUNT depends on which entities can be drawn, which
    # is the same for almost every seed; the values themselves are not audited here (bank_audit does that).
    real_world, cache = picker.world, {}

    def world(card, plan):
        if card.scenario_id not in cache:
            cache[card.scenario_id] = real_world(card, plan.model_copy(update={"seed": f"audit|{card.scenario_id}"}))
        return cache[card.scenario_id]

    picker.world = world
    with open(plan_path, encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if limit and n >= limit:
                break
            plan = SlotPlan.model_validate(json.loads(line))
            card = cards_by_id[plan.scenario_id]
            wt = max(1, round(plan.target_s * wps * 0.95))
            plan = plan.model_copy(update={"entity_count_range": T.capped_range(tuple(plan.entity_count_range), wt)})
            if getattr(plan.pair_half, "value", plan.pair_half) == "b":
                continue
            facts = picker.pick(card, plan, T.fact_preference(card, None, wt), word_target=wt)
            types = [e.type for e in facts["entities"]]
            k = len(types)
            codes = sum(t in picker.CODE_TYPES for t in types)
            c["slots"] += 1
            c["facts"] += k
            hist[(("<25" if wt < 25 else "<45" if wt < 45 else "<80" if wt < 80 else "80+"), k)] += 1
            if k > V.fact_budget(wt):
                c["over_budget"] += 1
            if codes > 1:
                c["two_codes"] += 1
            if wt < 25 and codes and SlotType.AMOUNT_INR in types:
                c["code_plus_amount_under25"] += 1
            if wt < 25 and k >= 2:
                c["two_plus_facts_under25"] += 1
    for (band, k), v in sorted(hist.items()):
        c[f"hist {band} words: {k} facts"] = v
    return c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="data/scenarios/v6")
    ap.add_argument("--resources", default="data/resources_v6")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--wps", type=float, default=2.1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-bank", action="store_true")
    ap.add_argument("--mode", choices=("both", "before", "after"), default="both")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cat = EntityCatalog.from_directory(Path(a.resources))
    picker = F.ValuePicker(cat)
    cards = [ScenarioCard.model_validate(json.loads(l)) for f in sorted(glob.glob(f"{a.bank}/*.jsonl"))
             for l in open(f, encoding="utf-8") if l.strip()]
    print(f"{len(cards)} cards")
    for label, state in (("before (v11 picker switches off)", False), ("after (v11 picker switches on)", True)):
        if a.mode != "both" and a.mode != label.split()[0]:
            continue
        set_v11(state)
        t0 = time.time()
        if not a.skip_bank:
            res = bank_audit(cards, picker, a.seeds)
            print(f"== bank x {a.seeds} seeds, {label} ({time.time() - t0:.0f} s)")
            for k in sorted(res):
                print(f"  {k}: {res[k]}")
        if a.plan:
            t0 = time.time()
            res = plan_audit({c.scenario_id: c for c in cards}, picker, Path(a.plan), a.wps, a.limit)
            print(f"== plan {a.plan} (wps {a.wps}), {label} ({time.time() - t0:.0f} s)")
            for k in res:
                print(f"  {k}: {res[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
