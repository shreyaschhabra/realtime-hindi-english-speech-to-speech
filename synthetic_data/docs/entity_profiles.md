# Scenario bank v2: profiled entities (plan, draft)

Status: **draft for team review, 27 Oct 2026.** Branch `entity-profiles`, from `fix/speech-resume-reliability` (`f9c7180`).
Decided by the workstream B owner (27 Oct): the scenarios themselves are modified, as a new bank version **v2**; v1 stays as it is.
Everything else here is a proposal until the open questions in §9 are answered. The speech-stage GitHub issue (voices, delivery tags,
audio checks) is separate and not covered here.

## 1. Problem

The brief stage assigns entity values that do not make sense ("दो मैल", a dose in बीघा). The brief judge (PR #32) was added to catch
these. The cause is upstream of the brief: **the scenario's entity descriptions do not say what the value measures**, so whatever picks
the value has to guess.

Measured on `main`'s sampler over all 6,910 scenario entities (27 Oct):

| Type | Fell back to a default (no keyword matched) | Example of a wrong value |
|---|---|---|
| `count_or_ordinal` | 233 of 589 (40%) | "how many animals each owner brings" → bare एक, no counted noun |
| `quantity_unit` | 94 of 304 | "the dose he named …" → तेरह बीघा |
| `percentage` | 35 of 165 | |
| `amount_inr` | 172 of 880 | "the rate per litre at the lower fat" → छह हज़ार तीन सौ सत्तर रुपये |

3,255 of 6,910 descriptions (47%) name more than one value ("the outstanding amount, the interest and the current limit"), and some
have the wrong type ("his rating" as `quantity_unit`).

PR #32 moved value writing to the brief LLM. That makes values plausible but gives up the rule that code chooses every value: the
value mix is no longer controlled, letter-and-digit IDs (PAN, vehicle) can no longer be made, and the judge adds a call per brief.

## 2. Idea

Make a **scenario bank v2** in which every entity is precise: one value per entity, the right type, and a structured description of
what the value is (unit or counted noun, plausible range, format). The story, setting and people are carried over unchanged. Code then
samples every value inside the entity's description, as on `main`, and the brief only picks which entities a script uses, by id.

```
bank v1 (frozen, unchanged) ──► entity pass (agents, per domain) ──► checker (code) ──► human spot-check ──► bank v2 (frozen)
                                                                                                              │
                     planner (feasibility per scenario) ◄─────────────────────────────────────────────────────┤
                     brief (picks entity ids)           ◄─────────────────────────────────────────────────────┤
                     catalog (samples inside the entity)◄─────────────────────────────────────────────────────┘
```

v1 stays in `data/scenarios/v1/` so earlier runs and the published batches still verify against it.

## 3. What changes in a scenario record

Only the `entities` list changes. A compound entity becomes several entities. Each entity gains an `id` and type-specific fields.

v1:
```json
"entities": [
  {"type": "count_or_ordinal", "description": "how many animals each owner brings"},
  {"type": "amount_inr", "description": "the outstanding amount, the interest and the current limit"}
]
```

v2:
```json
"entities": [
  {"id": "e1", "type": "count_or_ordinal", "description": "how many animals each owner brings",
   "form": "cardinal", "counted_noun": {"singular": "पशु", "plural": "पशु", "gender": "masculine"}, "range": [1, 30]},
  {"id": "e2", "type": "amount_inr", "description": "the outstanding amount", "basis": "total", "range": [20000, 300000]},
  {"id": "e3", "type": "amount_inr", "description": "the interest", "basis": "total", "range": [500, 30000]},
  {"id": "e4", "type": "amount_inr", "description": "the current limit", "basis": "total", "range": [50000, 500000]}
],
"entity_origin": {"e2": "v1#1", "e3": "v1#1", "e4": "v1#1", "e1": "v1#0"}
```

Fields per entity:

| Field | All types | Notes |
|---|---|---|
| `id` | yes | `e1`, `e2` … unique within the scenario; the brief refers to entities by this id |
| `type` | yes | corrected when the v1 type was wrong (the change is listed in `entity_origin` notes) |
| `description` | yes | English, names exactly one value |

| Type | Extra fields |
|---|---|
| `amount_inr` | `range: [min, max]` rupees; `basis` (`total`, `per_litre`, `per_kg`, `per_month`, `per_day` …) |
| `quantity_unit` | `unit` (a key from `data/resources/numerics.yaml`, 19 today), `range` in that unit |
| `count_or_ordinal` | `form` (`cardinal` / `ordinal`), **`counted_noun`** (Devanagari singular and plural, grammatical gender), `range` |
| `percentage` | `range` |
| `date` | `direction` (`past` / `future` / `either`), allowed `kinds` (day_month, relative, weekday, full_date) |
| `time` | `period` (`morning` / `afternoon` / `evening` / `night` / `any`) |
| `phone_number`, `otp_code`, `pin_code` | `format` (`phone10`, `otp4`, `otp6`, `pin4`, `postal6`) |
| `reference_id` | `kind` (one of the catalog's reference kinds, including letter-and-digit ones: vehicle, PAN, policy …) |
| list types (person, place, organisation …) | optional `person_gender`, `place_kind`; values still come from the catalog |

An entity that cannot be spoken as a value (e.g. "his rating" with no scale) is either retyped (count, percentage) or removed, with the
reason in `entity_origin`. The record-level `entity_origin` maps every v2 entity back to its v1 entity, so the change is auditable.

Bank files: `data/scenarios/v2/<domain>.jsonl` plus `manifest.json` with `scenario_set_version: scen-v2`,
`schema_version: scenario-card-v2`, the v1 content fingerprint it was built from, and the provenance of the entity pass (model, prompt
version, date) next to the original story provenance.

## 4. Phase 0: schema, checker and builder (code)

- `ScenarioEntity` gains the optional fields of §3; a v2 card requires them for its types (a v1 card still loads, so v1 runs keep working).
  `ScenarioCard` gains `entity_origin`.
- `ScenarioChecker` v2 rules: every entity has a unique `id` and the fields its type needs; `unit` is a known key; `range` is inside
  per-type limits (new `entity_limits` in `numerics.yaml`); `format`/`kind` are ones the catalog can make; `counted_noun` is Devanagari;
  every v1 entity is accounted for in `entity_origin`; story, setting, people and tensions are byte-identical to v1.
- `sdg scenarios build-v2 --from data/scenarios/v1 --entities <agent output dir>`: deterministic build of v2 from v1 plus the entity
  pass, then `freeze`. `sdg scenarios validate|stats|show|verify-freeze --bank data/scenarios/v2` work unchanged.
- Tests for every rule and for the v1-to-v2 build.

## 5. Phase 1: the entity pass (agents)

1. **Prompt** `config/prompts/entities_v2.md`: the rules of §3, the unit list, the reference kinds, per-type limits, worked examples
   (a compound split, a retype, a removal). Input: one scenario at a time (full record). Output: that scenario's v2 `entities` and
   `entity_origin` as JSON.
2. **Pilot:** one domain (`agriculture_livestock`, 44 scenarios), run with Haiku and with Sonnet. Checker on both; a person rates about
   30 entities from each (split right, type right, unit right, range plausible, counted noun right). Pick the model.
3. **Full run:** one agent per domain (21). Each agent reads its domain file and writes its output to a staging folder
   (`data/scenarios/v2_staging/<domain>.jsonl`); raw outputs are archived under `data/scenarios/v2_staging/raw/`.
4. **Repair loop:** checker failures go back to an agent with the reasons, at most twice; what still fails is fixed by hand.
5. **Spot-check:** a person reads a fixed, hash-chosen sample per domain (proposed 20 scenarios); error rate written to `STATE.md`.
6. **Build and freeze** v2 with `build-v2`; the staging folder is removed from the tree (the raw outputs stay archived).

## 6. Phase 2: catalog samples inside the entity

- `EntityCatalog.sample_entity(entity, digit_style, seed)`: amounts in `range` with the existing granularity; quantity in `unit` and
  `range`; count with its noun ("सात पशु", ordinal agreement from the noun's gender); percentage in `range`; dates in `direction`; times in
  `period`; codes and IDs by `format` / `kind` (restores letter-and-digit IDs).
- Keyword and domain fallbacks are not used for v2 entities.
- PR #32's LLM-written numeric values (`created_surface` / `created_value` for numeric types, `_require_spoken_value`,
  `_created_canonical`) are removed. Self-correction wrong values keep working because values are code-chosen again.
- `count_or_ordinal` surfaces include the counted noun; the writer prompt and the entity-presence check use the full surface.

## 7. Phase 3: brief stage uses entity ids

- The brief prompt lists the scenario's entities as `id`, type and description; a brief entity is `{"entity_id": "e3"}`. Copying
  `from` text and writing `value_label` go away (one entity is one value).
- `BriefChecker`: ids belong to this scenario; distinct count in the slot's range; `hard_case_target` names an entity whose type fits.
  List-type `catalog_id` choice stays as it is (open question Q5).
- Brief judge: no longer needed for entity values. Whether it stays for "wrong mouth" (rules B1, B2) is open question Q1.

## 8. Phase 4: planner deals only feasible slots (replaces most re-asks and swaps)

Today a brief that fails is re-asked once, and a slot the scenario "cannot carry" is swapped with another scenario's slot (up to two
times). Most of those failures are knowable before the brief.

- From the v2 entities and the people tagger, the planner computes per scenario: genders it can voice (already done); whether it has an
  entity that can take a self-correction (repairable type) or a condition (comparable type); how many entities it has, so which duration
  bands' entity ranges it can fill; which pair kinds fit.
- These become **forbidden cells** in the existing matrix rounding, as gender already is, so domain totals stay exact and infeasible
  slots are never dealt.
- After the brief, a failed slot is **rejected and replaced**: the planner adds a slot for the same domain and bucket in a top-up round
  (the same mechanism the audio stage will need for measured hours). One retry is kept for malformed output only. Swap, `fits_slot`,
  sibling clearing and the unfit path are removed.

## 9. Open questions

| # | Question | Proposal |
|---|---|---|
| Q1 | Was the brief judge only for entity values? Rules B1/B2 also check that a claim fits the speaker. | Drop it for entities; decide separately on B1/B2 |
| Q2 | Counts carry their counted noun? | Yes |
| Q3 | Haiku or Sonnet for the entity pass? | Decide from the pilot (§5.2) |
| Q4 | Modify the scenarios or keep a separate file? | **Decided 27 Oct: modify, as bank v2** |
| Q5 | List types (names, places): keep the brief's `catalog_id` choice or sample from entity hints? | Keep the brief's choice for now |
| Q6 | Range limits per type (`entity_limits`) | Draft from `numerics.yaml` profiles; reviewed with the pilot |
| Q7 | Spot-check size and who reviews | 20 scenarios per domain, two reviewers |
| Q8 | Also fix other v1 content issues in v2 (17 stories with digits, 31 outside 80-120 words, STATE S1)? | No: v2 changes entities only, so the diff stays reviewable |

## 10. Order of work and checks

| Step | Done when |
|---|---|
| P0 schema, checker, builder | tests pass; v1 still verifies; `build-v2` runs on a hand-made staging file |
| P1 pilot (1 domain, 2 models) | checker report + human ratings in `STATE.md`; Q3 answered |
| P1 full run | all 21 domains pass the checker; spot-check error rate recorded; v2 frozen |
| Switch | `config/pipeline.yaml` `scenario_set_version: scen-v2`; CLI `--bank` default `data/scenarios/v2` |
| P2 catalog | every v2 entity samples a value; value-mix report per type; old LLM-value path removed |
| P3 brief | pilot run of about 100 slots: brief losses and judge calls before vs after |
| P4 planner | plans build from 1 h to 100 h; no `fits_slot` swaps; brief losses replaced by top-up |
| Evaluation | a person rates value sense on 200 fixed slots, before (PR #32) vs after; result in `STATE.md` |

## 11. Risks and notes

- The 22 Oct rule "the bank is frozen and never edited" now means "each bank version is frozen"; `ARCHITECTURE.md`,
  `ARCHITECTURE_CURRENT.md` and `STATE.md` record the change to v2.
- The entity pass is only as good as the model; the pilot and the spot-check measure that, not assume it.
- Ranges can be plausible but too narrow, which shrinks variety. The value-mix report in P2 shows it.
- Splitting compound entities raises the entity count per scenario, which changes how many slots each scenario can carry; the planner
  report shows it.
- Removing the swap path changes the planner's exactness: top-up slots must keep domain totals per axis.
