# Planner implementation plan (Stage 2)

Status: **implemented 2026-10-24 on branch `planner`.** Items marked *decided* were chosen by the workstream B owner in the planner Q&A (2026-10-24). Proposals P1, P2 and the per-bucket entity ranges were implemented after the go-ahead to start; they stay open to review. §13 lists where the implementation differs from this plan.

This step covers `Planner.plan`, `Planner.report`, `Planner.swap`, the people-gender tagger, `RunStore.append_slot_plans`, `sdg plan`, the config changes, tests and docs. `SpecBuilder`, the writers and later stages stay interfaces.

---

## 1. Decisions from the Q&A

| # | Topic | Decision |
|---|---|---|
| D1 | Sizing | *Decided:* **set by hours.** Script counts come from `hours_total`, `domain_share` and the estimated mean target duration. The per-scenario count is a maximum, not a fixed number. |
| D2 | Dealing | *Decided:* **stratified.** Each domain's total on every axis is exact. Every scenario is within ±1 of proportional on every axis (forbidden cells excepted, §4). |
| D3 | Dialect | *Superseded 29 Oct:* the dialect axis is removed; the planner deals an age band instead (`quotas.age_band`), and never an age or gender a scenario's roles cannot voice (report: `unfit_gender_age_slots`). |
| D4 | Minimal pairs | *Decided:* new quota `quotas.pair_differs_in`. The two halves are adjacent in one scenario and share every axis except the hard case. |
| D5 | Digit style | *Decided:* its own deck from `quotas.digit_style`. |
| D6 | Position | *Decided:* only on hard-case slots; every slot with hard case `none` gets `null`. The halves of a pair share a position, except the plain half of a self-correction pair, which has no hard part (revised 2026-10-24 after the PR review). |
| D7 | Swap | *Decided:* build `Planner.swap` now. |
| D8 | Deliverables | *Decided:* planner, report, swap, `sdg plan`, `slots.jsonl` through `RunStore`. `SpecBuilder` stays an interface. |
| D9 | Buckets | *Decided:* four buckets, **5–10 / 10–20 / 20–40 / 40–60 s**, with shares **10 / 25 / 45 / 20 %**. |
| D10 | Target within bucket | *Decided:* **spread across the band.** Each slot gets its own seeded `target_s`, stratified so the whole band is covered. The top band's targets are capped at ~55 s, so TTS overshoot stays under the 60 s PS limit. |
| D11 | Off-bucket clips | *Decided:* **re-bucket by measured length.** The planned band is a target only. The final metadata carries the measured bucket. Reports compare planned and measured shares, and `words_per_second` is recalibrated from the first renders. A clip is hard-rejected only above 60 s. |
| D12 | Gender vs people | *Decided:* **code tags people** as female, male or neutral. The planner respects what each scenario can carry. The brief prompt lists the roles that fit each slot's gender, and a brief check fails a mismatch. |

## 2. Duration buckets (D9–D11)

**Config.** These replace the three illustrative bands.

| Band name | Range (s) | Share | Target range (s) | Words at 2.5 w/s | Entities (proposal) | Disfluency max (proposal) |
|---|---|---|---|---|---|---|
| `d05_10` | 5–10 | 0.10 | 5–10 | 12–25 | [1, 2] | 1 |
| `d10_20` | 10–20 | 0.25 | 10–20 | 25–50 | [2, 3] | 2 |
| `d20_40` | 20–40 | 0.45 | 20–40 | 50–100 | [3, 5] | 3 |
| `d40_60` | 40–60 | 0.20 | 40–**55** | 100–137 | [5, 8] | 4 |

- The new optional field `DurationBand.target_max_s` (here only `d40_60: 55`) sets the target range to `[min_s, target_max_s or max_s]`. The config loader checks `min_s < target_max_s ≤ max_s`.
- **Proposal:** the entity ranges above. A 5–10 s clip is 12–25 words, and one phone number alone is 10 words, so the old short-band minimum of 2 entities is too dense. Disfluency allowed types stay as they are per size.
- **Proposal:** `mode_allowed_bands.voice_note: [d10_20, d20_40, d40_60]`. This matches the old "medium or long" (≥ 15 s → ≥ 10 s now).

**Per-slot target (D10).** Say a domain deals `k` slots to a band of target range `[a, b]`. The targets are `a + (i + u_i)/k × (b − a)` for `i = 0..k−1`, with seeded jitter `u_i ∈ [0, 1)`, rounded to 0.5 s and then shuffled onto the band's slots. That is one value per equal sub-interval, so every part of the bucket is covered. A pair shares its target. `SlotPlan` gets a new field, `target_s: float`. `SpecBuilder` later sets `word_target = round(target_s × words_per_second)`.

**Sizing (D1).**
- `mean_s` is the mean of the target-range midpoints weighted by share: 0.1·7.5 + 0.25·15 + 0.45·30 + 0.2·47.5 = **27.5 s**.
- 100 h → 13,091 scripts (about 623 per domain); 170 h → 22,255 scripts (until 31 Oct); **140 h → 18,327 scripts** with the current scenario-weighted shares over the 883 cards of `scen-v2` (20 to 21 per scenario).
- That is about **14 per scenario**, and **about 18 for telecom** (35 scenarios). Both are under the max of 23.
- After planning, the report gives hours from the actual `target_s` sum, not only from the estimate.

**After TTS (D11).** This is not planner code, but it is a contract the planner's output must support. The hand-off record keeps `planned_band` and `target_s`. TTS (B3) adds `measured_s` and `measured_band`. Clips over 60 s are rejected and rewritten shorter. A per-band planned-vs-measured report drives the recalibration of `words_per_second`. Bucket shares are therefore exact as *targets*. Measured shares are reported, not forced.

## 3. People gender (D12)

**Finding (checked on the bank, 2026-10-24).** ARCHITECTURE §7 says the speaker roles are gender-neutral. That is wrong.

- First count (substring check): 865 of 4,275 people have a gendered role name: father 149, son 123, mother 122, wife 102 …
- The implemented tagger, which also reads snake_case compounds (`woman_customer`, `groom_mother`), finds **1,230** gendered people in 663 of 924 scenarios.
- Pronouns in descriptions give 293 review warnings.
- Two scenarios (`social_family-016`, `-045`, brothers dividing land) have no person a female speaker can voice.

**Tagger** (new module `people.py`; the frozen bank is not touched):
- `PeopleTagger.tag(card) -> tuple[PersonTag, ...]`, where `PersonTag = {role, gender: female|male|neutral, basis: role_word|override|none, pronoun_hint: female|male|mixed|None}`.
- The gender comes **only** from whole words in the role name. Those words live in a new list, `role_gender_words`, in `data/resources/lexicon.yaml` (mother, wife, widow, बहू …; father, husband, son …).
- A pronoun in the description ("his", "she") is recorded as a **hint and a report warning**, never as a tag. In "the shopkeeper who sold his son a phone", "his" does not make the shopkeeper male.
- A reviewable override file, `data/resources/people_gender_overrides.yaml` (`scenario_id → role → gender`), wins over the lexicon. It starts empty. Humans fill it from the warnings.
- `sdg scenarios people [--warnings]` prints the table for review. The tagger fingerprint (lexicon + overrides) goes into the report and later into provenance.

**Planner use.**
- A scenario can carry a female slot only if it has a female or neutral person, and the same for male.
- Infeasible cells become **forbidden** in the gender matrix rounding (§4). The other scenarios of the domain absorb the difference, so domain gender totals stay exact. Only `social_family-016` and `-045` are affected today.
- The report lists, per scenario and gender, the roles available. It flags tight ones, where a gender has a single fitting role, against the role soft cap.

**Later stages (contract, not built here).**
- The brief prompt shows each slot the speaker roles that fit its gender.
- A brief check fails a `speaker_role` whose tag conflicts with the slot gender. Neutral roles always fit.
- The listener's gender (from the tags; `neutral` → the brief must choose) goes to the writer. Hindi past-tense agreement with the listener needs it ("आप आई थीं").

## 4. Dealing algorithm (D2, D4–D6, D10, D12)

All randomness is seeded from `"{planner_version}|{scenario_set_version}|{domain}|<axis>"` (SHA-256 → `random.Random`, like `entities._rng`). For each domain, `N` is the domain's slot count and `n_s` the count for scenario `s`.

- **A. Pairs.**
  - Halves `H = 2·round(N·share_pair/2)`, so the count is even.
  - The `P = H/2` pairs are split over scenarios by largest remainder (LR) in proportion to `n_s`.
  - The pair kinds are an exact LR deck from `quotas.pair_differs_in`, shuffled.
  - A pair is one **unit** of 2 slots, and every other slot is a unit of 1.
- **B. Hard case.** The non-pair totals come from LR over `N − H` with renormalised shares. They are split per scenario over its single slots by matrix rounding.
- **C. Other axes** (gender, register, age band, mode, band, digit style).
  - Domain totals come from LR over `N`, and per-scenario counts from matrix rounding (gender with its forbidden cells).
  - Each pair then takes a value with ≥ 2 left in its scenario, and singles get the rest. Domain slot totals stay exact.
- **D. Position.** Dealt over the hard-case **units**, with pairs counted once. LR plus matrix rounding. The plain half of a self-correction pair gets `null`.
- **E. Cross.**
  - Per scenario, each axis list is shuffled on its own and zipped onto the units.
  - Joint constraints (`voice_note` not in `d05_10`) are fixed by swapping band values between units of the same scenario. That keeps the counts unchanged. If no fix is possible, the planner raises.
- **F. Targets.** `target_s` is set per band as in §2.
- **G. Ids.**
  - Units are shuffled within the scenario. Slot ids are `"{scenario_id}-{k:02d}"`, with the two pair halves consecutive (a, b).
  - Seeds are `"{planner_version}:{slot_id}"`, and `variant_group_id` is `"{scenario_id}-vg{j:02d}"`.
  - The output is ordered by domain → scenario → slot (the fixed processing order of §12.2).

**Matrix rounding.** It takes row totals `r_s`, column totals `c_v`, ideal cells `r_s·c_v/Σr` and optional forbidden cells. Forbidden ideals are zeroed and spread over the row's allowed cells first. Then it floors the cells and hands out the remaining +1s with a Gale–Ryser greedy that prefers the largest fractional parts (ties broken by the seed). So every allowed cell is the floor or ceiling of its ideal. The margins are verified. If the greedy fails, it raises; that is tested on all 21 real domains.

## 5. Swap (D7)

`Planner.swap(plans, slot_id, avoid=None, attempt=1) -> SwapResult(plans, changed_slot_ids)`

- It swaps the whole axis set (profile, mode, band, `target_s`, hard case, digit style, position, entity range, pair fields) with a partner in the same domain and a different scenario. Slot ids, scenario ids and seeds stay where they are, so totals stay exact.
- Singles swap with singles. A pair half moves its whole pair against another pair.
- Both scenarios must still be gender-feasible after the swap.
- **Proposal P2:** `avoid = {axis: {values}}` is set by the caller. Without it, the partner must differ from the slot in `mode` or `hard_case_type`.
- It is seeded by `(slot_id, attempt)`. It raises if no partner qualifies. Persisting the swap and re-briefing both slots is left to the brief stage.

## 6. Report (`plan_report.json`)

- **Run level:**
  - config version and fingerprint, planner version, scenario set version, tagger fingerprint
  - `mean_s` and the script total
  - hours from the actual `target_s` sum, against `hours_total` and the 200 h cap
- **Per domain:**
  - slots and hours
  - per-axis realized counts against the targets
  - the largest per-scenario deviation
  - per band: count, `target_s` min / mean / max, and a coverage histogram
- **Per scenario:**
  - slot count, per-axis counts and pairs
  - gender roles available
  - shortfall warnings:
    - the entity range max is above the scenario's number of entity descriptions
    - a self-correction or condition slot with only one repairable type
    - a gender with a single fitting role
    - pronoun-only gender hints
- **Flags:** `config_status: illustrative` (the `dialect_unspecified` flag was removed with the axis).

## 7. Config and model changes

- `duration_bands`: the four bands with `target_max_s` (§2). The keys of `entities_per_band` and `disfluency_per_band` change to match, and `mode_allowed_bands` moves to the new names.
- `quotas.pair_differs_in`: `{negation: 0.34, self_correction: 0.33, condition: 0.33}` (illustrative). The loader checks it sums to 1, that its keys are `PairKind` values, and that it is present whenever pairs have a share.
- **P1 (confirmed 2026-10-24 in the PR review):** `budget.scripts_per_scenario` → `budget.max_scripts_per_scenario`.
- `planner_version` → `planner-v1`.
- `SlotPlan.target_s` is new (`> 0`; the planner checks it lies in its band's target range).
- `lexicon.yaml` gets `role_gender_words`. The new file is `people_gender_overrides.yaml`. `EntityResources` checks both.

## 8. CLI and storage

- `sdg plan --run-id <id> [--domain d ...] [--runs-root runs] [--bank data/scenarios/v1]` writes `runs/<id>/config_snapshot.json`, `slots.jsonl` and `plan_report.json`. It refuses an existing `runs/<id>` folder and prints a short summary. The three files are written into a hidden staging folder that is renamed into place, so a crash leaves no half-written run and the id stays free (revised 2026-10-24 after the PR review: the snapshot used to be written before `slots.jsonl`, which locked the id after a crash).
- `sdg scenarios people [--warnings]` prints the tagger table.
- `RunStore.append_slot_plans` is implemented: canonical JSON lines, UTF-8, LF.

## 9. Tests

- **Determinism:** same inputs give byte-identical `slots.jsonl`, and planning one domain alone equals that domain's slice of the full plan.
- **Sizing:** totals as in §2, the LR splits, raises above the per-scenario max, struck cards skipped.
- **Exactness and balance:** exact domain totals per axis. Every scenario within ±1 of proportional for allowed cells, on all 21 real domains.
- **Targets:** every `target_s` inside its band's target range, none above 55 s, every sub-interval of each band hit in every domain, pair halves equal.
- **Gender:** tagger cases (role words, whole-word matching, the "his son" case does not tag, overrides win). No slot is planned whose gender has no fitting role in its scenario (`social_family-016`, `-045`). Domain gender totals stay exact.
- **Pairs:**
  - the half count is even
  - halves are adjacent and identical except the hard case
  - `PAIR_HALF_TYPES` holds
  - the pair-kind totals are exact
- **Position:** null exactly for `none` slots that are not pair halves.
- **Joint constraint:** no `voice_note` in `d05_10`.
- **Rows:** every row is a valid `SlotPlan` with a unique, well-formed id and the right seed.
- **Swap:** totals unchanged, `avoid` respected, pairs move whole, gender feasibility kept, raises when no partner exists.
- **Config:** the new validation cases.
- **CLI:** `sdg plan` and `sdg scenarios people`.
- **Foundation:** `Planner.plan` is dropped from the "unimplemented" list, and `test_only_the_planned_modules_exist` gets `people`.

## 10. Docs

- ARCHITECTURE is already updated in this revision:
  - §3: the four buckets, set-by-hours sizing, measured re-bucketing
  - §6: the stratified algorithm, `target_s`, gender feasibility, swap
  - §7: the gender correction and brief checks
  - §8: the word target
  - §13: the hand-off duration fields
  - §14: the risks
- README: the planner, the people tagger and the new commands, after implementation.

## 11. Follow-ups (not in this step)

- **`variant_group_id` mismatch:** `HardCaseBuilder.build_minimal_pair` makes its own hash id. `SpecBuilder` must use the plan's `variant_group_id`.
- **Brief stage:** turn a free-text `fits_slot: false` reason into `avoid`; persist swaps; check `speaker_role` against gender; pass the listener gender to the writer.
- **B3:** the measured-length fields, rewriting clips over 60 s, recalibrating `words_per_second`.
- **Human review:** fill `people_gender_overrides.yaml` from the pronoun-hint warnings.

## 12. Environment

Create `.venv` (Git-ignored) with `python -m venv .venv` and `pip install -e ".[dev]"`. System Python lacks `pyyaml`.

## 13. As built (differences from the plan)

- **Word lists:** they live in their own file, `data/resources/people_gender.yaml`, not in `lexicon.yaml`, so the entity catalog fingerprint does not change. They are split into `head_words` (kinship and role nouns, which decide only as the last word of a snake_case role) and `modifiers` (woman, man, boy, girl, widow …, which count anywhere). `wife_lawyer` (her lawyer) is neutral, `groom_mother` female, `woman_customer` female, `boy_aunt` female.
- **Overrides:** `people_gender_overrides.yaml` starts with one entry, `legal_documents-025: injured_man_relative: neutral`.
- **Signatures:**
  - `Planner(config, tagger)`.
  - `Planner.plan(cards, *, bank_counts, only=None)`. `cards` must hold whole domains, checked against the manifest's `domain_counts`. A partial domain used to spread the whole domain total over too few scenarios. `only` returns chosen scenarios' rows, which equal their slice of a full plan.
  - `Planner.swap(plans, cards, slot_id, avoid, attempt)` and `Planner.report(plans, cards)`. The cards are passed so gender feasibility and shortfall warnings stay pure functions.
- **Report deviation:** `max_scenario_deviation` is measured over singles for `hard_case_type`, because pair halves follow their pair kind.
- **Results** with the illustrative config:
  - 13,091 slots, 100.09 h from the targets (at 100 h, 27 Oct; at 170 h on `final_v1`, 30 Oct: 22,255 slots, 170.03 h; at 140 h on `scen-v2`, 31 Oct: 18,327 slots, 140.05 h; the repair of a minimal pair on a cell no role can voice was extended the same day, see STATE E30)
  - telecom 17–18 per scenario, the other domains 13–15
  - every axis within ±1 per scenario
  - 646 report warnings, about half of them pronoun hints
