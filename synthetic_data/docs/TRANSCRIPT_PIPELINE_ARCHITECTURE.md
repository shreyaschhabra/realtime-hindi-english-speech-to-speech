# Synthetic transcript generation: architecture and plan

**Updated 2 Nov 2026 (config `pipeline-v18-2026-11-01`). Results, the pilot rounds and the similarity evidence are in report/REPORT.md.** This document covers everything up to and including transcript generation: what we produce, the scenario bank, the planner, the entity catalog, the hard parts, the one writer call, the gates, how to run it, cost, every decision with its reason, the evidence behind the numbers, and the open problems. Speech (TTS) and later stages are out of scope here, apart from the fields the transcript hands to them.

> **Status note, 7 Nov 2026.** Written 1-2 Nov for the 995-card bank, config v18 and the Muse runs. Since then: the bank was refreshed to **1,029 cards** (6 Nov); the default writer is **v17** and the default config **v25**; the plan is still **17,305 slots, 140 h** (a replan of the refreshed bank gave 17,305 slots). Card counts and the per-domain table below are the 995-card values; `config/domains.yaml` still uses the 995-card proportions (see PROJECT_HISTORY insight 11). Final sets: FINAL_DELIVERABLES.

Tags used below: **[measured]** = run and counted in this repo, **[inferred]** = derived from measurements, **[proposed]** = a chosen value not yet checked against real data, **[decided]** = an owner decision.

---

## Contents

1. [At a glance](#1-at-a-glance)
2. [Goal, scope and schedule](#2-goal-scope-and-schedule)
3. [The pipeline end to end](#3-the-pipeline-end-to-end)
4. [Scenario bank](#4-scenario-bank)
5. [People, roles, gender and age](#5-people-roles-gender-and-age)
6. [Planner: sizing and every quota axis](#6-planner-sizing-and-every-quota-axis)
7. [Entity catalog and spoken value forms](#7-entity-catalog-and-spoken-value-forms)
8. [Hard parts and minimal pairs](#8-hard-parts-and-minimal-pairs)
9. [The writer call](#9-the-writer-call)
10. [Gates, repairs and retries](#10-gates-repairs-and-retries)
11. [Output: what one accepted transcript contains](#11-output-what-one-accepted-transcript-contains)
12. [Running it](#12-running-it)
13. [Cost and budget](#13-cost-and-budget)
14. [Decisions log](#14-decisions-log)
15. [Evidence behind the numbers](#15-evidence-behind-the-numbers)
16. [Known gaps and risks](#16-known-gaps-and-risks)
17. [Relation to the manual-recording set](#17-relation-to-the-manual-recording-set)
18. [Repository map](#18-repository-map)

---

## 1. At a glance

| Item | Value |
|---|---|
| Output | Hindi and Hinglish monologue transcripts, tagged with entities, disfluencies, delivery tags and one hard part each, ready for TTS |
| Hours planned | **140 h** of speech (planned from per-clip duration targets) [decided 31 Oct] |
| Clips planned | **17,305** (mean target 29.1 s) [measured from the plan] |
| Scenario bank | **`scen-v3`: 995 frozen cards in 24 domains**, 17 to 18 clips per card |
| Generation | **One LLM call per clip** [decided 31 Oct], code before and after the call |
| Writer model | `meta/muse-spark-1.3-contributor` through OpenRouter, temperature 0.8, 16,384 output tokens |
| Prompt | `config/prompts/writer_single_v5.md` |
| Config | `config/pipeline.yaml`, `config_version: pipeline-v18-2026-11-01`, `planner_version: planner-v1` |
| Runner | `scripts/single_model/bplus_run.py` |
| Retries | at most 3 writer calls per clip (1 + 2 reattempts) |
| Transcript cost | **$0.00207 per clip, about $36 for all 140 h** [measured on 3,846 clips] |
| State | 627 tests pass, plan check 13 of 13; **31.13 h (3,846 clips) generated, paused and resumable**; data in the private Hugging Face dataset `synth-data/Data_Final` |

```mermaid
flowchart LR
    A[Scenario bank<br/>scen-v3, 995 cards] --> B[Planner<br/>17,305 slots]
    B --> C[Context builder<br/>roles, menu, rules]
    C --> D[ONE writer call<br/>plan + tagged script]
    D --> E[Plan check<br/>entities build]
    E --> F[Gates<br/>format, entities, length,<br/>disfluency, tags, hard part]
    F -- fail, up to 2 reattempts --> C
    F -- pass --> G[Opening cap]
    G --> H[handoff.jsonl<br/>accepted transcript]
    F -- 3rd failure --> R[rejects.jsonl]
```

---

## 2. Goal, scope and schedule

**Goal.** Produce synthetic Hindi and Hinglish speech transcripts that look like real people talking about everyday situations, rich in the things a speech recogniser gets wrong: numbers, amounts, dates, times, codes, names, places and organisations, plus hard parts such as negation, conditions and self-corrections. The transcripts are then spoken by TTS. The synthetic set is one part of a combined pool; the problem statement caps synthetic plus real at **200 h** (`budget.hours_cap: 200`). The best 200 h of the combined real and synthetic pool are kept, so 140 h is a generation target, not a promise of kept hours.

**Scope of this document.** Scenario bank → planner → writer call → gates → accepted transcript in `handoff.jsonl`.

**Schedule** [decided, owner's rough plan of 31 Oct]:

```mermaid
gantt
    title Transcript generation to handover
    dateFormat  YYYY-MM-DD
    axisFormat  %d %b
    section Transcripts
    Pipeline final, pilot (Shreyas, Ayaan)        :done,    p1, 2026-10-31, 1d
    Generate all transcripts (Shreyas, Ayaan)     :active,  p2, 2026-11-01, 1d
    section After transcripts
    Quality check + TTS pipeline final (Ayaan, Saad) :      p3, 2026-11-02, 1d
    TTS generation                                 :        p4, 2026-11-03, 1d
    Hand over audio                                :milestone, p5, 2026-11-04, 0d
```

---

## 3. The pipeline end to end

| Step | Who decides | Code | What happens |
|---|---|---|---|
| 1. Bank | frozen data | `src/sdg/cards.py`, `data/scenarios/v3/` | 995 cards, verified against a content fingerprint before use |
| 2. Plan | code | `src/sdg/planner.py` | turns hours into slots and deals every axis exactly (section 6) |
| 3. Context | code | `bplus_run.py` (`fields`, `roles`, `menu_for`, `entity_list`) | picks the speaker role and listener for the slot's gender and age, the listener's gender, the entity list of the card, the trimmed catalog menu, the hard-part rule, the word target, the disfluency and delivery-tag budgets, summaries of earlier clips of the same card |
| 4. Writer call | model | prompt `writer_single_v5.md` | returns JSON: a `plan` (goal, moment, chosen entities by card number, catalog ids or created surfaces) then the tagged `sentences` |
| 5. Plan check | code | `sdg.plan_check.BriefChecker`, `check_plan` | entity refs exist, count inside the slot's range, values build from the catalog, the hard-part target fits |
| 6. Repairs | code | `drop_empty_text`, `normalize`, `canon_entities` | fixes small formatting slips instead of spending a retry, each repair logged |
| 7. Gates | code | `bplus_checks.run_checks` | blocking checks and recorded flags (section 10) |
| 8. Retry | code | `write_slot` | up to 2 reattempts with the failed checks and the previous reply in the prompt |
| 9. Opening cap | code | `opening_key`, `--opening-cap` | at most 15 accepted clips of a run may share their first three words |
| 10. Pairs | code | `run_card` | both halves of a minimal pair are kept or both are dropped |
| 11. Hand-off | code | `finish_slot`, `build_views` | writes the accepted row with views, entity spans and provenance |

**What code fixes, what the model chooses.** Code fixes: speaker role, speaker gender and age band, listener and listener gender, register, mode, duration and word target, hard-part type and polarity, digit style, entity count range, disfluency and delivery budgets. The model chooses: which of the card's entities to use, the goal, the moment and the wording. [decided, single-model design]

---

## 4. Scenario bank

A card is one short English story (80 to 120 words, third person) with its people (roles and one-line descriptions), its entities (type plus a description in words, never a value), and its tensions. Cards are frozen: read-only files, a manifest with a content fingerprint, verified on every load (`sdg scenarios --bank … verify-freeze`).

### Bank history

| Bank | Cards | What it is | Fingerprint (start) |
|---|---|---|---|
| `scen-v1` | 924 | the original bank, 21 domains, cards written by two models (each card's `source` names its model) | `c6ee0ee2…` |
| `scen-v2` | 883 | scen-v1 minus 41 weak cards (code-flag score ≥ 4, all Grok) [decided 31 Oct] | `2f307fcf…` |
| **`scen-v3`** | **995** | scen-v2 with real media brands made generic in 20 cards, plus 112 hand-written cards in 3 new domains [decided 31 Oct] | `9c8854fa…` |

All three banks stay in the repo; the config names the one in use (`scenario_set_version: scen-v3`).

### The 31 Oct review of every card

All 883 cards of `scen-v2` were read one by one (`docs/card_review_2026-10-31.csv`). Result: **all coherent, none cut.** Twenty media cards (`media_news_information-001` to `-020`) named real newspapers, TV channels and DTH companies and blamed them for wrong notices, misquotes or billing; those names were replaced with generic ones ("the Hindi daily", "the DTH company"). Near-duplicate topics were listed per domain, not removed. Platform names in common speech (WhatsApp, YouTube) and state services (IRCTC, KSRTC) were kept.

### The 24 domains

The three new domains came from a comparison with the manual-recording taxonomy (`docs/taxonomy_gap_vs_manual_transcripts.md`): events, investments and tax, and personal services were among the thinnest areas (2, 4 and 4 cards whose title or setting named the topic). Home services was considered and dropped, because `home_utilities_housing` already covers painters, carpenters, AC repair and pest control.

```mermaid
xychart-beta
    title "Clips planned per domain (140 h, scen-v3)"
    x-axis ["agri", "auto", "culture", "edu", "events*", "finance", "food", "govt", "health", "housing", "insurance", "invest*", "legal", "commerce", "courier", "media", "personal*", "shopping", "family", "sports", "tech", "telecom", "travel", "work"]
    y-axis "clips" 0 --> 900
    bar [810, 774, 810, 755, 700, 810, 737, 810, 792, 737, 774, 682, 700, 810, 792, 829, 681, 810, 700, 774, 829, 645, 792, 774]
```

`*` = added 31 Oct.

| Domain | Cards | Clips | Hours |
|---|---|---|---|
| agriculture_livestock | 44 | 765 | 6.17 |
| automotive | 42 | 730 | 5.90 |
| culture_religion_festivals | 44 | 765 | 6.18 |
| education | 41 | 713 | 5.76 |
| events_entertainment (new) | 38 | 661 | 5.34 |
| financial_services | 44 | 765 | 6.19 |
| food_dining | 40 | 696 | 5.63 |
| government_services | 44 | 765 | 6.19 |
| healthcare | 43 | 748 | 6.06 |
| home_utilities_housing | 40 | 696 | 5.62 |
| insurance_claims | 42 | 730 | 5.91 |
| investments_tax (new) | 37 | 644 | 5.23 |
| legal_documents | 38 | 661 | 5.36 |
| local_commerce_trade | 44 | 765 | 6.19 |
| logistics_courier | 43 | 748 | 6.06 |
| media_news_information | 45 | 783 | 6.33 |
| personal_services (new) | 37 | 644 | 5.21 |
| shopping_delivery | 44 | 765 | 6.19 |
| social_family | 38 | 661 | 5.34 |
| sports_hobbies | 42 | 730 | 5.90 |
| technology_internet | 45 | 783 | 6.34 |
| telecom | 35 | 609 | 4.93 |
| travel_transport | 43 | 748 | 6.05 |
| workplace_scheduling | 42 | 730 | 5.91 |
| **Total** | **995** | **17,305** | **139.96** |

**How hours are split.** Each domain's share is its card count divided by 995 (`config/domains.yaml`, `domains-v3-2026-10-31-scenario-weighted`), so every card is re-told about the same number of times (18 or 19). [decided 31 Oct, stated on shared-docs PR #19]

### Card warnings that remain

The bank checker reports warnings, not errors: cards with fewer than 6 entities (76 of the 112 new cards list 5; the old bank has the same warning), entity descriptions that name a weekday (10 new cards), stories slightly over 120 words, and cards with only 3 people. None blocks planning.

---

## 5. People, roles, gender and age

Every person on a card has a role (`farmer`, `bank_officer`, `mother`). Code tags each role's gender and age range from its words (`data/resources/people_gender.yaml`, `people_gender_overrides.yaml`, `people_age.yaml`; `src/sdg/people.py`).

| Measure (scen-v3) | Value |
|---|---|
| People on cards | 4,576 (female 558, male 746, neutral 3,272) [measured] |
| Minors | never speak [decided] |
| Unvoiceable gender and age cells | 9 across 5 cards [measured] |
| Cards where one gender has no fitting role | `social_family-016`, `social_family-045` |
| Slots with no role that fits their gender and age | **0 of 17,305** [measured, plan check 12] |

The speaker is always a role on the card that fits the slot's gender and age band. When the deal would give a slot a gender or age no role can voice, the planner swaps that axis with another slot of the same card (`_repair_joint`), so domain totals stay exact. The listener is another person on the card; their gender comes from the tags, or is chosen when neutral, or is "a group" for crowd listeners.

---

## 6. Planner: sizing and every quota axis

**Sizing.** Hours to slots: `hours_total` (140) is turned into a number of slots from the duration bands' mean targets (29.1 s mean, so 17,305 slots, 139.96 h). Slots are split over domains by share, then over cards as evenly as possible (cap `max_scripts_per_scenario: 25`; actual 18 to 19). [measured]

**Dealing.** Every axis is dealt as an exact deck per domain (largest-remainder rounding), then crossed onto slots, so the realised counts match the shares to within one slot per domain and axis (plan check 5: largest gap 0.60 slots). The same config and bank always give the same plan (seeded).

### Duration bands

| Band | Seconds | Share | Clips | Mean target | Entities per clip | Disfluencies per clip | Allowed disfluency types |
|---|---|---|---|---|---|---|---|
| d05_10 | 5 to 10 | 5% | 871 | 7.5 s | 1 to 2 | 1 | filled pause, discourse filler |
| d10_20 | 10 to 20 | 25% | 4,326 | 15.0 s | 2 to 3 | 1 to 2 | + repetition, false start |
| d20_40 | 20 to 40 | 45% | 7,786 | 30.0 s | 3 to 5 | 2 to 3 | same as d10_20 |
| d40_60 | 40 to 60 (targets stop at 52) | 25% | 4,322 | 46.0 s | 5 to 8 | 2 to 4 | + prolongation, part-word stutter |

The word target is `target_s × 2.1` words per second (Gemini 3.8 Flash-Lite TTS measured 2.06 on 18 clips; the earlier 2.72 came from read Hindi). The gate allows −25% / +10%, never tighter than ±4 words; the prompt asks for 5% under the target.

```mermaid
pie showData
    title Clips by duration band
    "5-10 s" : 1831
    "10-20 s" : 4586
    "20-40 s" : 8246
    "40-60 s" : 3664
```

### Speaker axes

| Axis | Shares (config) | Realised clips |
|---|---|---|
| Gender | female 0.50, male 0.50 | 9,167 / 9,160 |
| Age band | 18–30 0.35, 31–50 0.40, 51+ 0.25 | 6,417 / 7,335 / 4,575 |
| Register | formal 0.50, casual 0.50 | 9,167 / 9,160 |

The age axis was added on 29 Oct (personas limited to gender and age). It sets word choice and tone in the prompt (younger: more casual, more English words; older: more formal, more Hindi words); the TTS stage is meant to use it to pick voices.

### Opening mode

| Mode | Share | Clips | Instruction to the writer |
|---|---|---|---|
| straight | 0.32 | 5,863 | start on the matter, no greeting or name |
| already_talking | 0.27 | 4,951 | as if the talk is already going |
| question | 0.15 | 2,752 | open with a question about the situation |
| complaint | 0.15 | 2,750 | open on what went wrong |
| short_hello | 0.05 | 914 | a short hello, then the matter |
| announcement | 0.03 | 549 | address a group, no personal name |
| voice_note | 0.03 | 548 | speak as a voice note; only in bands of 10 s and longer |

Few announcements and voice notes because real speech has almost none (shared-docs issue 12).

### Digit style (how phone numbers, OTPs, PINs and reference numbers are read)

| Style | Example | Share | Clips |
|---|---|---|---|
| hindi_names | तीन सात दो | 0.55 | 10,085 |
| english_names | थ्री सेवन टू | 0.25 | 4,582 |
| grouped | सैंतीस उनतीस | 0.15 | 2,746 |
| english_grouped | थर्टी सेवन ट्वेंटी नाइन | 0.05 | 914 |

Real speakers read about 80% of digit strings with Hindi digit names; on 30 Oct Hindi names went from 0.60 to 0.55 and English grouped from 0 to 0.05.

### Hard part, position and pairs

See section 8 for the hard parts. Position of the hard part (soft request, recorded): early 0.34, mid 0.33, late 0.33 (realised 4,014 / 3,881 / 3,896, plus 6,536 plain clips with no position). Minimal pairs: 10% of slots are pair halves (921 pairs, 1,842 halves), differing in negation 0.34, self-correction 0.33, condition 0.33.

### Plan checks

`scripts/check_plan_exactness.py` runs 13 checks, all passing on scen-v3: plan is repeatable; size and hours match; slot ids unique; slots per card within the cap; per-domain counts near quota; per-card deviation; every target inside its band; entity range equals the band's; restricted modes only in allowed bands; pairs well formed; position only on hard-case slots; every slot has a fitting speaker role; swaps keep domain totals. `scripts/check_new_hard_parts.py` reports the hard-part counts and cards without a target type for approximate clips.

---

## 7. Entity catalog and spoken value forms

There are **18 entity (slot) types**:

| Group | Types | Who makes the spoken surface |
|---|---|---|
| List types | person_name, relation, organization, place, event, item_product, document_or_scheme, media_entity | the model picks a `catalog_id` from the menu, or creates a short fictional name |
| Value types | amount_inr, quantity_unit, percentage, count_or_ordinal, date, time | the model writes the spoken words (`created_surface`) and an English gloss; code reads them back |
| Coded values | phone_number, reference_id, otp_code, pin_code | the model writes the digits in the slot's digit style; code reads them back and canonicalises the spelling |

### Catalog pools (`data/resources/`, all `*-v1-draft-2026-10-31`)

| Pool | Entries |
|---|---|
| Full names (gender, region) | 226 |
| Places (city, district, village, state, generic) | 243 |
| Organisations (fictional) | 163 |
| Items and products (incl. medicines) | 148 |
| Events (incl. diseases) | 103 |
| Documents and schemes | 103 |
| Media (fictional) | 41 |
| Relations | 52 |
| Quantity units (each with Hindi and English spoken forms) | 76 |
| English-origin words with one Devanagari spelling (`loanwords.yaml`) | 167 |
| Editing terms for self-corrections | 7 |

On 31 Oct, 402 values were added (names, places, organisations, items, events, documents, media, English words), each checked to share nothing with the manual-recording lexicons or the entity surfaces used in the 2,942 manual transcripts (`scripts/check_values_distinct_from_manual.py`; 240 older catalog values are shared, none of the new ones). Two "fictional" media titles that turned out to be real programme names were removed. The lists are drafts; no native speaker has reviewed them.

### Spoken number rules the code enforces

- Numbers are words, never digits. Amounts always carry रुपये inside the entity.
- Indian scales: हज़ार, लाख, करोड़. The reader parses up to ₹100 crore (`MAX_AMOUNT`); for example दो करोड़ रुपये, सवा करोड़ रुपये, बारह लाख पचास हज़ार रुपये all read correctly [measured].
- Colloquial forms: डेढ़, ढाई, सवा, साढ़े, पौने; सौ-based amounts such as नवासी सौ.
- Dates: a day and a month, or आज, कल, परसों. Because कल and परसों mean both past and future, the value records the direction and the writer must use the matching tense.
- Times: a clock time with बजे, in two styles (सवा, साढ़े, पौने forms 0.75; बजकर N मिनट 0.25).
- Quantities: one number and one unit from a fixed list (किलो, ग्राम, क्विंटल, टन, लीटर, किलोमीटर, मीटर, एकड़, बीघा, वर्ग फ़ुट, जीबी, एमबीपीएस, मिनट, घंटे, दिन, महीने, डेसिबल, दर्जन, यूनिट).
- References: 6, 10 or 12 digits, or 2 to 4 for a plot or khasra number. Aadhaar-like numbers are made to fail the Verhoeff check, so none can equal a real identifier.
- The prompt (v2) adds: values must fit what they are for (a vegetable bill is not lakhs, a monthly wage is not lakhs, a house or loan can be lakhs or crores), and large amounts must use हज़ार, लाख, करोड़, never मिलियन.

### Spoken numbers and units (1 Nov 2026)

The created-value reader (`src/sdg/spoken_numbers.py`, used by `entities.py` and the runner) reads, in Devanagari:
- **Hindi and English number words, also mixed:** पाँच हज़ार रुपये, फाइव थाउज़ेंड रुपीज़, टू हज़ार पाँच सौ; the Indian scale (हज़ार/थाउज़ेंड, लाख, करोड़).
- **Fractions and decimals:** डेढ़, ढाई, सवा, साढ़े, पौने, पाव, आधा; दो दशमलव पाँच, सेवन पॉइंट फाइव.
- **Ordinals:** पहला/पहली, तीसरी, पंद्रहवीं, फर्स्ट, थर्ड, ट्वेंटी फर्स्ट (count_or_ordinal records `form: ordinal`).
- **Dates:** day + month in either order, Hindi or English month names, optional year (फिफ्टीन्थ ऑगस्ट, ऑगस्ट फिफ्टीन, टेन्थ जनवरी ट्वेंटी ट्वेंटी सिक्स), N तारीख, इस/अगले/पिछले महीने की N तारीख, weekdays in Hindi or English (अगले शुक्रवार, नेक्स्ट मंडे), आज/कल/परसों, टुडे/टुमॉरो.
- **Times:** बजे, सवा/साढ़े/पौने, डेढ़/ढाई बजे, बजकर N मिनट, and English clock times (टेन थर्टी, सेवन फिफ्टीन पी एम, नाइन ओ क्लॉक).
- **76 units** with Hindi and English forms: weight (kg, gram, mg, tola, quintal, tonne), volume (litre, ml), length (km, metre, cm, mm, inch, foot, yard), area (acre, bigha, hectare, sq ft, sq yard, sq m, kanal, marla, biswa, katha, dhur, guntha, cent, ground, decimal), data (GB, MB, TB, Mbps, mAh), power (unit, watt, kW, volt, ampere, HP), temperature (degree), speed (km/h), engine (cc), time (second, minute, hour, day, week, month, year), packs (dozen, packet, bottle, sack, crate, box, carton, strip, tablet, piece, pair, bundle, trolley, cylinder, plate, ticket, dose, spoon, glass), sound (decibel), foreign currency (dollar, dirham, riyal, euro, pound). Land sizes vary by state; only the spoken unit and a plausible count are used.

**Number language per clip.** The 30% of clips with English digit reading (english_names, english_grouped) say their amounts, quantities, percentages, counts, dates and times in English words; the rest in Hindi. The prompt (v3) lists the allowed forms and all 76 units.

**Proof of use.** `tests/test_entities_in_pipeline.py` sends 22 new forms through the runner's real plan check, places each in a transcript, runs the real gates and views, and checks the canonical value in the entity span. `tests/test_spoken_numbers.py` covers 33 reader cases and 24 unit readings.

### Value forms added 31 Oct

Approximate amounts (करीब, लगभग, यही कोई), times with a relation (के बाद, से पहले, के आसपास) and month-relative dates (इस, अगले, पिछले महीने की N तारीख) were added to the catalog's own sampler at small shares (8%, 20%, 10% [proposed]). In the one-call design the model writes value surfaces itself, so in practice these forms come from the approximate-or-relative hard part (section 8) and the gates, not from the sampler.

---

## 8. Hard parts and minimal pairs

Every clip carries one hard part (or none). The planner deals the type; the context builder writes a "hard-case line" into the prompt; a gate checks the result.

| Hard part | Share (config) | Realised clips (incl. pair halves) | What the writer must do | What the gate checks |
|---|---|---|---|---|
| none | 0.34 | 6,536 | plain speech; no repair, negation or condition segment | no hard-part segment present |
| negation | 0.15 | 3,381 | one claim inside one negation segment, polarity negated (नहीं or मत inside) or affirmed (none inside) | exactly one negation segment, right polarity, negator present or absent |
| self_correction_entity | 0.15 | 3,053 | wrong value, optional editing word, right value, as one repair segment on a repairable type | one repair; wrong and right on the same slot; type repairable; values differ when read |
| condition | 0.10 | 2,424 | one if-then segment on a comparable entity; met, or not met with नहीं in the antecedent | one condition segment; target comparable; negator when not met |
| refusal_confirmation (new) | 0.10 | 1,830 | an unmistakable refusal (नहीं, मना, नहीं चाहिए, रहने दीजिए) or confirmation (हाँ, ठीक है, पक्का, बिलकुल) as the point of the clip; which one is fixed by the slot seed | the matching words are present; no hard-part segment |
| approximate_relative (new) | 0.06 | 1,103 | say one amount, time or date approximately or relative to now: करीब / लगभग / यही कोई right before an amount, के बाद / से पहले / के आसपास / तक right after a time, or a date as आज, कल, परसों | the word sits next to the value; no hard-part segment |
| minimal_pair_half | 0.10 | 1,842 halves | see below | both halves kept or both dropped |

The two new hard parts were added on 31 Oct to cover gaps found against the manual taxonomy; their shares were taken from `none` (0.50 to 0.34) [proposed]. **Neither has run on a model yet.** Ten approximate slots sit on cards with no amount, time or date entity, so the writer has no target there; the planner warns about them.

**Minimal pairs.** Two clips over the same card, same entities and values, same speaker profile, mode, band, target and digit style, differing only in the hard part: negation (denied against affirmed), condition (met against not met), or self-correction (with against without). The first half is written normally; the second half receives the first half's entities and text and is told to change only what its hard-case line asks. If either half fails, both are dropped.

```mermaid
pie showData
    title Clips by hard part (incl. pair halves)
    "none" : 6536
    "negation" : 3381
    "self-correction" : 3053
    "condition" : 2424
    "refusal or confirmation" : 1830
    "approximate or relative" : 1103
```

---

## 9. The writer call

| Setting | Value | Why |
|---|---|---|
| Model | `meta/muse-spark-1.3-contributor` via OpenRouter (`OPENROUTER_API_KEY`; `SDG_TEXT_MODEL` can change it; a local vLLM server via `SDG_LLM_BASE_URL` is supported) | the model the project uses for text; local model support for cost |
| Temperature | 0.8 | sweep of 0.9 to 0.2 on 33 slots: 0.8 and 0.5 both kept 33/33; the higher chosen for variety across many retellings per story |
| Max output tokens | 16,384 | the model reasons before it answers (about 6,650 reasoning tokens per call measured); an 8,000 limit cut answers off in the earlier TTS pilot |
| Calls per clip | 1, up to 3 with reattempts | `validation.max_attempts: 3` |
| Workers | `--workers` (default 6) cards in parallel; clips of one card run in order | a card's clips see summaries of the earlier ones |

### Prompt size and caching (1 Nov 2026, prompt v4)

- **Cached part first:** every rule, the units, the JSON shape and the English spellings sit before the cache marker and are identical in every call (≈8,100 characters).
- **Small per-clip part:** scenario, people, numbered entities, a **sampled menu** of 10 catalog entries per list type on the card (short ids C1, C2 …, chosen by the slot's seed, names balanced female/male; mapped back in the plan check), and the clip details (≈2,600–3,300 characters).
- **Effect:** whole prompt ≈38,300 → ≈11,000 characters (−71%); the non-cacheable part ≈22,000 → ≈3,000 (−86%). The rotating menu also spreads usage across the whole catalog instead of the first entries. A retry of the same slot sees the same menu, so its prompt prefix stays the same.

### Prompt structure (`writer_single_v5.md`)

The prompt has a stable part (identical for every call, so the provider can cache it) and a per-clip part after a cache marker.

**Stable part:**
1. Task: one spoken Hindi or Hinglish monologue as a structured, annotated script; return a short plan first, then the sentences.
2. Level-1 rules: Devanagari only, English words transliterated, numbers as words, no digits, no English comma, every sentence ends with । or ?; one address style (आप with polite verbs); verbs match the speaker's gender.
3. Language: standard Hindi or Hinglish only; no dialect and no regional words; accent is not written; age sets word choice and tone.
4. **Story (v2):** a real, specific moment, not a generic call; a concrete goal; no self-introduction unless needed; no stock filler; entities that belong to the story; no repeating situations, goals, openings or five-word phrases from earlier clips of the card.
5. **Believable values (v2):** values fit their purpose; हज़ार, लाख, करोड़, never मिलियन; wrong and right values of similar size in a self-correction.
6. **Easy to say (v2):** sentences mostly 6 to 18 words, everyday vocabulary, at most eight number words in a row outside dictated codes, no word three times in a row; Hinglish where natural, one spelling per English word.
7. Relative dates and tense.
8. Choosing entities: by card number, one value per plan entity, `value_label` when a description names several values, `person_gender` for names, `catalog_id` for list types or a created fictional name, `created_surface` and an English gloss for values; rules for each value type and digit style.
9. Hard limits checked by code (entity count, full slot-id names, value-label wording, plain counts and dates, digit style).
10. Slot ids (`amount_inr_2` = the second amount).
11. The JSON shape with a worked example, segment kinds (text, entity, disfluency, pause, delivery, repair, negation, condition), and the rules for each hard-part segment.
12. Delivery tags (Gemini 3.8 Flash-Lite TTS angle-bracket tags only: `<sigh>`, `<breath>`, `<laugh>`, `<chuckle>`, `<gasp>`, `<throat-clearing>`, `<tsk>`, `<short pause>`, `<long pause>`; never square brackets, never `<uhm>`, never an English style word).

**Per-clip part:** the card's story, people and numbered entities (with a note when the catalog cannot make one), the catalog menu trimmed to the card's entity types, speaker role and listener (with gender), mode and its instruction, speaker gender, age and register, word target, entity count range, digit style and its rule, the hard-case line, the requested position, the delivery-tag budget (about one per 25 words, with a band of three), the disfluency budget and allowed types, earlier clips of the same card, the reasons a previous attempt failed (on a reattempt), and the preferred English spellings.

---

## 10. Gates, repairs and retries

### Plan check (before the transcript is read)
Entity references exist on the card; the number of distinct entities is inside the slot's range; every value builds from the catalog (list ids exist, created values parse as the right type); the hard-part target type is present and fits (repairable for self-correction, comparable for condition, amount/time/date for approximate).

### Repairs applied silently, each logged
Empty text segments dropped; a negation written with a flat `t` wrapped into segments; a shortened slot id (`count_1`) expanded when exactly one known id fits; coded values respelled to the canonical form (nukta and a list of number-word variants the reader rejects, such as उन्तीस → उनतीस).

### Blocking gates (`bplus_checks.run_checks`)

| Gate | Fails when |
|---|---|
| slot_references | an entity segment names a slot that does not exist |
| entity_presence | a required entity surface does not appear exactly |
| word_count | the spoken word count is outside ±25% of the target |
| level1_format | a digit, Latin letter or Devanagari digit; ASCII punctuation; a sentence not ending in । or ? |
| entity_tagging | an entity is in the text but not tagged as an entity segment |
| disfluency_budget | too few or too many disfluencies, or a type the band does not allow |
| delivery_tags | too few or too many delivery tags, or a forbidden tag (`[uhm]`, `<uhm>`, square-bracket forms) |
| hard_case | the hard-part check for the slot's type fails (section 8) |
| opening (runner) | the first three words already start 15 accepted clips of this run |

**Similarity gate (blocking, 1 Nov 2026).** Granite embeds each transcript's entity-masked text (`views.sim_text`). It is rejected and retried when an accepted transcript of the same domain in the same run has cosine ≥ 0.93 **and** shares at least one 4-word run of real words with it (runs touching an entity mask do not count). The retry is shown the too-close transcript. Minimal-pair halves are exempt from each other. Rule source: `docs/research/single_model/tuning_reasoning/similarity.md` (precision 0.80 against 0.38 for cosine alone on a 41-pair labelled sample; replay rejection 23% against 63%); config `similarity.mode: enforce`, `threshold_script: 0.93`, `min_shared_4grams: 1`, code `scripts/single_model/similarity_record.py`.

### Flags (recorded, never reject; precision unknown)
Tag syntax outside the official list; gender agreement (a female speaker with a masculine first-person verb or the reverse); address style (आप with a तुम verb); unintended adjacent repeats.

### Retry policy
A failed attempt is retried with every failed check and the previous reply in the prompt, at most 2 times. The third failure goes to `rejects.jsonl` with its reasons. If one half of a minimal pair fails, the other half is dropped too.

---

## 11. Output: what one accepted transcript contains

Each line of `runs/<run>/handoff.jsonl`:

| Field | Content |
|---|---|
| `script_id`, `domain`, `scenario_id`, `scenario_set_version`, `variant_group_id` | identity; pairs share a `variant_group_id` |
| `slot` | the full slot plan (profile, mode, band, target, hard part, digit style, position, pair) |
| `spec` | word target and the entity slots with type, surface and canonical value |
| `script` | the tagged transcript: sentences of segments |
| `views.verbatim_l1` | the transcript as spoken, without delivery tags |
| `views.clean_for_mt` | the clean text for translation |
| `views.tts_input` / `tts_spoken` | the speech input with delivery tags (`<sigh>`, `<short pause>` …) |
| `views.entity_spans` | character offsets of each entity with its canonical value |
| `views.sentence_ends`, `views.sim_text` | sentence boundaries; entity-masked text for similarity |
| `provenance` | writer model, temperature, prompt template hash, attempt, config version and fingerprint, single_call |
| `ps_record_stub` | the record skeleton later stages fill (audio, duration, timestamps, translation) |
| `checks`, `decision` | every gate result and the accept decision |
| `similarity` | Granite model, `record_only`, `max_cos`, `nearest`, `compared_with` |

Also written: `attempts.jsonl` (every call: reply, issues, latency, token usage, repairs, flags), `rejects.jsonl`, `slots.jsonl`, `run_settings.json` (identity for resume) and `run_report.json` (planned, accepted, rejected, wall time). Run folders stay out of Git; data is shared on Hugging Face.

---

## 12. Running it

Full steps: `RUN_TRANSCRIPTS.md`.

```bash
pip install -e ".[dev]" && python -m pytest -q          # 495 pass, no network
python scripts/check_plan_exactness.py                  # 13 of 13
export OPENROUTER_API_KEY=...                           # shell only, never in a file
# pilot, about 185 clips, about ₹100
python scripts/single_model/bplus_run.py --config-dir config --run-dir runs/pilot --limit 10 --workers 6 --trim-menu
# full run, split by domain between two people (each with their own run folder)
python scripts/single_model/bplus_run.py --config-dir config --run-dir runs/full_<name> --scenarios "<ids>" --workers 6 --trim-menu
# after a crash or a stop: the same command with --resume
```

| Option | Meaning |
|---|---|
| `--limit N` | only the first N cards (pilot) |
| `--scenarios a,b,…` / `--only slot,…` | run only these cards / slots of the full plan; the plan itself is always the full one, so two people's runs never overlap |
| `--resume` | continue a run; refuses if the config fingerprint, prompt hash, bank fingerprint, resource fingerprint or selection changed, and names what changed; finished cards are skipped (rejected slots are not retried) |
| `--opening-cap N` | repeated-opening cap per run (default 15, 0 = off) |
| `--max-reattempts`, `--temperature` | override the config (for experiments only) |
| `--observe` | gate audit: keep every parsed transcript and record what the gates would have said |

**Pilot exit rule [proposed]:** continue to the full run only if at least 85% of planned clips are accepted and a read of about 20 transcripts (including both new hard parts) shows no systematic defect.

---

## 13. Cost and budget

| Basis | Figure |
|---|---|
| Manual-recording run, same model, single call | $8.44 for 2,942 transcripts = $0.0029 per accepted clip, $0.28 per hour, 2.06 calls per accepted clip, 71.7% of prompt tokens cached [measured] |
| Single-model bake-off (33 slots) | $0.00199 per kept clip, 1.03 calls per kept clip [measured] |
| Old three-call pipeline (same 33 slots) | $0.00392 per kept clip [measured] |

**Transcripts for 140 h (17,305 clips) [measured rate]:** $0.00207 per accepted clip including retries (1.10 calls per clip, 3,846 clips, $7.98), so about $36 for the full plan.

---

## 14. Decisions log

| Date | Decision | Reason |
|---|---|---|
| 21–23 Oct | Frozen scenario bank, deterministic planner, typed entity catalog, code-only validation | reproducible, auditable data; numbers are produced by code, not guessed by a model |
| 24–25 Oct | Planner sizes from hours, four duration bands, exact decks per axis | hours are the deliverable; exact quotas make every axis measurable |
| 25 Oct | Digit reading and mode shares from real-speech statistics | real speakers read most digits in Hindi names and rarely make announcements or voice notes |
| 26 Oct | Gemini 3.8 Flash-Lite TTS delivery tags, angle brackets only | the TTS vendor's documented vocabulary |
| 29 Oct | Personas = gender and age band only; minors never speak; no dialect axis | keep the persona simple and verifiable; standard Hindi or Hinglish only |
| 30 Oct | Single-model arm built and tuned (T 0.8, 2 reattempts) | 49% lower text cost per kept clip, same quality in a blind read |
| 31 Oct | **One API call per clip** for production | cost and reliability; quality tie |
| 31 Oct | **140 h** (was 170), split in proportion to card counts | owner decision, shared-docs PR #19 |
| 31 Oct | Remove 41 weak cards (bank scen-v2) | code-flag score ≥ 4 |
| 31 Oct | Add values, forms and hard parts missing against the manual taxonomy, keeping values different from the manual set | coverage without overlap between the recorded and synthetic sets |
| 31 Oct | Read every card; make real media brands generic | no real firm blamed in synthetic data |
| 31 Oct | Add 3 domains, 112 hand-written cards (scen-v3) | thinnest areas against the manual taxonomy |
| 31 Oct | Prompt v2 with story, value, readability and repeat rules from the manual-recording prompt | the manual set's rules raised specificity and variety |
| 31 Oct | `--resume` and an opening cap in the runner | a 140 h run must survive a crash; repeated openings were the most common sameness in the manual set |
| 31 Oct | Consolidate everything on `main` (PR #106) and delete redundant branches | one source of truth before generation |
| 1 Nov | Similarity with Granite, **enforced**: cosine ≥ 0.93 and ≥ 1 shared 4-word run | cosine alone over-rejected (63% in a replay, precision 0.38); the combined rule reached precision 0.80 on the labelled sample |
| 1 Nov | Approximate slots on cards without an amount, time or date get an amount, time and date entity to fill | 10 slots had no target; the writer chooses a fitting value |
| 1 Nov | Catalog expanded for India: more regions and religions, the North-East and union territories, kinship terms, schemes, festivals | broader coverage of Indian names, places and life; still no overlap with the manual set |

---

## 15. Evidence behind the numbers

| Claim | Evidence |
|---|---|
| One call costs half and writes as well | 33 slots, same model: kept 33 vs 32; $0.00199 vs $0.00392 per kept clip; blind read of 65 transcripts, paired difference -0.06 on a 5-point scale (95% interval -0.31 to +0.18) (`docs/research/single_model/results.md`, `transcript_quality.md`) |
| Quality is mediocre in both arms | about a third of clips have a visible defect and about one in nine has a sentence that means nothing; no gate catches it (`transcript_quality.md`) |
| Structural gates are cheap insurance | one-hour audit, 144 slots: the seven structural gates fired 0 times in 131 kept clips (`tuning_reasoning/gate_audit.md`) |
| The model needs a large token limit | at 8,000 tokens a reasoning model returned cut-off answers (62 of 112 slots lost); about 5,400 to 6,650 reasoning tokens per call (`docs/tts_pilot.md`, `results.md`) |
| Words per second | 2.1 used for planning; 18 Gemini TTS clips measured 2.06 (`docs/report/data/gemini_wps.csv`) |
| Plan is exact and voiceable | 13 of 13 checks on scen-v3; 0 of 17,305 slots without a fitting speaker |
| Amount reader handles lakh and crore | दो करोड़, डेढ़ लाख, बारह लाख पचास हज़ार, सवा करोड़, पचहत्तर करोड़ read correctly |
| Single-call design scales | manual-recording run: 2,942 transcripts, 6,053 calls, $8.44, 41% first-try pass |

---

## 16. Known gaps and risks

1. **Generation has started; audio has not.** 31.13 h are generated (four pilot rounds and two production parts, see report/REPORT.md); real lengths are known only after TTS.
2. **Similarity gate thresholds are a hypothesis (1 Nov 2026).** The runner embeds each accepted transcript's entity-masked text with Granite (`ibm-granite/granite-embedding-97m-multilingual-r2`) and records its highest cosine to earlier accepted transcripts of the same domain in the same run (`similarity.max_cos`, `similarity.nearest`); pair partners are exempt. Nothing is rejected; the threshold is not decided. The earlier candidate 0.93 would have rejected 63% at about 24 retellings per story with precision 0.66 (`tuning_reasoning/similarity.md`), so it will be calibrated from the recorded scores after generation. Scores only compare within one run, so the full run is split by whole domains.
3. **Clips could still run long after TTS.** The plan now assumes 2.1 words per second and caps targets at 52 s; no clip of the run is predicted over 60 s at 2.06 words per second, but a slow voice or a casual style prompt can run longer. Clips are re-bucketed by measured length after TTS.
4. **Meaning is not checked by code.** About one clip in nine had a nonsense sentence in the bake-off; the 2 Nov quality check is the main safety net.
5. **Casual slots tended to read as formal Hindi** in the bake-off.
6. **No native Hindi speaker has reviewed** the catalog lists, the new cards or the prompt wording.
7. **Card warnings:** 76 new cards list 5 entities (range 6 to 10). The 10 approximate slots whose card has no amount, time or date now get an amount, a time and a date entity for the writer to fill.
8. **Not covered from the manual taxonomy:** role swap, decisive final verb, durations as a time form.
9. **Shares are proposals:** quota shares, bands, disfluency budgets and the new hard-part shares are not measured against real data (`status: illustrative` in the config).
10. **Two people running in parallel** each get their own opening cap, so the cap is per run, not global.

---

## 17. Relation to the manual-recording set

A separate set for people to read aloud was built on 30–31 Oct with the same model and the single-call design (`manual_transcripts/`, PR #105): 2,942 transcripts, about 30 h estimated, $8.44. Its taxonomy (29 domains, 12 situation types, 10 hard-part types) was compared with this pipeline (`docs/taxonomy_gap_vs_manual_transcripts.md`), which led to the new values, forms, hard parts, domains and prompt rules above. **Rule: the recorded set and the synthetic set must not overlap in values;** every value added on 31 Oct was checked against the manual lexicons and the entities used in the manual transcripts.

---

## 18. Repository map

| Path | What |
|---|---|
| `config/pipeline.yaml`, `config/domains.yaml` | all numbers above; fingerprinted (`tests/config_fingerprints.json`) |
| `config/prompts/writer_single_v5.md` | the writer prompt |
| `data/scenarios/v1`, `v2`, `v3` | frozen banks; `new_domains_src/` = sources of the 112 new cards |
| `data/resources/` | catalog (names, places, lexicon, numerics, loanwords) and people tags |
| `src/sdg/` | package: cards, config, entities (catalog and value readers), models, people, planner, plan_check, prompts, providers, storage, validation, views, tts_queue, cli |
| `scripts/single_model/bplus_run.py`, `bplus_checks.py` | the runner and the gates |
| `scripts/llm_provider.py` | the OpenRouter / local vLLM client |
| `scripts/check_plan_exactness.py`, `check_new_hard_parts.py`, `check_values_distinct_from_manual.py`, `make_bank_v2.py`, `make_bank_v3.py` | plan and data checks; bank builders |
| `tests/` | 495 tests; `tests/validation/` = described (not run) validation tests per value and decision |
| `RUN_TRANSCRIPTS.md` | how to run |
| `docs/CONSOLIDATION_2026-10-31.md` | what the 31 Oct merge brought from each branch |
| `docs/card_review_2026-10-31.csv` | the per-domain card review |
| `docs/SINGLE_MODEL_HANDOFF.md`, `docs/research/single_model/` | single-model design, tuning and evidence |
| `docs/taxonomy_gap_vs_manual_transcripts.md` | comparison with the manual taxonomy |
| `STATE.md` | running project state, evidence table (E1–E38), risks and backlog |
| `ARCHITECTURE.md` | the original full architecture (some parts describe the removed three-call design) |

### Gate review, 1 Nov 2026 (pipeline-v14): correct transcripts that the gates used to reject

Rule-based, no model (`scripts/single_model/hard_case_nlp.py`): Unicode NFC, nukta / chandrabindu / ZWJ folded, punctuation removed, word and phrase lexicons, small syntactic patterns.

| Gate | Was | Now |
|---|---|---|
| negation (negated) | नहीं / मत / न / ना anywhere | + बिना, बगैर, कभी नहीं, बिल्कुल नहीं, नो, नॉट, नेवर, न तो … न, lexical negation (मना, इनकार, नामंज़ूर, खारिज, रद्द, कैंसल, रिजेक्ट, असफल) |
| negation (affirmed) | failed on any न / ना, e.g. "है ना?", "आइए न" | न / ना at a clause end or before ? is the tag particle; only claim negators (नहीं, मत, negator न/ना, नॉट, नेवर) fail it, so "बिना दिक्कत के", "नो प्रॉब्लम" pass |
| condition not met | नहीं in the if-part only | any negation cue above, or a counterfactual (imperfective participle in both clauses, no present auxiliary: "अगर पैसे आते तो मैं रुक जाता"); common nouns ending -ता/-ते (खाते, रास्ते) excluded |
| refusal | single words | + phrases (नहीं चाहिए, रहने दीजिए, ज़रूरत नहीं, नहीं लूँगी, मंज़ूर नहीं, नॉट इंटरेस्टेड) |
| confirmation | included bare जी (passed almost any clip) | words (हाँ, ठीक, पक्का, ओके, यस, श्योर, डन, चलेगा, फ़ाइनल) and phrases (जी हाँ, ठीक है, कर दीजिए, सही है); bare जी / सही dropped |
| approximate | करीब / लगभग right before an amount; के बाद / से पहले / तक after a time | cue before (up to 3 segments back), inside or after the value: करीब, लगभग, तकरीबन, यही कोई, कोई, अराउंड, कम से कम, के आसपास, के करीब, से ज़्यादा, से कम, तक, के अंदर; on amount, time, date, quantity and count; relative dates by value or word |
| word_count | ±25% | ±25% but never tighter than ±4 words (a 15-word target allowed 11.25–18.75) |
| delivery_tags | round(w/25) to +3 | one fewer to +4 |
| disfluency_budget | over max fails | one over is a flag, not a retry |
| entity_presence | exact surface | रुपए and रुपये fold together (both standard) |
| level1_format / parse | , ; : quotes ( ) ! "." "\|" and a missing final । cost a retry | removed or turned into । by code and logged; digits and Latin letters still fail |
| JSON | strict | trailing commas and curly quotes repaired before parsing |
| opening cap | first three raw words | punctuation and nukta folded, leading fillers (अ, हम्म) skipped |
| English gloss | whole words only | "one and a half lakh", "two point five lakh", "fifteen hundred", "rupees only", "Rs" |

Duration bands changed the same day: 5–10 s 10% → 5%, 40–60 s 20% → 25%. The 140 h plan is now 17,085 clips (was 18,327), mean target 29.5 s, 17–18 per card; plan exactness 13 of 13.

### Hindi punctuation, 1 Nov 2026 (pipeline-v15, owner request)

The scripts and every view (`verbatim_l1`, `clean_for_mt`, `tts_spoken`) now carry Hindi punctuation, used correctly: । statement, ? question, ! exclamation, , short pause / after हाँ, जी, नहीं or an addressed name / list items, ; linked clauses, : before something dictated or listed, quotation marks for reported words, - paired words (धीरे-धीरे), — sudden break, … trailing off, ॰ abbreviation (डॉ॰). Rules in `scripts/single_model/hindi_punct.py`.

- **Fixed by code, no retry:** spacing (no space before । ? ! , ; : …), "..." → …, "." → । (॰ after an abbreviation), "|" → ।, doubled marks, a missing or trailing , ; : — at a sentence end → ।, brackets / * / _ dropped.
- **Retry:** other symbols (/ \ | * = + @ # …), unbalanced quotes, a sentence that starts with a mark or does not end with । ? ! or …; digits and Latin letters as before.
- **Not words:** marks are excluded from the word count, the similarity 4-grams, the repeat flags and the hard-case cue matching.
- Supersedes the 1 Nov "unspoken marks removed" row above.

### Word rate from Gemini clips, 1 Nov 2026 (pipeline-v16)

Measured on 18 Gemini 3.8 Flash-Lite TTS clips (6 disfluent scripts × pause handling × with/without a casual style prompt; `~/Downloads/openrouter__gemini-3.8-flash-lite`): **2.06 words/s pooled over total length** (2.18 with edge silence trimmed; 1.90 with the casual style prompt, 2.26 without; 2.23–2.64 on the one 63-word clip; voices ranged 1.2–2.9). The old 2.72 came from read Hindi and would have made a 55 s script about 73 s of audio.

- `words_per_second` 2.72 → **2.1**.
- Word tolerance: −25% / **+10%** (new `validation.word_count_tolerance_over`), so a long script cannot overshoot much.
- d40_60 `target_max_s` 55 → **52**: the longest allowed script is 52 × 2.1 × 1.10 ≈ 120 words ≈ 58 s at 2.06 w/s (≈63 s with a casual style prompt, so post-TTS duration must still be measured and re-bucketed).
- 140 h plan: **17,305 clips** (mean target 29.1 s), plan exactness 13 of 13. Caveat: 18 short clips, mostly 9–14 words; one long clip.

