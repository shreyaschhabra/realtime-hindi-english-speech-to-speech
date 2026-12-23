<!-- prompt: entities | version: entities-v2.2 | instructions for the one-time entity pass that builds scenario bank v2 -->
# Entity pass for scenario bank v2

You rewrite the **entities** of Hindi speech scenarios so that code can later pick a value that makes sense.
You do not change the story, title, setting, people or tensions. You only produce a new entity list per scenario.

Later, code will sample each value inside what you write here (for example "सात पशु", "साढ़े तीन किलो", "बारह हज़ार रुपये").
Today the descriptions are vague ("the flour, dal and ghee needed"), so the code picks nonsense ("तेरह बीघा" for a medicine dose,
"दो" with no counted thing). Your job is to make every entity precise.

## Input and output

- Input: one JSON line per scenario in the v1 domain file. Each has `scenario_id`, `scenario` (the story) and `entities`
  (a list of `{"type", "description"}`). The position of an entity in that list is its **v1 index** (0, 1, 2 …).
- Output: one JSON line per scenario, in the same order, with exactly these keys:

```json
{"scenario_id": "...", "entities": [ ... ], "entity_origin": {"e1": 0, "e2": 1, "e3": 1}, "removed": []}
```

- `entities`: the new list. Ids are `e1`, `e2`, `e3` … in order, no gaps.
- `entity_origin`: for every new entity, the v1 index it came from.
- `removed`: v1 entities that cannot become a spoken value at all: `{"v1_index": 3, "reason": "..."}`. Use this rarely.
- Every v1 index must appear in `entity_origin` (as a value) or in `removed`. None may be lost.
- JSON only. Use UTF-8 Devanagari directly (not `\u` escapes). No comments, no trailing commas.

## Rules

1. **One value per entity.** If a description names several values ("the outstanding amount, the interest and the current limit",
   "the seller's count and the farmer's count"), split it into one entity per value, each with its own short description.
2. **Description:** English, short, names exactly one value, taken from the story ("the interest on the loan"). No digits.
   Do not use "and" or commas to join two values.
3. **Right type.** If the v1 type is wrong, change it and add `"retyped_from": "<old type>"` to that entity.
   Example: "his rating" out of five stars is `count_or_ordinal` with counted noun स्टार, not `quantity_unit`.
4. **Plausible for this story.** The range is what a real person in this story would say. A tea costs tens of rupees, a tractor lakhs.
   Keep the range wide enough for variety (roughly a factor of 3 to 10 between min and max where the story allows).
5. **Counted things are counts, measured things are quantities.** Sacks, animals, tablets, people, bags, trips: `count_or_ordinal` with a
   `counted_noun`. Weight, volume, length, area, time spans in a unit from the list: `quantity_unit`.
6. **Time spans:** days, hours, minutes and months are `quantity_unit` with unit day, hour, minute or month. Years (an age, years of service) are `count_or_ordinal`, form `cardinal`, counted noun साल / साल / masculine.
7. Keep entities of every type that is in v1 (names, places, documents, dates …). Only numeric and code types need the extra fields;
   list types need only `id`, `type`, `description` (plus the optional fields below).

## Fields per type (all entities have `id`, `type`, `description`)

| type | required extra fields |
|---|---|
| `amount_inr` | `range`: `[min, max]` whole rupees, min ≥ 1; `basis`: one of `total`, `per_unit`, `per_kg`, `per_litre`, `per_quintal`, `per_hour`, `per_day`, `per_month`, `per_year`, `per_person`, `per_trip` |
| `quantity_unit` | `unit`: one key from the unit list below; `range`: `[min, max]` in that unit, min > 0. If no unit fits, use `new_unit`: `{"key": "ml", "dev": "मिलीलीटर"}` instead of `unit` (it will be reviewed) |
| `count_or_ordinal` | `form`: `cardinal`, `ordinal` or `year`. For `cardinal` and `ordinal`: `counted_noun` = `{"singular": "...", "plural": "...", "gender": "masculine" or "feminine"}` in Devanagari (e.g. बोरी / बोरियाँ / feminine; पशु / पशु / masculine; दिन / दिन / masculine; for a rank use the thing ranked, e.g. स्थान). `range`: whole numbers. For `year`: `range` of years between 1950 and 2035, no counted noun |
| `percentage` | `range`: `[min, max]` with 0 < min ≤ max ≤ 100 |
| `date` | `direction`: `past`, `future` or `either`; `kinds`: non-empty list from `dom` (the 5th), `day_month` (5 March), `full_date` (5 March 2026), `relative` (कल, परसों), `weekday` (Monday) |
| `time` | `period`: `morning`, `afternoon`, `evening`, `night` or `any` |
| `phone_number` | `format`: `phone10` |
| `otp_code` | `format`: `otp4` or `otp6` |
| `pin_code` | `format`: `pin4` (an ATM or app PIN) or `postal6` (a postal PIN code) |
| `reference_id` | `kind`: one key from the reference kinds below |
| `person_name` | optional `person_gender`: `female` or `male` when the story fixes it |
| `place` | optional `place_kind`: `city`, `district`, `state`, `village` or `generic` |
| `relation`, `organization`, `event`, `item_product`, `document_or_scheme`, `media_entity` | none |

**Unit list (`unit`):** kg किलो · gram ग्राम · quintal क्विंटल · tonne टन · litre लीटर · km किलोमीटर · metre मीटर · acre एकड़ ·
bigha बीघा · sqft वर्ग फ़ुट · gb जीबी · mbps एमबीपीएस · minute मिनट · hour घंटे · day दिन · month महीने · decibel डेसिबल ·
dozen दर्जन · unit यूनिट (electricity units).

**Reference kinds (`kind`):** vehicle (registration number) · tag12 (animal ear tag) · upi (UPI id) · aadhaar12 · apaar12 · passport ·
pan · gstin · ifsc · imei15 · fssai14 · dl (driving licence) · pnr10 (train ticket) · tracking12 (courier, AWB, consignment) ·
policy (insurance policy or claim) · cheque6 · unit_no (flat, room, shop number) · land (khasra, survey, plot) · account12 (bank or loan
account) · txn12 (transaction, UTR) · id10 (consumer, customer, member, roll, employee, meter, ration card …) · slip6 (invoice, bill,
receipt, challan, FIR, serial, certificate) · token3 (queue token) · ticket8 (complaint, application, order, booking, case number).
Lot and batch numbers are `slip6`. Email and IP addresses cannot be spoken as values: put such an entity in `removed`.

## Examples

v1 entities of a scenario:
```json
[{"type": "count_or_ordinal", "description": "how many animals each owner brings"},
 {"type": "amount_inr", "description": "the outstanding amount, the interest and the current limit"},
 {"type": "quantity_unit", "description": "the dose he named, against the dose on the voice note"},
 {"type": "quantity_unit", "description": "his rating"},
 {"type": "reference_id", "description": "the complaint number the grandson wants"},
 {"type": "date", "description": "when the camp is held"}]
```

Output:
```json
{"scenario_id": "example-001", "entities": [
 {"id": "e1", "type": "count_or_ordinal", "description": "how many animals each owner brings", "form": "cardinal",
  "counted_noun": {"singular": "पशु", "plural": "पशु", "gender": "masculine"}, "range": [1, 30]},
 {"id": "e2", "type": "amount_inr", "description": "the outstanding loan amount", "basis": "total", "range": [20000, 300000]},
 {"id": "e3", "type": "amount_inr", "description": "the interest due", "basis": "total", "range": [500, 30000]},
 {"id": "e4", "type": "amount_inr", "description": "the current credit limit", "basis": "total", "range": [50000, 500000]},
 {"id": "e5", "type": "quantity_unit", "description": "the dose he named", "new_unit": {"key": "mg", "dev": "मिलीग्राम"}, "range": [50, 1000]},
 {"id": "e6", "type": "quantity_unit", "description": "the dose on the voice note", "new_unit": {"key": "mg", "dev": "मिलीग्राम"}, "range": [50, 1000]},
 {"id": "e7", "type": "count_or_ordinal", "description": "his star rating out of five", "retyped_from": "quantity_unit", "form": "cardinal",
  "counted_noun": {"singular": "स्टार", "plural": "स्टार", "gender": "masculine"}, "range": [1, 5]},
 {"id": "e8", "type": "reference_id", "description": "the complaint number the grandson wants", "kind": "ticket8"},
 {"id": "e9", "type": "date", "description": "the day the camp is held", "direction": "future", "kinds": ["day_month", "relative", "weekday"]}],
 "entity_origin": {"e1": 0, "e2": 1, "e3": 1, "e4": 1, "e5": 2, "e6": 2, "e7": 3, "e8": 4, "e9": 5}, "removed": []}
```

## Check your work

After writing your output file, run the checker given in your task. Fix every ERROR and run it again until it reports 0 errors.
Read the WARNINGs and fix the ones that are real mistakes.
