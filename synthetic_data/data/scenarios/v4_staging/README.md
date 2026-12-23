# scen-v4 staging (issue #120)

Proposed entity changes to scenario cards. **Not a frozen bank, not used by any run.** `data/scenarios/v3` is untouched. Each `<domain>.jsonl` holds the full cards of that domain with only `entities` changed; `changes/<domain>.csv` lists per card what was dropped and added, `money_central` and a reason.

Pilot (5 Nov 2026): `social_family` (38 cards) and `shopping_delivery` (44 cards). The proposals were written by AI readers and have not been read by a person; spot-checked 8 cards. Rule applied: drop payment / id / code entities the story does not turn on, add 2-4 domain entities from the story's own world, existing entity types only, descriptions words-only (0 of 224 added descriptions contain a digit, weekday, month or currency).

Make them with `scripts/apply_entity_proposals.py`; measure with `scripts/report/entity_mix_sim.py --overlay data/scenarios/v4_staging --domains <d1,d2> [--policy]`.

> **Record status (7 Nov 2026).** Only this README and the two pilot domains were committed on the local branch `fix/120-continue`. The working copy on the author's machine (`~/Desktop/sdg-pr111/data/scenarios/v4_staging/`) also holds proposals and change tables for 13 domains (39 files, 1.5 MB, written 5 Nov 2026); those data files are **not committed** and have no README of their own.
