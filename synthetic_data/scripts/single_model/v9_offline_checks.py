"""Offline checks for the v9 runner features (no network, no model). Prints numbers; exit code 1 if an assertion fails.

    PYTHONPATH=src python scripts/single_model/v9_offline_checks.py --config-dir CFG --bank data/scenarios/v6 --resources data/resources_v6 \
        [--runs D:/.../runs] [--sections prose,hardcase,values,gates,prompt] [--n 200]

prose     gender from the scenario prose: firings on neutral roles, agreement on gendered roles (precision proxy), the naive pattern for contrast
hardcase  hard-case fit over the whole plan: downgrades and widened targets (no placeholder entity)
values    code-chosen values on N random slots: amount and date surface distribution (max share), magnitude and relation violations,
          and every fact re-read by the catalog (value_from_brief) the way the plan check does
gates     replay the new gates over every accepted clip in runs/prompt_tune6, 7, 8 (handoff.jsonl)
prompt    v7 vs v8 size; v8 renders with the runner's fields; JSON example parses
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v9_features as F  # noqa: E402

from sdg.cards import ScenarioBank, ScenarioChecker  # noqa: E402
from sdg.config import ConfigManager  # noqa: E402
from sdg.entities import EntityCatalog  # noqa: E402
from sdg.models import AnnotatedTranscript, SlotType  # noqa: E402
from sdg.people import PeopleTagger  # noqa: E402

FAIL: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  PASS " if ok else "  FAIL ") + what)
    if not ok:
        FAIL.append(what)


def load(a):
    cfg = ConfigManager(Path(a.config_dir)).load()
    bank = ScenarioBank(Path(a.bank), cfg.pipeline.scenario_set_version, ScenarioChecker([d.name for d in cfg.domains.domains]))
    bank.load()
    return cfg, bank, PeopleTagger.from_directory(Path(a.resources)), EntityCatalog.from_directory(Path(a.resources))


def sec_prose(a, cfg, bank, tagger, cat):
    print("== prose gender")
    cards = tuple(bank.cards)
    vocab = F.person_vocabulary(cards, tagger)
    fires, agree, disagree = [], 0, []
    naive = 0
    for c in cards:
        for t in tagger.tag(c):
            g = F.prose_gender(c, t.role, vocab)
            if t.gender.value == "neutral":
                if g:
                    fires.append((c.scenario_id, t.role, g[0], g[2], g[1]))
                ph = t.role.replace("_", " ")
                if any(re.search(r"\b(he|she)\b", m.group(1)) for m in re.finditer(r"\b" + re.escape(ph) + r"\b([^.]{0,60})", c.scenario.lower())):
                    naive += 1
            elif g:
                if g[0] == t.gender.value:
                    agree += 1
                else:
                    disagree.append((c.scenario_id, t.role, t.gender.value, g))
    print(f"  naive pattern (neutral role phrase then he/she within 60 chars of the same sentence): {naive} roles")
    print(f"  v9 rule fires on {len(fires)} neutral roles in {len({f[0] for f in fires})} cards; on gendered roles: agree {agree}, disagree {len(disagree)}")
    for x in disagree:
        print("   DISAGREE", x)
    rng = random.Random(25)
    for f in rng.sample(fires, min(25, len(fires))):
        print(f"   {f[0]} {f[1]} -> {f[2]} [{f[3]}] {f[4][:180]}")
    check(not disagree, "prose rule never contradicts a role-word or override gender on the bank's gendered roles")
    over = tagger._overrides.overrides  # noqa: SLF001
    locked = [f for f in fires if f[1] in over.get(f[0], {})]
    check(not locked, "prose rule never fires on an overridden role (only neutral, non-overridden roles are read)")


def plans_for(cfg, bank, tagger):
    from sdg.planner import Planner
    return Planner(cfg, tagger).plan(tuple(bank.cards), bank_counts=bank.manifest().domain_counts)


def sec_hardcase(a, cfg, bank, tagger, cat, plans):
    print("== hard-case fit (whole plan)")
    by = {c.scenario_id: c for c in bank.cards}
    moved, widened, kept_pairs = collections.Counter(), 0, 0
    for p in plans:
        c = by[p.scenario_id]
        types = {e.type for e in c.entities if getattr(cat.supports(e.type, e.description), "supported", True)}
        new, note = F.fit_hard_case(c, p, types)
        if new.hard_case_type != p.hard_case_type:
            moved[f"{p.hard_case_type.value}->{new.hard_case_type.value}"] += 1
        elif note and "widened" in note:
            widened += 1
        elif note:
            kept_pairs += 1
    approx = sum(p.hard_case_type.value == "approximate_relative" for p in plans)
    cond = sum(p.hard_case_type.value == "condition" for p in plans)
    print(f"  {len(plans)} slots; approximate_relative {approx}, condition {cond}")
    print(f"  moved: {dict(moved)}; approximate target widened to count/quantity: {widened}; pair halves kept although unfit: {kept_pairs}")
    old_inject = sum(1 for p in plans if p.hard_case_type.value == "approximate_relative"
                     and not ({e.type for e in by[p.scenario_id].entities} & F.APPROXIMATE_SLOT_TYPES))
    print(f"  slots that got the 3 placeholder entities before v9: {old_inject}")


def sec_values(a, cfg, bank, tagger, cat, plans):
    print(f"== code-chosen values on {a.n} random slots")
    by = {c.scenario_id: c for c in bank.cards}
    pick = F.ValuePicker(cat)
    rng = random.Random(9)
    sample = rng.sample([p for p in plans if p.pair_half != "b"], a.n)
    amounts, dates, kinds = collections.Counter(), collections.Counter(), collections.Counter()
    all_amounts = collections.Counter()
    viol, rel_viol, unread, n_facts, n_amount_mag, n_amount_rel = [], [], [], 0, 0, 0
    for p in sample:
        c = by[p.scenario_id]
        types = {e.type for e in c.entities if getattr(cat.supports(e.type, e.description), "supported", True)}
        p, _ = F.fit_hard_case(c, p, types)
        world = pick.world(c, p)
        facts = pick.pick(c, p)
        n_facts += len(facts["rows"])
        for ent in facts["entities"]:
            try:
                cat.value_from_brief(ent, p.digit_style)
            except Exception as exc:  # noqa: BLE001
                unread.append((p.slot_id, ent.created_surface, str(exc)[:80]))
        for r in facts["rows"]:
            kinds[r["slot_id"].rsplit("_", 1)[0]] += 1
            if r["slot_id"].startswith("amount_inr"):
                amounts[r["say"]] += 1
            if r["slot_id"].startswith("date"):
                dates[r["say"]] += 1
        prev = None
        for i, e in enumerate(c.entities):  # every drawn amount (whole card world), magnitude and relation
            if i not in world or e.type is not SlotType.AMOUNT_INR:
                continue
            n = int(world[i][1].split()[0])
            all_amounts[n] += 1
            mag, rel = F.magnitude_range(e.description), F.relation(e.description)
            if mag:
                n_amount_mag += 1
                if not mag[0] <= n <= mag[1]:
                    viol.append((p.slot_id, e.description, n, mag))
            elif rel and prev:
                n_amount_rel += 1
                ratio = n / prev
                if not rel[0] * 0.95 <= ratio <= rel[1] * 1.05:
                    rel_viol.append((p.slot_id, e.description, prev, n))
            prev = n
    tot_a, tot_d = sum(amounts.values()), sum(dates.values())
    print(f"  facts given: {n_facts} ({dict(kinds)})")
    print(f"  amount facts {tot_a}, distinct surfaces {len(amounts)}, top 5: {amounts.most_common(5)}")
    print(f"  date facts {tot_d}, distinct surfaces {len(dates)}, top 6: {dates.most_common(6)}")
    ma = amounts.most_common(1)[0][1] / tot_a if tot_a else 0
    md = dates.most_common(1)[0][1] / tot_d if tot_d else 0
    print(f"  max share: amount {ma:.1%}, date {md:.1%}")
    print(f"  five thousand (5000) among all drawn amounts: {all_amounts[5000]} of {sum(all_amounts.values())}")
    print(f"  amounts with a magnitude phrase: {n_amount_mag}, outside it: {len(viol)}; with a relation only: {n_amount_rel}, outside it: {len(rel_viol)}")
    for v in viol[:5] + rel_viol[:5]:
        print("   VIOLATION", v)
    for u in unread[:5]:
        print("   UNREADABLE", u)
    check(ma <= 0.03, "no amount surface over 3% of amount facts")
    check(md <= 0.03, "no date surface over 3% of date facts")
    check(not viol, "no amount outside its magnitude phrase")
    check(not rel_viol, "no amount outside its relation to the earlier amount")
    check(not unread, "every fact is read back by the catalog (value_from_brief)")


def runs_rows(root: Path):
    rows = []
    for f in sorted(root.glob("prompt_tune[678]/*/text/handoff.jsonl")):
        ctx = {}
        vc = f.with_name("viewer_context.jsonl")
        if vc.exists():
            for line in vc.read_text(encoding="utf-8").splitlines():
                c = json.loads(line)
                ctx[c["id"]] = c["ctx"].get("prompt", "")
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            m = re.search(r"\nClip: (\S+) to (\S+) \((a woman|a man|a group)\)", ctx.get(r["script_id"], ""))
            r["_lg"] = {"a woman": "female", "a man": "male", "a group": "group"}[m.group(3)] if m else None
            r["_run"] = f"{f.parts[-4]}/{f.parts[-3]}"
            rows.append(r)
    return rows


def sec_gates(a, cfg, bank, tagger, cat):
    import bplus_checks as B  # noqa: F401 - widens the delivery tags the schema accepts
    print("== gate replay over accepted clips")
    rows = runs_rows(Path(a.runs))
    muse = [r for r in rows if "muse" in r["_run"]]
    print(f"  {len(rows)} accepted clips ({len(muse)} muse: v5/v6/v7/v8); by run {dict(collections.Counter(r['_run'] for r in rows))}")
    gates = {
        "pronoun_split": lambda r, t: F.pronoun_split_issues(r["views"]["verbatim_l1"]),
        "address_style": lambda r, t: F.address_issues(r["views"]["verbatim_l1"]),
        "listener_gender": lambda r, t: F.listener_gender_issues(r["views"]["verbatim_l1"], r["_lg"]),
        "condition_on_code": lambda r, t: [x for seg in t.iter_segments() if getattr(seg, "kind", "") == "condition"
                                           for x in F.condition_target_issue(next((SlotType(s["value"]["type"]) for s in r["spec"]["slots"]
                                                                                   if s["slot_id"] == seg.target_slot_id), None))],
    }
    old_addr = re.compile(r"\bआप\b[^।?]{0,40}\b(रहो|करो|जाओ|बोलो|देखो|आओ|सुनो|कहो)\b")
    print(f"  old address_style flag pattern matches: {sum(bool(old_addr.search(r['views']['verbatim_l1'])) for r in rows)} of {len(rows)}")
    for name, fn in gates.items():
        hits = []
        for r in rows:
            t = AnnotatedTranscript.model_validate(r["script"])
            out = fn(r, t)
            if out:
                hits.append((r, out))
        hm = [h for h in hits if "muse" in h[0]["_run"]]
        print(f"  {name}: rejects {len(hits)}/{len(rows)} ({len(hits) / len(rows):.1%}); muse {len(hm)}/{len(muse)}")
        for r, out in hits[:5]:
            v = r["views"]["verbatim_l1"]
            print(f"     {r['_run']} {r['script_id']} (listener {r['_lg']}): {out[0][:90]}")
            print(f"        {v[:220]}")
        check(len(hits) / len(rows) <= 0.15, f"{name} rejects at most 15% of accepted clips")
    mm = sum("मैं मैं" in r["views"]["verbatim_l1"] for r in rows)
    print(f"  clips containing 'मैं मैं': {mm}/{len(rows)}; in muse_v8: {sum('मैं मैं' in r['views']['verbatim_l1'] for r in rows if r['_run'].endswith('muse_v8'))}"
          f"/{sum(r['_run'].endswith('muse_v8') for r in rows)}")


def sec_prompt(a, cfg, bank, tagger, cat):
    print("== prompt v8")
    d = Path(a.config_dir) / "prompts"
    v7, v8 = (d / "writer_single_v7.md").read_text(encoding="utf-8"), (d / "writer_single_v8.md").read_text(encoding="utf-8")
    print(f"  characters: v7 {len(v7)}, v8 {len(v8)} ({(len(v8) - len(v7)) / len(v7):+.1%})")
    check(len(v8) <= len(v7) * 1.05, "v8 is at most 5% longer than v7")
    ph7, ph8 = set(re.findall(r"\$\{(\w+)\}", v7)), set(re.findall(r"\$\{(\w+)\}", v8))
    print(f"  placeholders dropped: {sorted(ph7 - ph8)}; added: {sorted(ph8 - ph7)}")
    check(ph7 - ph8 <= {"catalog"}, "v8 keeps every v7 placeholder except the menu (now ${catalog_block})")
    m = re.search(r"Return only JSON:\n(\{.*\})\n", v8)
    ok = False
    if m:
        try:
            ex = json.loads(m.group(1))
            AnnotatedTranscript.model_validate({k: v for k, v in ex.items() if k != "plan"})
            ok = True
        except Exception as exc:  # noqa: BLE001
            print("   example error", exc)
    check(ok, "the v8 JSON example parses and its sentences pass the transcript schema")
    check("(मैं मैं)" not in v8 and "include one of them" not in v8, "v8 has no '(मैं मैं)' example and no 'include one of them'")
    check("Menu (id | words)" not in v8, "v8 has no fixed menu text")
    check(v8.count("@@CACHE@@") == 1, "v8 keeps one @@CACHE@@ marker")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", required=True)
    ap.add_argument("--bank", default="data/scenarios/v6")
    ap.add_argument("--resources", default="data/resources_v6")
    ap.add_argument("--runs", default="D:/INTERIITTECHMEET15/sarvam1/full_markup_think/full_markup_think/runs")
    ap.add_argument("--sections", default="prose,hardcase,values,gates,prompt")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    cfg, bank, tagger, cat = load(a)
    want = set(a.sections.split(","))
    if "prose" in want:
        sec_prose(a, cfg, bank, tagger, cat)
    plans = plans_for(cfg, bank, tagger) if want & {"hardcase", "values"} else None
    if "hardcase" in want:
        sec_hardcase(a, cfg, bank, tagger, cat, plans)
    if "values" in want:
        sec_values(a, cfg, bank, tagger, cat, plans)
    if "gates" in want:
        sec_gates(a, cfg, bank, tagger, cat)
    if "prompt" in want:
        sec_prompt(a, cfg, bank, tagger, cat)
    print(f"\n{len(FAIL)} failed checks" + (": " + "; ".join(FAIL) if FAIL else ""))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
