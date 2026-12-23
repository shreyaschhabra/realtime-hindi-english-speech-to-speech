"""End to end, offline: the new entity forms (1 Nov 2026) go through the real runner path and come out as tagged, valued entities.

For each case a plan entity is built the way the writer model returns it (a catalog id, or a created surface and English gloss), the runner's
real plan check builds the slots, the slot surface is placed in a transcript as an entity segment, and the real gates and views run on it.
The test checks the canonical value, that the gates pass, and that the entity span in the hand-off views carries that value.
"""
from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "single_model"))
sys.path.insert(0, str(REPO / "scripts"))
import bplus_checks as B  # noqa: E402
import bplus_run as R  # noqa: E402
from sdg.models import AnnotatedTranscript, DigitStyle, ScenarioCard, SlotType  # noqa: E402

STUB = '''
from sdg.models import LLMResponse
from sdg.providers import Providers
class _Stub:
    def complete(self, request):
        return LLMResponse(text="not used", model="stub")
class _Emb:
    model_name = "none"
    def embed(self, texts):
        return [[1.0] for _ in texts]
def build(config):
    return Providers(llm=_Stub(), embedder=_Emb(), summary=lambda: "")
'''

# (slot type, plan entity as the writer returns it, expected canonical value or None for a list entity, digit style)
CASES = [
    (SlotType.AMOUNT_INR, {"created_surface": "फाइव थाउज़ेंड रुपीज़", "created_value": "five thousand rupees"}, "5000", "english_names"),
    (SlotType.AMOUNT_INR, {"created_surface": "टू लाख फिफ्टी थाउज़ेंड रुपीज़", "created_value": "two lakh fifty thousand rupees"}, "250000", "english_names"),
    (SlotType.AMOUNT_INR, {"created_surface": "डेढ़ लाख रुपये", "created_value": "one lakh fifty thousand rupees"}, "150000", "hindi_names"),
    (SlotType.QUANTITY_UNIT, {"created_surface": "टू केजी", "created_value": "two kg"}, "2 kg", "english_names"),
    (SlotType.QUANTITY_UNIT, {"created_surface": "दस कनाल", "created_value": "ten kanal"}, "10 kanal", "hindi_names"),
    (SlotType.QUANTITY_UNIT, {"created_surface": "पाँच सौ दिरहम", "created_value": "five hundred dirham"}, "500 aed", "hindi_names"),
    (SlotType.QUANTITY_UNIT, {"created_surface": "बत्तीस इंच", "created_value": "thirty two inch"}, "32 inch", "hindi_names"),
    (SlotType.QUANTITY_UNIT, {"created_surface": "एक सौ दो डिग्री", "created_value": "one hundred two degree"}, "102 degree", "hindi_names"),
    (SlotType.QUANTITY_UNIT, {"created_surface": "टू पॉइंट फाइव एचपी", "created_value": "two point five hp"}, "2.5 hp", "english_names"),
    (SlotType.PERCENTAGE, {"created_surface": "सेवन पॉइंट फाइव परसेंट", "created_value": "seven point five percent"}, "7.5", "english_names"),
    (SlotType.COUNT_OR_ORDINAL, {"created_surface": "पंद्रहवीं", "created_value": "fifteenth"}, "15", "hindi_names"),
    (SlotType.COUNT_OR_ORDINAL, {"created_surface": "थर्ड", "created_value": "third"}, "3", "english_names"),
    (SlotType.DATE, {"created_surface": "फिफ्टीन्थ ऑगस्ट", "created_value": "fifteenth August"}, "--08-15", "english_names"),
    (SlotType.DATE, {"created_surface": "अगले शुक्रवार", "created_value": "next Friday"}, "next:fri", "hindi_names"),
    (SlotType.DATE, {"created_surface": "पहली तारीख", "created_value": "the first"}, "1", "hindi_names"),
    (SlotType.TIME, {"created_surface": "सेवन फिफ्टीन पी एम", "created_value": "seven fifteen pm"}, "19:15", "english_names"),
    (SlotType.TIME, {"created_surface": "दोपहर एक बजकर बीस मिनट", "created_value": "one twenty pm"}, "13:20", "hindi_names"),
    (SlotType.ORGANIZATION, {"catalog_id": "Sunrise Multispeciality Hospital"}, None, "hindi_names"),
    (SlotType.DOCUMENT_OR_SCHEME, {"catalog_id": "offer letter"}, None, "hindi_names"),
    (SlotType.EVENT, {"catalog_id": "dengue"}, None, "hindi_names"),
    (SlotType.PLACE, {"catalog_id": "metro station"}, None, "hindi_names"),
    (SlotType.PERSON_NAME, {"catalog_id": "Zothansanga Lalremsanga", "person_gender": "male"}, None, "hindi_names"),
]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    (tmp / "stub.py").write_text(STUB, encoding="utf-8")
    a = Namespace(config_dir=REPO / "config", run_dir=tmp / "run", bank=REPO / "data/scenarios/v3", resources=REPO / "data/resources",
                  provider=f"{tmp / 'stub.py'}:build", max_reattempts=None, similarity="off", temperature=None, trim_menu=True,
                  normalize=True, observe=False, opening_cap=15, resume=False, scenarios="", only="", limit=0, workers=1)
    return R.Run(a)


def _card_and_plan(run, slot_type, digit_style):
    plans = R.Planner(run.loaded, run.tagger).plan(tuple(run.bank.cards), bank_counts=run.bank.manifest().domain_counts,
                                                   only={"telecom-001"})
    plan = next(p for p in plans if p.hard_case_type.value == "none" and p.pair_differs_in is None)
    plan = plan.model_copy(update={"entity_count_range": (1, 3), "digit_style": DigitStyle(digit_style)})
    base = next(c for c in run.bank.cards if c.scenario_id == "telecom-001")
    card = ScenarioCard.model_validate({**base.model_dump(exclude_unset=True),
                                        "entities": [{"type": slot_type.value, "description": "the value in this story"}]})
    roles = run.roles(card, plan, R.Counter(), R.random.Random(0))
    return card, plan, roles


@pytest.mark.parametrize("slot_type,entity,expected,style", CASES, ids=[f"{c[0].value}:{list(c[1].values())[0]}" for c in CASES])
def test_new_entity_form_is_built_tagged_gated_and_valued(run, slot_type, entity, expected, style):
    card, plan, roles = _card_and_plan(run, slot_type, style)
    plan_json = {"goal": "asks for it", "moment": "on a call", "entities": [{"ref": "E1", "type": slot_type.value, "value_label": "the value", **entity}]}
    issues, slots, entities, brief = run.check_plan(card, plan, roles, plan_json, None)
    assert issues == [], issues
    slot = slots[0]
    if expected is not None:
        assert slot.value.value == expected
    surface = slot.value.surface
    tr = AnnotatedTranscript.model_validate({"sentences": [{"segments": [{"kind": "text", "t": "जी मैं बता रहा हूँ कि"},
                                                                         {"kind": "entity", "slot_id": slot.slot_id, "t": surface},
                                                                         {"kind": "text", "t": "है।"}]}],
                                            "speaker_gender_used": "male", "mode_used": "straight"})
    rows = [{"slot_id": slot.slot_id, "type": slot.value.type.value, "surface": surface}]
    checks = {c["name"]: c for c in B.run_checks(tr, rows, 8, 0.9, "none", None, reader=R.make_reader(run.catalog, plan.digit_style))}
    for gate in ("slot_references", "entity_presence", "entity_tagging", "level1_format", "hard_case"):
        assert checks[gate]["status"] == "pass", (gate, checks[gate])
    views = R.build_views(tr, [{**rows[0], "value": slot.value.value}], R.make_reader(run.catalog, plan.digit_style))
    span = views["entity_spans"][0]
    assert views["verbatim_l1"][span["start"]:span["end"]] == surface
    assert span["value"] == slot.value.value


def test_menu_is_a_small_seeded_sample_of_the_card_types_with_short_ids(run, monkeypatch):
    monkeypatch.setenv("SDG_NO_MENU", "0")  # v9 hides the menu by default
    card, plan, roles = _card_and_plan(run, SlotType.ORGANIZATION, "hindi_names")
    menu = run.menu_for(card, plan)
    lines = menu.splitlines()
    assert lines[0] == "organization" and len(lines) == 1 + run.MENU_PER_TYPE
    assert all(l.startswith("C") and " | " in l for l in lines[1:])
    assert run.menu_for(card, plan) == menu  # the same slot always sees the same menu (cache-friendly retries)
    other = plan.model_copy(update={"seed": plan.seed + "x", "slot_id": plan.slot_id + "x"})
    assert run.menu_for(card, other) != menu  # another slot sees other entries
    mapping = run.menu_maps[plan.slot_id]
    slot_type, roman = mapping["C3"]
    assert slot_type is SlotType.ORGANIZATION and run.catalog.lookup(SlotType.ORGANIZATION, roman)
    plan_json = {"goal": "g", "moment": "m", "entities": [{"ref": "E1", "type": "organization", "catalog_id": "C3"}]}
    issues, slots, _, _ = run.check_plan(card, plan, roles, plan_json, None)
    assert issues == [] and slots[0].value.surface == run.catalog.lookup(SlotType.ORGANIZATION, roman).dev
