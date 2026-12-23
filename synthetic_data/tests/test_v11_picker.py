"""Unit checks for the v11 picker rules (scripts/single_model/v11_values.py and their hooks in v9_features.ValuePicker). Offline."""
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace as N

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "single_model"))
import v9_features as F  # noqa: E402
import v11_values as V  # noqa: E402


def test_no_backspace_bytes_in_patterns():
    for name in ("v9_features.py", "v11_values.py"):
        assert "\x08" not in (ROOT / "scripts" / "single_model" / name).read_text(encoding="utf-8"), name


def test_explicit_unit_word_boundaries():
    assert F.explicit_unit("the generator capacity, a few kilowatts") == "kw"
    assert F.explicit_unit("the wheat weight in quintals") == "quintal"
    assert F.explicit_unit("the ac's tonnage, a small figure") == "tonne"
    assert F.explicit_unit("the milk in litres") == "litre"
    assert F.explicit_unit("the parameters of the scheme") is None  # 'met' inside a word is not metres


def test_switches_listed_and_default_on(monkeypatch):
    for name in V.SWITCHES:
        assert name in F.SWITCHES and F.on(name)
        monkeypatch.setenv(f"SDG_{name}", "0")
        assert not F.on(name)


def test_nice_time_minutes_and_part_of_day():
    rng = random.Random(1)
    for _ in range(200):
        h, m, style = V.nice_time("the evening call cutoff", rng.randint(0, 23), rng.randint(0, 59), rng)
        assert m in (0, 15, 30, 45) and 16 <= h <= 19 and style == "clock"
    h, m, style = V.nice_time("the exact minute the train left", 9, 53, rng)
    assert (h, m, style) == (9, 53, "baje_minute")
    assert V.part_of_day("dawn, when the ceremony is set")[1] == "सुबह"
    assert V.part_of_day("rainy evenings, when the line drops")[1] == "शाम"
    assert V.part_of_day("when the agent called") is None


@pytest.mark.parametrize("hint,ok,bad", [
    ("the gst on the bill", 18, 17), ("the monthly interest rate on the card", 3.5, 8.5), ("the credit card interest rate", 3, 36),
    ("the festival discount, a small percentage off", 10, 13), ("the arhtiya's commission, a small percent", 2, 15),
    ("the interest rate, a double-digit percent", 12, 40), ("the tds deducted", 10, 7),
])
def test_percent_kinds(hint, ok, bad):
    assert V.percent_ok(hint, ok) and not V.percent_ok(hint, bad)
    rng = random.Random(3)
    for _ in range(50):
        v = V.percent_draw(hint, rng, F.percent_range(hint), None)
        assert V.percent_ok(hint, v)


def test_percent_no_keyword_keeps_old_path():
    assert V.percent_kind("the share the son would cover, about half of it") is None
    assert V.percent_draw("the share the son would cover", random.Random(1), None, None) is None


def test_amount_roles_and_bounds():
    assert V.amount_role("the convenience fee, a small non-refundable sum") == "part"
    assert V.amount_role("the annual bus fee already paid") == "base"  # a plain fee is a price
    assert V.amount_role("the arhtiya's commission on the sale value") == "part"
    assert V.amount_role("the cover limit, tens of thousands") == "ceiling"
    drawn = [("the ticket price, a few hundreds of rupees", 500.0, "base")]
    lo, hi, note = V.amount_bounds("the convenience fee, a small non-refundable sum", 1000, 9000, drawn)
    assert hi <= 75 and lo <= hi and note
    drawn = [("the purchases at the airport, thousands of rupees", 8000.0, "base")]
    lo, hi, _ = V.amount_bounds("the cover limit, tens of thousands of rupees", 1000, 5000, drawn)
    assert lo >= 9600 and hi > lo
    assert V.amount_violations([("the ticket price", 500), ("the convenience fee, a small sum", 4900)]) == ["part_not_below_base"]
    assert V.amount_violations([("the ticket price", 500), ("the convenience fee, a small sum", 40)]) == []
    # no shared word: a per-unit rate is never the base; with two whole amounts it is ambiguous -> no relation
    assert V.reference("the hatchery advance", [("the rate per kilo for fish", 60.0, "base")]) is None
    assert V.reference("the hatchery advance", [("the pond rent", 900.0, "base"), ("the feed bill", 4000.0, "base")]) is None
    assert V.reference("the convenience fee", [("the rate per kilo", 60.0, "base"), ("the ticket price", 500.0, "base")])[1] == 500.0


@pytest.mark.parametrize("hint,cls", [
    ("the shutdown day, announced a few days ahead", "near_future"), ("the day the tyre arrives, after the weekend", "after_weekend"),
    ("the date of transfer, a few days back", "near_past"), ("the refund window, a few days from now", "near_future"),
    ("the attestation date, last month", None), ("the friend's wedding day, the next day", "plus1"),
    ("the date of the annual general meeting, still weeks away", "weeks_future"), ("the registration date, today", "today"),
])
def test_date_classes(hint, cls):
    assert V.date_class(hint) == cls


def test_date_window_never_far_for_near():
    rng = random.Random(5)
    for _ in range(100):
        value, kind, surf = V.date_window("the shutdown day, announced a few days ahead", rng)
        assert kind in ("relative", "weekday") and not value.startswith("-")
        value, kind, surf = V.date_window("the day the tyre arrives, after the weekend", rng)
        assert value.endswith(":mon")
    assert V.date_violation("the shutdown day, announced a few days ahead", "day 26 of next month", "अगले महीने की छब्बीस तारीख")
    assert V.date_violation("the day it arrives, after the weekend", "next sun", "अगले रविवार")
    assert not V.date_violation("the day it arrives, after the weekend", "this mon (after weekend)", "सोमवार")


def test_count_kind():
    assert V.count_kind("the warranty years for the compressor, a few") == "year"
    assert V.count_kind("the passing year of the degree") is None
    assert V.count_violation("the warranty years for the compressor", "year", 2017)
    assert not V.count_violation("the warranty years for the compressor", "cardinal", 4)
    assert V.count_violation("the days allowed to claim, a few days", "ordinal", 3)


def test_fact_budget():
    assert [V.fact_budget(w) for w in (12, 24, 25, 44, 45, 79, 80, 100)] == [1, 1, 2, 2, 3, 3, 4, 5]


# ---------------------------------------------------------------- through the real picker and catalog (data/resources_v6)
@pytest.fixture(scope="module")
def picker_and_cards():
    from sdg.entities import EntityCatalog
    from sdg.models import ScenarioCard

    if not (ROOT / "data" / "resources_v6").is_dir() or not (ROOT / "data" / "scenarios" / "v6").is_dir():
        pytest.skip("needs the local scen-v6 bank and resources_v6 (not part of this PR)")
    cat = EntityCatalog.from_directory(ROOT / "data" / "resources_v6")
    ids = {"home_utilities_housing-022", "media_news_information-031", "home_utilities_housing-027", "automotive-012"}
    cards = {}
    for f in (ROOT / "data" / "scenarios" / "v6").glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line)["scenario_id"] in ids:
                c = ScenarioCard.model_validate_json(line)
                cards[c.scenario_id] = c
    return F.ValuePicker(cat), cards


def _plan(sid, j):
    from sdg.models import AgeBand, DigitStyle

    return N(seed=f"t{j}|{sid}", digit_style=DigitStyle.HINDI_NAMES, domain=sid.split("-")[0], profile=N(age_band=AgeBand.ADULT))


def test_picker_live_defect_cards(picker_and_cards):
    pk, cards = picker_and_cards
    for j in range(5):
        w = pk.world(cards["media_news_information-031"], _plan("media_news_information-031", j))
        card = cards["media_news_information-031"]
        am = {card.entities[i].description: float(m.split()[0]) for i, (e, m) in w.items() if card.entities[i].type.value == "amount_inr"}
        price = next(v for d, v in am.items() if "ticket price" in d)
        fee = next(v for d, v in am.items() if "convenience fee" in d)
        assert fee < price * 0.2
        for sid in ("home_utilities_housing-022", "home_utilities_housing-027", "automotive-012"):
            card = cards[sid]
            for i, (e, m) in pk.world(card, _plan(sid, j)).items():
                hint = card.entities[i].description.lower()
                if card.entities[i].type.value == "date":
                    assert not V.date_violation(hint, m, e.created_surface), (sid, hint, m)
                if card.entities[i].type.value == "time" and m[:2].isdigit():
                    assert int(m[3:5]) in (0, 15, 30, 45)
                if card.entities[i].type.value == "count_or_ordinal" and "year" in hint:
                    assert not (e.created_value or "").startswith("the year"), (sid, hint, e.created_surface)


def test_picker_switch_off_restores_old_values(picker_and_cards, monkeypatch):
    pk, cards = picker_and_cards
    card = cards["home_utilities_housing-022"]
    for name in V.SWITCHES:
        monkeypatch.setenv(f"SDG_{name}", "0")
    old = {i: e.created_surface for i, (e, m) in pk.world(card, _plan("home_utilities_housing-022", 0)).items()}
    for name in V.SWITCHES:
        monkeypatch.delenv(f"SDG_{name}")
    new = {i: e.created_surface for i, (e, m) in pk.world(card, _plan("home_utilities_housing-022", 0)).items()}
    assert old.keys() == new.keys() and old != new
