"""Offline checks for v11_prompt (per-clip hesitation line), the v11 template (if the cfg_v11 copy sits next to the repo) and
v11_consistency (the deterministic checks after the gates)."""
import collections
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "single_model"))
import v11_consistency as C  # noqa: E402
import v11_prompt as P  # noqa: E402

ALL = ["filled_pause", "discourse_filler", "repetition", "false_start"]


def test_filler_line_seeded_and_varied():
    assert P.filler_line("s1", ALL, 3, "formal") == P.filler_line("s1", ALL, 3, "formal")
    words = collections.Counter()
    none = 0
    for i in range(2000):
        line = P.filler_line(f"slot{i}", ALL, 3, "casual")
        quoted = re.findall(r"'([^']+)'", line)
        none += "choose your own" in line
        for w in set(quoted):
            words[w] += 1
    assert 0.10 < none / 2000 < 0.20
    assert max(v for w, v in words.items() if w not in ("वो", "तो")) / 2000 < 0.35  # no filler in more than about a third of clips
    assert "देखिए" not in words and "सुनिए" not in words  # formal-only words never offered to a casual clip


def test_filler_line_respects_band_and_switch(monkeypatch):
    for i in range(300):
        line = P.filler_line(f"x{i}", ["filled_pause", "discourse_filler"], 1, "formal")
        assert "said twice" not in line and "repeated once" not in line and "drop with" not in line and "abandoned" not in line
        assert "choose your own" in line or line.count(";") == 0  # max 1 suggestion for a 1-disfluency band
    monkeypatch.setenv("SDG_FILLER_SAMPLING", "0")
    assert "choose your own" in P.filler_line("x", ALL, 3, "formal")


def test_v11_template_prefix_has_no_filler_words():
    tpl = ROOT.parent / "cfg_v11" / "prompts" / "writer_single_v11.md"
    if not tpl.is_file():
        return  # the template lives in the scratch config, not in the repo
    text = tpl.read_text(encoding="utf-8")
    prefix = text.split("@@CACHE@@")[0]
    assert text.count("@@CACHE@@") == 1 and "${v11_fillers}" in text
    for w in ("अं", "उम्म", "मतलब", "हाँ तो", "देखिए", "\"अ,\""):
        assert w not in prefix, w


def E(slot_id, type_, surface, what="", means=""):
    return {"slot_id": slot_id, "type": type_, "surface": surface, "what": what, "means": means}


def test_time_checks():
    t = E("time_1", "time", "शाम को सात बजे", "the evening they are expected")
    assert C.time_period("कल सुबह शाम को सात बजे आ जाना।", [t])
    assert not C.time_period("कल शाम को सात बजे आ जाना।", [t])
    t2 = E("time_1", "time", "सुबह सात बजे", "the evening they are expected")
    assert C.time_vs_desc("", [t2]) and not C.time_vs_desc("", [t])


def test_amount_repeat_ignores_self_correction():
    a = E("amount_inr_1", "amount_inr", "पाँच सौ रुपये")
    assert not C.amount_repeat("चार सौ रुपये नहीं पाँच सौ रुपये दिए।", [a])
    assert C.amount_repeat("पाँच सौ रुपये दिए। बाकी तीन सौ रुपये कल दूँगा।", [a])


def test_unit_fit_and_tense():
    q = E("quantity_unit_1", "quantity_unit", "तीन टन", "the generator capacity, a few kilowatts")
    assert C.unit_fit("पड़ोसी का जनरेटर तीन टन का है।", [q])
    assert not C.unit_fit("जनरेटर तीन किलोवाट का है।", [E("quantity_unit_1", "quantity_unit", "तीन किलोवाट", q["what"])])
    c = E("count_or_ordinal_1", "count_or_ordinal", "चार", "the warranty years for the compressor")
    assert C.unit_fit("वारंटी चार दिन की है।", [c]) and not C.unit_fit("वारंटी चार साल की है।", [c])
    d = E("date_1", "date", "अगले महीने की छब्बीस तारीख", means="day 26 of next month")
    assert C.tense("अगले महीने की छब्बीस तारीख को सप्लाई आने वाली थी।", [d])
    assert not C.tense("अगले महीने की छब्बीस तारीख को काम चलेगा।", [d])
    y = E("date_1", "date", "कल", means="yesterday (past tense)")
    assert C.tense("कल वो आएगा।", [y]) and not C.tense("कल वो आया था।", [y])


def test_run_gates_and_switch(monkeypatch):
    q = E("quantity_unit_1", "quantity_unit", "तीन टन", "the generator capacity, a few kilowatts")
    res = C.run("जनरेटर तीन टन का है।", [q])
    assert res and res[0]["name"] == "consistency_unit_fit" and res[0]["status"] == "fail"
    monkeypatch.setenv("SDG_CONSISTENCY", "0")
    assert C.run("जनरेटर तीन टन का है।", [q]) == []
