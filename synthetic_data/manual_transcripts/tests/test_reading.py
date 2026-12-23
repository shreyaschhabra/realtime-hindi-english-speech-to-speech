from recpipe.reading import annotate, render_item, render_sheet

BASE = {"id": "000001", "clip_id": "x-001-c1", "words": 80, "entities": [],
        "slot": {"gender": "female", "age_band": "age_31_50", "speech_register": "casual", "listener": "service_agent", "target_s": 34.4, "digit_style": None}}


def item(text, phen, marker=None, entities=(), **slot):
    return {**BASE, "text": text, "phenomenon": phen, "marker": marker or {}, "entities": list(entities), "slot": {**BASE["slot"], **slot}}


def test_self_correction_gets_two_cues_in_the_right_order():
    text, _ = annotate(item("पहले सौ रुपये, नहीं मतलब दो सौ रुपये।", "self_correction", {"abandoned": "सौ रुपये", "final": "दो सौ रुपये"}))
    assert text.index("ग़लत") < text.index("सौ रुपये") < text.index("सुधारते") < text.rindex("दो सौ रुपये")


def test_digits_are_cued_even_when_the_hard_part_is_something_else():
    ent = [{"cls": "phone", "surface": "नौ आठ सात छह पाँच"}]
    text, notes = annotate(item("मेरा नंबर नौ आठ सात छह पाँच है।", "none", entities=ent, digit_style="hindi_names"))
    assert "[धीरे-धीरे" in text and "नौ आठ सात छह पाँच" in text and notes and "हिंदी अंक-नामों" in notes[0]


def test_dictation_span_is_cued_once():
    ent = [{"cls": "phone", "surface": "नौ आठ सात छह पाँच"}]
    text, _ = annotate(item("लिखिए, नौ आठ सात छह पाँच।", "dictation", {"span": "नौ आठ सात छह पाँच"}, ent))
    assert text.count("[धीरे-धीरे") == 1


def test_a_clip_with_nothing_special_has_only_the_header_and_the_text_is_untouched():
    it = item("बस सीधी बात है।", "none")
    out = render_item(it)
    assert "बस सीधी बात है।" in out and out.count("[") == 1 and "महिला" in out and "34 सेकंड" in out and "casual" in out


def test_the_sheet_names_its_range_and_tells_the_reader_not_to_say_the_brackets():
    s = render_sheet([item("एक।", "none"), item("दो।", "none")], 1, 2)
    assert s.startswith("पढ़ने की शीट: ट्रांसक्रिप्ट 000001 से 000002") and "Do NOT say the bracketed notes aloud" in s and s.count("====") == 4
