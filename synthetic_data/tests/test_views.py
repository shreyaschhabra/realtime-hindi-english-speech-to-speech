"""The five views are printouts of the tags."""

from sdg.models import (
    AnnotatedTranscript, DeliverySegment, DisfluencySegment, DisfluencyType, EntitySegment, Gender, Mode,
    NegationSegment, Sentence, TextSegment,
)
from sdg.views import ViewBuilder
from test_models import make_spec, make_transcript


def test_repair_pause_and_filler_split_across_the_five_views():
    spec = make_spec()
    views = ViewBuilder().build(spec, make_transcript())
    assert views.verbatim_l1 == (
        "जी मैं वही बात कर रही थी अ पंद्रह हज़ार आठ सौ सॉरी अठारह हज़ार पाँच सौ जो गलती से चले गए।"
    )
    assert views.clean_for_mt == (
        "जी मैं वही बात कर रही थी अठारह हज़ार पाँच सौ जो गलती से चले गए।"
    )
    assert views.sim_text == "जी मैं वही बात कर रही थी <amount_inr> जो गलती से चले गए।"
    assert "सॉरी" not in views.clean_for_mt
    assert [(chunk.pause_after_ms, chunk.text) for chunk in views.tts_input] == [
        (300, "जी मैं वही बात कर रही थी अ"),
        (0, "पंद्रह हज़ार आठ सौ सॉरी अठारह हज़ार पाँच सौ जो गलती से चले गए।"),
    ]
    assert views.tts_spoken == (
        "जी मैं वही बात कर रही थी अ [short pause] पंद्रह हज़ार आठ सौ सॉरी अठारह हज़ार पाँच सौ जो गलती से चले गए।"
    )
    assert "[" not in views.verbatim_l1
    assert [(span.slot_id, span.value, views.verbatim_l1[span.start:span.end]) for span in views.entity_spans] == [
        ("amount_1", "15800", "पंद्रह हज़ार आठ सौ"),
        ("amount_1", "18500", "अठारह हज़ार पाँच सौ"),
    ]


def test_negation_stays_and_a_false_start_drops_from_the_clean_line():
    transcript = AnnotatedTranscript(
        sentences=(Sentence(segments=(
            DisfluencySegment(type=DisfluencyType.FALSE_START, t="पैसे मतलब"),
            NegationSegment(
                polarity="negated", object_slot_id="amount_1",
                segments=(
                    TextSegment(t="मैंने"),
                    EntitySegment(slot_id="amount_1", t="अठारह हज़ार पाँच सौ"),
                    TextSegment(t="नहीं भेजे।"),
                ),
            ),
        )),),
        speaker_gender_used=Gender.FEMALE, mode_used=Mode.ALREADY_TALKING,
    )
    views = ViewBuilder().build(make_spec(), transcript)
    assert views.verbatim_l1 == "पैसे मतलब मैंने अठारह हज़ार पाँच सौ नहीं भेजे।"
    assert views.clean_for_mt == "मैंने अठारह हज़ार पाँच सौ नहीं भेजे।"
    assert views.sim_text == "मैंने <amount_inr> नहीं भेजे।"


def test_sentence_punctuation_tagged_alone_attaches_to_the_word_before():
    """The writer prompt's example tags "।" as its own segment; no space may appear before it in any view."""
    spec = make_spec()
    transcript = AnnotatedTranscript(
        sentences=(
            Sentence(segments=(TextSegment(t="पैसे"), EntitySegment(slot_id="amount_1", t="अठारह हज़ार पाँच सौ"),
                               TextSegment(t="।"))),
            Sentence(segments=(TextSegment(t="कब आएँगे"), TextSegment(t="?"))),
        ),
        speaker_gender_used=Gender.FEMALE, mode_used=Mode.ALREADY_TALKING,
    )
    views = ViewBuilder().build(spec, transcript)
    assert views.verbatim_l1 == "पैसे अठारह हज़ार पाँच सौ। कब आएँगे?"
    assert views.clean_for_mt == views.verbatim_l1
    assert views.sim_text == "पैसे <amount_inr>। कब आएँगे?"
    assert [c.text for c in views.tts_input] == ["पैसे अठारह हज़ार पाँच सौ। कब आएँगे?"]
    (span,) = views.entity_spans
    assert views.verbatim_l1[span.start:span.end] == "अठारह हज़ार पाँच सौ"


def test_delivery_tags_stay_out_of_verbatim_and_enter_the_speech_line():
    transcript = AnnotatedTranscript(
        sentences=(Sentence(segments=(
            DeliverySegment(tag="[uhm]"),
            TextSegment(t="पैसे"),
            EntitySegment(slot_id="amount_1", t="अठारह हज़ार पाँच सौ"),
            DeliverySegment(tag="[short pause]"),
            TextSegment(t="भेज दीजिए।"),
        )),),
        speaker_gender_used=Gender.FEMALE, mode_used=Mode.ALREADY_TALKING,
    )
    views = ViewBuilder().build(make_spec(), transcript)
    assert views.verbatim_l1 == "पैसे अठारह हज़ार पाँच सौ भेज दीजिए।"
    assert views.clean_for_mt == views.verbatim_l1
    assert views.sim_text == "पैसे <amount_inr> भेज दीजिए।"
    assert views.tts_spoken == "[uhm] पैसे अठारह हज़ार पाँच सौ [short pause] भेज दीजिए।"
    assert views.tts_input[0].text == "[uhm] पैसे अठारह हज़ार पाँच सौ [short pause] भेज दीजिए।"
    assert "[" not in views.verbatim_l1
    (span,) = views.entity_spans
    assert views.verbatim_l1[span.start:span.end] == "अठारह हज़ार पाँच सौ"
