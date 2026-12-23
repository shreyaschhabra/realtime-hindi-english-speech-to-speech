"""Gemini 3.8 Flash-Lite TTS tag vocabulary, and a shim that lets the repo's transcript schema carry it.

Source: Google's speech-generation page for Gemini 3.8 Flash TTS and Flash-Lite TTS (ai.google.dev/gemini-api/docs/speech-generation, read
30 Oct 2026 through a summarising fetch, so check it against the page itself before relying on a detail). It says:
  - inline tags use ANGLE brackets for the highest audio quality: <sigh>, <short pause>, <long pause>, ...
  - tags are human vocalisations and pauses; no sound effects; no <medium pause>, no <uhm>
  - for non-English text use the English tags
  - delivery that applies to a whole turn (sarcastic, fast, loud) goes in `speech_metadata.style`, not in the text
  - the text field is treated strictly as a verbatim transcript, so stage directions in it can be read aloud
The repo's `DeliverySegment.tag` only accepts the older square-bracket set, so `widen_delivery_tags()` widens that Literal at runtime.
The durable fix is a change to `src/sdg/models.py` (and `views._pause_tag`, which still returns square-bracket pause tags).
"""
from __future__ import annotations

from typing import Literal

# Google's "vocal bursts and non-speech sounds" list plus the two pause tags
OFFICIAL = (
    "<argh>", "<breath>", "<heavy breath>", "<exhales>", "<cackle>", "<cheer>", "<chuckle>", "<chuckles>", "<cough>", "<cry>",
    "<gasp>", "<giggle>", "<groan>", "<growl>", "<grunt>", "<grr>", "<hiss>", "<laugh>", "<laughter>", "<moan>", "<pant>", "<pff>",
    "<phew>", "<scream>", "<shout>", "<shriek>", "<sigh>", "<sighs>", "<sneeze>", "<snicker>", "<snort>", "<sob>", "<throat-clearing>",
    "<tsk>", "<whimper>", "<whispers>", "<whispering>", "<yawn>", "<short pause>", "<long pause>",
)
# what to ask the writer for in a phone-style Hindi clip: quiet, human sounds and pauses
RECOMMENDED = ("<sigh>", "<breath>", "<laugh>", "<chuckle>", "<gasp>", "<throat-clearing>", "<tsk>", "<short pause>", "<long pause>")
# the repo's current set; still valid in old rows
LEGACY = ("[sigh]", "[laughing]", "[uhm]", "[sarcasm]", "[shouting]", "[whispering]", "[extremely fast]", "[short pause]", "[medium pause]",
          "[long pause]")
FORBIDDEN = ("[uhm]", "[scared]", "[curious]", "[bored]", "[robotic]", "<uhm>")


def widen_delivery_tags() -> None:
    from sdg import models as M

    M.DeliverySegment.model_fields["tag"].annotation = Literal[OFFICIAL + LEGACY]  # type: ignore[valid-type]
    for cls in (M.DeliverySegment, M.TextSegment, M.EntitySegment, M.DisfluencySegment, M.PauseSegment, M.RepairSegment,
                M.NegationSegment, M.ConditionSegment, M.Sentence, M.AnnotatedTranscript):
        cls.model_rebuild(force=True)


def is_official(tag: str) -> bool:
    return tag in OFFICIAL
