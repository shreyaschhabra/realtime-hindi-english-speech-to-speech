"""Stage 7: derive every downstream text from one annotated transcript (ARCHITECTURE.md §11).

Views follow the segment tags. Fillers are not guessed out of raw text.
"""

from __future__ import annotations

from sdg.models import (
    AnnotatedTranscript, ConditionSegment, DeliverySegment, DisfluencySegment, EntitySegment, EntitySpan,
    GenerationSpec, NegationSegment, PauseSegment, RepairSegment, TextSegment, TranscriptViews, TTSChunk,
)


class ViewBuilder:
    """Builds verbatim_l1, clean_for_mt, tts_input, entity_spans and sim_text."""

    def build(self, spec: GenerationSpec, transcript: AnnotatedTranscript) -> TranscriptViews:
        if spec is None or transcript is None:
            raise ValueError("spec and transcript are required")
        spoken = _events(transcript, clean=False)
        cleaned = _events(transcript, clean=True)
        verbatim, spans = _render(spoken, spec, mask=False)
        clean, _ = _render(cleaned, spec, mask=False)
        sim, _ = _render(cleaned, spec, mask=True)
        return TranscriptViews(
            verbatim_l1=verbatim,
            clean_for_mt=clean,
            tts_input=_chunks(spoken),
            entity_spans=tuple(spans),
            sim_text=sim,
            sentence_ends=_sentence_ends(transcript),
            tts_spoken=_spoken(spoken),
        )


def _events(transcript: AnnotatedTranscript, *, clean: bool) -> list[tuple]:
    events: list[tuple] = []
    for sentence in transcript.sentences:
        for segment in sentence.segments:
            events.extend(_pieces(segment, clean=clean))
    return events


def _pieces(segment: object, *, clean: bool) -> list[tuple]:
    if isinstance(segment, PauseSegment):
        return [] if clean else [("pause", segment.duration_ms)]
    if isinstance(segment, DeliverySegment):
        return [] if clean else [("delivery", segment.tag)]
    if isinstance(segment, DisfluencySegment):
        return [] if clean else [("text", segment.t)]
    if isinstance(segment, TextSegment):
        return [("text", segment.t)]
    if isinstance(segment, EntitySegment):
        return [("entity", segment)]
    if isinstance(segment, RepairSegment):
        if clean:
            pieces: list[tuple] = []
            for child in segment.repair:
                pieces.extend(_pieces(child, clean=True))
            return pieces
        pieces = []
        for child in segment.reparandum:
            pieces.extend(_pieces(child, clean=False))
        if segment.edit:
            pieces.append(("text", segment.edit))
        for child in segment.repair:
            pieces.extend(_pieces(child, clean=False))
        return pieces
    if isinstance(segment, NegationSegment):
        pieces = []
        for child in segment.segments:
            pieces.extend(_pieces(child, clean=clean))
        return pieces
    if isinstance(segment, ConditionSegment):
        pieces = []
        for child in (*segment.antecedent, *segment.consequent):
            pieces.extend(_pieces(child, clean=clean))
        return pieces
    return []


#: Punctuation that attaches to the word before it. The writer often tags "।" as its own text segment, and a
#: space before it would end up in the Level-1 labels ("… नाइन एट ।").
_ATTACHED = frozenset("।?!,.;:)…”’॰")
_OPENING = frozenset("“‘(")


class _Line:
    def __init__(self) -> None:
        self.text = ""

    def add(self, piece: str) -> tuple[int, int]:
        if self.text and not self.text[-1].isspace() and not piece[0].isspace() and piece[0] not in _ATTACHED \
                and self.text[-1] not in _OPENING and not self._quote_attaches(piece):
            self.text += " "
        start = len(self.text)
        self.text += piece
        return start, len(self.text)

    def _quote_attaches(self, piece: str) -> bool:
        """Straight quotes: a closing one sticks to the word before it, the word after an opening one sticks to it."""
        open_count = self.text.count('"') + self.text.count("'")
        if piece[0] in "\"'" and open_count % 2 == 1:
            return True  # this quote closes
        return self.text[-1] in "\"'" and open_count % 2 == 1  # the line ends with an opening quote


def _lookup(spec: GenerationSpec, entity: EntitySegment):
    slot = next((item for item in spec.slots if item.slot_id == entity.slot_id), None)
    if slot is None:
        raise ValueError(f"entity {entity.slot_id} is not in the spec")
    if (
        entity.variant == "wrong"
        and spec.hard_case.wrong is not None
        and spec.hard_case.target_slot_id == entity.slot_id
    ):
        value = spec.hard_case.wrong.value
    else:
        value = slot.value.value
    return slot, value


def verbatim_text(transcript: AnnotatedTranscript) -> str:
    """Spoken words in order, including fillers and repairs, skipping silent pauses."""
    return _render(_events(transcript, clean=False), None, mask=False)[0]


def sentence_text(sentence) -> str:
    events: list[tuple] = []
    for segment in sentence.segments:
        events.extend(_pieces(segment, clean=False))
    return _render(events, None, mask=False)[0]


def _render(events: list[tuple], spec: GenerationSpec | None, *, mask: bool) -> tuple[str, list[EntitySpan]]:
    line = _Line()
    spans: list[EntitySpan] = []
    for kind, payload in events:
        if kind in ("pause", "delivery"):
            continue
        if kind == "entity":
            if spec is None:
                line.add(payload.t)
            else:
                slot, value = _lookup(spec, payload)
                shown = f"<{slot.value.type.value}>" if mask else payload.t
                start, end = line.add(shown)
                if not mask:
                    spans.append(EntitySpan(
                        slot_id=payload.slot_id, type=slot.value.type, value=value, start=start, end=end,
                        variant=payload.variant,
                    ))
        else:
            line.add(payload)
    return line.text, spans


def _sentence_ends(transcript: AnnotatedTranscript) -> tuple[int, ...]:
    """Where each sentence ends in ``verbatim_l1``. Laid out exactly as :func:`_render` does, sentence by sentence."""
    line = _Line()
    ends: list[int] = []
    for sentence in transcript.sentences:
        for segment in sentence.segments:
            for kind, payload in _pieces(segment, clean=False):
                if kind in ("pause", "delivery"):
                    continue
                line.add(payload.t if kind == "entity" else payload)
        if line.text:
            ends.append(len(line.text))
    return tuple(ends)


def _pause_tag(duration_ms: int) -> str:
    """Map a pause segment onto the three Gemini pause tags. Under 400 ms is short, under 750 ms is medium."""
    if duration_ms < 400:
        return "[short pause]"
    if duration_ms < 750:
        return "[medium pause]"
    return "[long pause]"


def _spoken(events: list[tuple]) -> str:
    """The line sent to speech: spoken words, delivery tags, and a pause tag for each silence."""
    line = _Line()
    for kind, payload in events:
        if kind == "pause":
            line.add(_pause_tag(payload))
        elif kind == "entity":
            line.add(payload.t)
        else:
            line.add(payload)
    return line.text


def _chunks(events: list[tuple]) -> tuple[TTSChunk, ...]:
    chunks: list[TTSChunk] = []
    line = _Line()
    for kind, payload in events:
        if kind == "pause":
            if line.text.strip():
                chunks.append(TTSChunk(text=line.text, pause_after_ms=payload))
                line = _Line()
            elif chunks:
                previous = chunks[-1]
                chunks[-1] = previous.model_copy(update={"pause_after_ms": previous.pause_after_ms + payload})
            continue
        if kind == "entity":
            line.add(payload.t)
        else:
            line.add(payload)
    if line.text.strip():
        chunks.append(TTSChunk(text=line.text, pause_after_ms=0))
    return tuple(chunks)
