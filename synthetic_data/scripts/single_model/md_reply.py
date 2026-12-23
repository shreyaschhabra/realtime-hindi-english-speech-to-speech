"""v13 writer reply: markdown in, the same dict the JSON reply gave (`{"plan": {...}, "sentences": [{"segments": [...]}]}`).

The writer no longer splits its own words into segments. It writes sentences, one per line, with light marks; this module
derives the segments, so "segments repeat the draft word for word" cannot fail. Every gate after the parse is unchanged.

Reply shape:

    ## Plan
    goal: <English, one sentence>
    moment: <English>

    ## Entities            (only entities the writer picks or creates; facts given by code are not listed)
    E2 | C3                                  a catalog pick
    E5 | <spoken surface> | <English gloss>  a created value; add `| female` / `| male` for a person_name

    ## Clip                 (one sentence per line)
    जी, [filled_pause: अं] {amount_inr_1|पाँच सौ रुपये} कट गए।

Marks inside a sentence (no nesting except leaf marks inside a hard part):
    {slot_id|spoken words}                 entity
    [type: words]                          disfluency (filled_pause, discourse_filler, repetition, part_word_stutter,
                                           prolongation, false_start); repetition holds the extra copy only
    <sigh>                                 delivery tag, passed through exactly as written (the old reply wrote it the same way)
    (repair: wrong | edit word or - | right)   wrong and right hold text and {entity} marks
    (not: slot_id or - | claim)  (is: slot_id or - | claim)   negation / affirmation
    (if: slot_id | if-part | then-part)  (unless: slot_id | unless-part | then-part)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from sdg.prompts import ReplyError  # noqa: E402

DISFLUENCY_TYPES = {"filled_pause", "discourse_filler", "repetition", "part_word_stutter", "prolongation", "false_start"}

_HEAD = re.compile(r"^\s*#{1,4}\s*(plan|entities|draft|score|check|clip)\b.*$", re.I | re.M)
_HARD = re.compile(r"\((repair|not|is|if|unless)\s*:([^()]*)\)")
_LEAF = re.compile(r"\{([^{}|]+)\|([^{}]*)\}|\[([a-z_]+)\s*:([^\[\]]*)\]|(<[^<>]+>)")


def _sections(text: str) -> dict[str, str]:
    marks = list(_HEAD.finditer(text))
    if not marks:
        raise ReplyError("reply has no '## Clip' section")
    out: dict[str, str] = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out[m.group(1).lower()] = text[m.end():end].strip()
    return out


def _plan(section: str) -> dict:
    plan: dict = {}
    for line in section.splitlines():
        m = re.match(r"\s*[-*]?\s*(goal|moment)\s*:\s*(.+)$", line, re.I)
        if m:
            plan[m.group(1).lower()] = m.group(2).strip()
    return plan


def _has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text or ""))


def _entities(section: str, *, recover: bool = False) -> list[dict]:
    items: list[dict] = []
    for line in section.splitlines():
        line = line.strip().lstrip("-*").strip()
        if not line or line.lower().startswith("none"):
            continue
        parts = [p.strip() for p in line.split("|")]
        ref = parts[0].upper()
        # Writers sometimes write "E1: amount_inr_1 | surface | gloss" instead of "E1 | surface | gloss".
        headed = re.fullmatch(r"(E\d+)\s*:\s*\S+", ref)
        if headed:
            ref = headed.group(1)
            parts[0] = ref
        if not re.fullmatch(r"E\d+", ref):
            if recover:
                continue
            raise ReplyError(f"entity line must start with E<number>: {line[:60]!r}")
        gender = None
        if len(parts) >= 2 and parts[-1].lower() in ("female", "male"):
            gender = parts[-1].lower()
            parts = parts[:-1]
        # Luna writes "E1 | item_product | चप्पल की पट्टी | sandal strap". The slot id is not the spoken surface.
        if len(parts) >= 3 and not _has_devanagari(parts[1]) and _has_devanagari(parts[2]):
            gloss = parts[3] if len(parts) > 3 else "spoken"
            if _has_devanagari(gloss):
                gloss = "spoken"
            item = {"ref": ref, "created_surface": parts[2], "created_value": gloss}
        elif len(parts) == 2 and _has_devanagari(parts[1]):
            item = {"ref": ref, "created_surface": parts[1], "created_value": "spoken"}
        elif len(parts) == 2:
            item = {"ref": ref, "catalog_id": parts[1]}
        elif len(parts) >= 3:
            item = {"ref": ref, "created_surface": parts[1], "created_value": parts[2]}
        else:
            item = {"ref": ref}
        if gender:
            item["person_gender"] = gender
        items.append(item)
    return items


def _entity_mark(slot_id: str, raw: str, variant: str | None) -> dict:
    """Drop repair labels the model wrote inside the spoken words. The repair position already says which value is wrong."""
    text = (raw or "").strip()
    named = None
    tail = re.search(
        r"\|\s*(?:variant(?:\s*[:=]\s*|\s+)?(wrong|correct)?|(wrong|correct))\s*$",
        text, re.I)
    if tail:
        named = (tail.group(1) or tail.group(2) or "").lower() or None
        text = text[: tail.start()].strip()
    lead = re.match(
        r"(?:variant(?:\s*[:=]\s*|\s+)?(wrong|correct)?|(wrong|correct))\s*\|\s*",
        text, re.I)
    if lead:
        named = named or (lead.group(1) or lead.group(2) or "").lower() or None
        text = text[lead.end():].strip()
    seg = {"kind": "entity", "slot_id": slot_id, "t": text or (raw or "").strip()}
    if variant:
        seg["variant"] = variant
    elif named == "wrong":
        seg["variant"] = "wrong"
    return seg


def _leaves(text: str, variant: str | None = None, *, recover: bool = False) -> list[dict]:
    """Text with entity, disfluency and delivery marks -> leaf segments, in order."""
    segs: list[dict] = []

    def add_text(s: str) -> None:
        s = s.strip()
        if s:
            segs.append({"kind": "text", "t": s})

    pos = 0
    for m in _LEAF.finditer(text):
        add_text(text[pos:m.start()])
        pos = m.end()
        if m.group(1) is not None:
            segs.append(_entity_mark(m.group(1).strip(), m.group(2), variant))
        elif m.group(3) is not None:
            kind = m.group(3).strip()
            if kind not in DISFLUENCY_TYPES:
                if not recover:
                    raise ReplyError(f"unknown disfluency type [{kind}:]")
                segs.append({"kind": "text", "t": m.group(0)})
                continue
            segs.append({"kind": "disfluency", "type": kind, "t": m.group(4).strip()})
        else:
            segs.append({"kind": "delivery", "tag": m.group(5)})
    add_text(text[pos:])
    return segs


def _split_top(body: str) -> list[str]:
    """Split on `|` outside {entity|marks}."""
    parts, depth, cur = [], 0, ""
    for ch in body:
        depth += (ch == "{") - (ch == "}")
        if ch == "|" and depth <= 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return parts + [cur.strip()]


def _hard(kind: str, body: str) -> dict:
    parts = _split_top(body)
    none = lambda s: None if s in ("", "-") else s  # noqa: E731
    if kind == "repair":
        if len(parts) != 3:
            raise ReplyError("(repair: wrong | edit or - | right) needs three parts")
        return {"kind": "repair", "reparandum": _leaves(parts[0], "wrong"), "edit": none(parts[1]), "repair": _leaves(parts[2], "correct")}
    if kind in ("not", "is"):
        if len(parts) != 2:
            raise ReplyError(f"({kind}: slot_id or - | claim) needs two parts")
        return {"kind": "negation", "polarity": "negated" if kind == "not" else "affirmed", "object_slot_id": none(parts[0]),
                "segments": _leaves(parts[1])}
    if len(parts) != 3 or not parts[0] or parts[0] == "-":
        raise ReplyError(f"({kind}: slot_id | if-part | then-part) needs a slot id and three parts")
    return {"kind": "condition", "relation": "if_then" if kind == "if" else "unless", "target_slot_id": parts[0],
            "antecedent": _leaves(parts[1]), "consequent": _leaves(parts[2])}


def _sentence(line: str, *, recover: bool = False) -> list[dict]:
    segs: list[dict] = []
    pos = 0
    for m in _HARD.finditer(line):
        segs += _leaves(line[pos:m.start()], recover=recover)
        try:
            segs.append(_hard(m.group(1), m.group(2)))
        except ReplyError:
            if not recover:
                raise
            # A broken repair or condition mark stays as words. The hard-case gate still sees that the structure is missing.
            segs.append({"kind": "text", "t": m.group(0)})
        pos = m.end()
    segs += _leaves(line[pos:], recover=recover)
    return segs


def demote_unknown_entities(obj: dict, valid_ids: set[str]) -> list[str]:
    """v14: the writer may name things that are not in the scenario's spec. An entity mark whose slot id the spec does not have is turned
    into plain words (its text stays in the sentence), so it neither fails `slot_references` nor crashes the views. Returns one note per demotion."""
    notes: list[str] = []

    def walk(node) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            if node.get("kind") == "entity" and node.get("slot_id") not in valid_ids:
                notes.append(f"entity mark {node.get('slot_id')!r} is not in the spec; kept as plain words")
                words = node.get("t", "")
                node.clear()
                node.update({"kind": "text", "t": words})
                return
            for v in node.values():
                walk(v)

    walk(obj)
    return notes


def md_object(text: str, *, strict_contract: bool = False, recover_marks: bool = False) -> dict:
    """Parse a v13 markdown reply. Raises ReplyError on a missing Clip section, a bad mark, or no sentences."""
    if strict_contract and "```" in (text or ""):
        raise ReplyError("v17 requires bare headings without a code fence")
    text = re.sub(r"^```[a-z]*\s*$", "", text or "", flags=re.M)
    sec = _sections(text)
    if strict_contract:
        headings = [m.group(1).lower() for m in _HEAD.finditer(text)]
        if headings != ["plan", "entities", "draft", "check", "clip"]:
            raise ReplyError("v17 requires Plan, Entities, Draft, Check, Clip exactly once, in that order")
        if not all(sec.get(name, "").strip() for name in headings):
            raise ReplyError("v17 reply sections must not be empty; use none for an empty entity list")
        if set(_plan(sec["plan"])) != {"goal", "moment"}:
            raise ReplyError("v17 Plan requires goal and moment")
        # The prompt used to ask for naturalness first. It now asks for length last.
        # Both shapes, and a reply that wrote both, are the same check. The clip is what the other gates judge.
        fields = re.findall(
            r"^\s*(?:[-*]\s*)?(naturalness|continuity|consistency|compliance|length):\s*\S",
            sec["check"], re.M | re.I)
        allowed = {
            ("naturalness", "continuity", "consistency", "compliance"),
            ("continuity", "consistency", "compliance", "length"),
            ("naturalness", "continuity", "consistency", "compliance", "length"),
        }
        if tuple(field.lower() for field in fields) not in allowed:
            raise ReplyError(
                "v17 Check requires continuity, consistency, compliance, length, in that order"
                " (naturalness may also appear first)")
    if "clip" not in sec:
        # A reply cut off after Draft still has the spoken lines. Grade those. A reply with no spoken lines stays unread.
        if recover_marks and sec.get("draft", "").strip():
            sec["clip"] = sec["draft"]
        else:
            raise ReplyError("reply has no '## Clip' section")
    lines = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", ln).strip() for ln in sec["clip"].splitlines()]
    sentences = [{"segments": segs} for ln in lines if ln and (segs := _sentence(ln, recover=recover_marks))]
    if not sentences:
        raise ReplyError("the Clip section has no sentences")
    plan = _plan(sec.get("plan", ""))
    plan["entities"] = _entities(sec.get("entities", ""), recover=recover_marks)
    m = re.search(r"^\s*total\s*:\s*(\d+)", sec.get("score", ""), re.I | re.M)  # v14: the writer's own score; logged, never gated
    if m:
        plan["self_score"] = int(m.group(1))
    return {"plan": plan, "sentences": sentences}
