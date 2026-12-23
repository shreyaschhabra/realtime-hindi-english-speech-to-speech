"""Prompt rendering and reply parsing shared by the single-model runner.

``PromptRenderer`` fills a versioned template from ``config/prompts`` and reports its hash. ``json_object`` reads the last JSON object of a model reply
(a reply that repeats the prompt's example and then fences the real JSON keeps the real one).
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from pathlib import Path

from sdg.models import AgeBand


class ReplyError(Exception):
    """The model's reply is not one JSON object."""


class PromptRenderer:
    """Renders versioned templates from ``config/prompts`` and reports their hash."""

    def __init__(self, prompts_dir: Path) -> None:
        self._dir = Path(prompts_dir)

    def hash_of(self, template_name: str) -> str:
        """SHA-256 of a template file's bytes (the value recorded in provenance)."""
        return hashlib.sha256((self._dir / template_name).read_bytes()).hexdigest()

    def render(self, template_name: str, **fields: str) -> tuple[str, str]:
        """Return ``(prompt_text, sha256_of_template)``. Missing fields must raise."""
        path = self._dir / template_name
        if not path.is_file():
            raise FileNotFoundError(f"prompt template not found: {path}")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        try:
            rendered = string.Template(raw.decode("utf-8")).substitute(fields)
        except KeyError as exc:
            missing = exc.args[0] if exc.args else "?"
            raise ValueError(f"prompt {template_name} missing field {missing!r}") from exc
        return rendered, digest


AGE_BAND_TEXT = {AgeBand.YOUNG: "18-30 years", AgeBand.ADULT: "31-50 years", AgeBand.SENIOR: "51 years or more"}


MODE_INSTRUCTIONS = {
    "straight": "Start on the matter itself. Do not open with a greeting or your name.",
    "already_talking": "Start as if the talk is already going. No hello and no self-introduction.",
    "question": "Open with a question about this situation. Do not introduce yourself first.",
    "complaint": "Open on what went wrong. Do not begin with a hello or your name.",
    "short_hello": "A short hello is allowed, then go straight to the matter. Do not give your full name.",
    "announcement": "Address a group. No private hello and no personal name.",
    "voice_note": "Speak as a voice note. No hello and no self-introduction.",
}


def loanword_block(lexicon) -> str:
    """The preferred spellings, so the writer uses one spelling per English word."""
    if lexicon is None or not lexicon.preferred:
        return ""
    return ("English words in Devanagari: when you use one of these, spell it exactly like this: "
            + ", ".join(lexicon.preferred) + ".\n")


def _string_end(s: str, i: int) -> int:
    """Index just past the string literal that opens at s[i] (a quote)."""
    j, esc = i + 1, False
    while j < len(s):
        if esc:
            esc = False
        elif s[j] == "\\":
            esc = True
        elif s[j] == '"':
            return j + 1
        j += 1
    return j


def _repair_structure(s: str) -> str:
    """Repair the reply glitches seen in the pilot (1 Nov 2026) without touching any string's content: stray words or symbols between
    tokens (隐患, urgent, ninvalid) are dropped, an array left open before an object key is closed, a mismatched closer is fixed, and
    missing closers are added at the end."""
    out: list[str] = []
    stack: list[str] = []
    i, n = 0, len(s)
    pair = {"{": "}", "[": "]"}

    def last_sig() -> str:
        for piece in reversed(out):
            stripped = piece.strip()
            if stripped:
                return stripped[-1]
        return ""

    while i < n:
        ch = s[i]
        if ch == '"':
            j = _string_end(s, i)
            k = j
            while k < n and s[k].isspace():
                k += 1
            if stack and stack[-1] == "[" and k < n and s[k] == ":":  # an object key inside an array: the array was never closed
                while stack and stack[-1] == "[":
                    if out and last_sig() == ",":
                        idx = max(x for x in range(len(out)) if out[x].strip())
                        out[idx] = out[idx].rstrip().rstrip(",")
                    out.append("]")
                    stack.pop()
                    out.append(",")
            out.append(s[i:j])
            i = j
        elif ch in "{[":
            stack.append(ch)
            out.append(ch)
            i += 1
        elif ch in "}]":
            if ch in [pair[x] for x in stack]:
                if len(stack) == 1 and re.match(r'\s*,\s*"', s[i + 1:]):  # the outer object closed early, more keys follow
                    i += 1
                    continue
                while stack and pair[stack[-1]] != ch:
                    out.append(pair[stack.pop()])
                stack.pop()
                out.append(ch)
            i += 1
        elif ch == ":":
            if last_sig() == '"':  # a colon is only valid after a key
                out.append(ch)
            else:  # stray "word: value" junk: drop the colon and the value that follows it
                j = i + 1
                while j < n and s[j].isspace():
                    j += 1
                m = re.match(r"(true|false|null|-?\d[\d.eE+-]*)", s[j:])
                i = j + (m.end() if m else 0)
                continue
            i += 1
        elif ch == "," or ch.isspace():
            out.append(ch)
            i += 1
        elif ch.isdigit() or ch == "-":
            j = i + 1
            while j < n and (s[j].isdigit() or s[j] in ".eE+-"):
                j += 1
            out.append(s[i:j])
            i = j
        elif ch.isalpha():
            j = i
            while j < n and (s[j].isalpha() or s[j] == "_"):
                j += 1
            if s[i:j] in ("true", "false", "null") and last_sig() in (":", ",", "["):
                out.append(s[i:j])
            i = j
        else:
            i += 1  # any other stray symbol
    text = "".join(out).rstrip().rstrip(",")
    while stack:
        text = text.rstrip().rstrip(",") + pair[stack.pop()]
    return text


def _repair_json(payload: str) -> str:
    """Harmless slips that make valid content unreadable: curly quotes, trailing commas, stray text and missing brackets (1 Nov 2026)."""
    payload = payload.replace("\u201c", '"').replace("\u201d", '"')
    start = payload.find("{")
    payload = _repair_structure(payload[start:] if start >= 0 else payload)
    return re.sub(r",\s*([}\]])", r"\1", payload)


def json_object(text: str) -> dict:
    payload = json_payload(text)
    try:
        data = load_json_value(payload, "{")
    except json.JSONDecodeError:
        data = None
    if not (isinstance(data, dict) and "sentences" in data):  # broken outer object: the loader fell back to an inner one
        try:
            repaired = load_json_value(_repair_json(payload), "{")
        except json.JSONDecodeError as exc:
            if data is None:
                raise ReplyError(f"reply is not JSON: {exc}") from exc
            repaired = None
        if isinstance(repaired, dict) and ("sentences" in repaired or data is None):
            data = repaired
    if not isinstance(data, dict):
        raise ReplyError("reply must be a JSON object")
    plan = data.get("plan")
    if isinstance(plan, dict) and not plan.get("entities") and isinstance(data.get("entities"), list) and data["entities"]:
        plan["entities"] = data.pop("entities")  # the plan object was closed before its entities (pilot, 1 Nov 2026)
    return data


def json_payload(text: str) -> str:
    """The last fenced block. A reply that repeats the prompt's example and then fences the real JSON keeps the real one."""
    stripped = text.strip()
    fences = re.findall(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.S)
    return fences[-1].strip() if fences else stripped


def load_json_value(payload: str, opener: str):
    """The last JSON value in the text. A retry that echoes the old object and then the new one keeps the new one."""
    decoder = json.JSONDecoder()
    last = None
    index = 0
    while True:
        start = payload.find(opener, index)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(payload, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        last = value
        index = end
    if last is None:
        raise json.JSONDecodeError("no JSON value", payload, 0)
    return last
