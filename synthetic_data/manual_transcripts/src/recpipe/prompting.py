"""Small helpers shared by the single-call writer: generation settings, prompt rendering, reading a JSON reply."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROMPT_DIR = Path(__file__).resolve().parents[2] / "config" / "prompts"
ACCOUNT_BY_DOMAIN: dict[str, tuple[str, str, str]] = {
    "banking_payments": ("bank_account", "reference", "ticket"), "loans_credit": ("bank_account", "reference", "ticket"),
    "insurance": ("policy", "reference", "ticket"), "investments_tax": ("reference", "bank_account", "ticket"),
    "travel_transport": ("pnr", "ticket", "reference"), "automotive": ("vehicle", "reference", "policy"),
    "ecommerce_delivery": ("order", "reference", "ticket"), "courier_logistics": ("order", "reference", "ticket"),
    "government_services": ("reference", "ticket", "aadhaar_like"), "legal_police_fraud": ("reference", "ticket", "bank_account")}


class NotConfigured(RuntimeError):
    """A generation setting the owner has not decided yet (the config holds null)."""


class ReplyError(ValueError):
    """The model's reply cannot be turned into a script (not JSON, wrong shape, missing parts)."""


@dataclass(frozen=True)
class GenerationSettings:
    model: str
    temperature: float
    max_output_tokens: int
    max_retries: int


def render(template: str, values: dict[str, str]) -> str:
    out = template
    for key, value in values.items():
        out = out.replace("{{" + key + "}}", value)
    left = re.findall(r"\{\{(\w+)\}\}", out)
    if left:
        raise ReplyError(f"prompt placeholders left unfilled: {sorted(set(left))}")
    return out


def load_prompt(name: str, prompt_dir: Path = PROMPT_DIR) -> str:
    return (Path(prompt_dir) / name).read_text(encoding="utf-8")


def parse_json_object(text: str) -> dict[str, Any]:
    """The first JSON object in a model reply (code fences and chatter around it are ignored)."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ReplyError("the reply contains no JSON object")
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ReplyError(f"the reply is not valid JSON ({exc.msg} at character {exc.pos})") from exc
    if not isinstance(obj, dict):
        raise ReplyError("the reply is not a JSON object")
    return obj


def _feedback_block(issues: Sequence[str]) -> str:
    if not issues:
        return ""
    return "\nYour previous attempt was rejected. Fix every one of these and return the full JSON again:\n" + "\n".join(f"- {m}" for m in issues) + "\n"
