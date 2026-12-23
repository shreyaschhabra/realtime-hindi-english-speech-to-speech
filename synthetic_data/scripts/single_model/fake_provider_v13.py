"""Fake writer for prompt v13 (no network, no model, no key): takes the v10 fake's JSON reply and writes it back as the v13 markdown reply,
so a run exercises the markdown parser and every gate with no model call. Importing fake_provider installs its no-network blockers.

    python scripts/single_model/bplus_run.py --provider scripts/single_model/fake_provider_v13.py:build --similarity off ...
(the config's prompts.writer must be writer_single_v13.md)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_provider as FP  # noqa: E402  (installs the no-network patches)
import fake_provider_v10 as F10  # noqa: E402
from sdg.models import LLMRequest, LLMResponse  # noqa: E402
from sdg.providers import Providers  # noqa: E402


def _leaf(g: dict, sep: str = " ") -> str:
    k = g.get("kind")
    if k == "text":
        return g["t"]
    if k == "entity":
        return "{%s|%s}" % (g["slot_id"], g["t"])
    if k == "disfluency":
        return "[%s: %s]" % (g["type"], g["t"])
    if k == "delivery":
        return g["tag"]
    if k == "repair":
        return "(repair: %s | %s | %s)" % (sep.join(_leaf(x) for x in g["reparandum"]), g.get("edit") or "-", sep.join(_leaf(x) for x in g["repair"]))
    if k == "negation":
        return "(%s: %s | %s)" % ("not" if g["polarity"] == "negated" else "is", g.get("object_slot_id") or "-", sep.join(_leaf(x) for x in g["segments"]))
    if k == "condition":
        return "(%s: %s | %s | %s)" % ("if" if g["relation"] == "if_then" else "unless", g["target_slot_id"],
                                       sep.join(_leaf(x) for x in g["antecedent"]), sep.join(_leaf(x) for x in g["consequent"]))
    return ""


def to_markdown(obj: dict) -> str:
    plan = obj.get("plan") or {}
    ents = []
    for e in plan.get("entities") or []:
        if e.get("catalog_id"):
            ents.append("%s | %s" % (e["ref"], e["catalog_id"]))
        elif e.get("created_surface"):
            row = "%s | %s | %s" % (e["ref"], e["created_surface"], e.get("created_value") or "x")
            ents.append(row + (" | " + e["person_gender"] if e.get("person_gender") else ""))
        else:
            ents.append(e["ref"])
    clip = "\n".join(" ".join(_leaf(g) for g in s["segments"]) for s in obj["sentences"])
    return "## Plan\ngoal: %s\nmoment: %s\n\n## Entities\n%s\n\n## Clip\n%s\n" % (
        plan.get("goal") or "x", plan.get("moment") or "x", "\n".join(ents) or "none", clip)


def reply_for(prompt: str) -> str:
    # the v10 fake reads the v12 wording of the hesitation line; v13 words it as a guide
    old = prompt.replace("Hesitations (a guide, about ", "Disfluencies: ").replace("), types that suit this person:", ", of these types:")
    # v13 lays the parameters out as markdown bullets and a Hard part heading; give the v10 fake's regexes the old line shapes
    old = re.sub(r"^- (?=(?:Length|Disfluencies|Hesitations|Delivery tags|Codes))", "", old, flags=re.M)
    old = re.sub(r"## Hard part\r?\n\r?\n?", "Hard part: ", old)
    # v13 states no entity counts; give the v10 fake's regexes the numbers they look for
    old = old.replace("You may also pick or create some of these if the story needs them (none is required)", "Also name 1 to 2 of these")
    old = old.replace("Pick the entities the story needs from this list (at least one)", "Choose 1 to 3 entities from this list")
    return to_markdown(json.loads(F10.reply_for(old)))


class FakeLLM:
    def complete(self, request: LLMRequest) -> LLMResponse:
        FP.CALLS["n"] += 1
        return LLMResponse(text=reply_for(request.prompt), model="fake-writer-v13", raw={"usage": {"cost": 0}})


def build(config) -> Providers:  # noqa: ARG001
    return Providers(llm=FakeLLM(), embedder=FP._Embed(), summary=lambda: f"{FP.CALLS['n']} fake calls, 0 network calls")
