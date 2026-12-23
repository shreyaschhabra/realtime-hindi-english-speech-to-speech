"""Fake writer for prompt v10 (no network, no model, no key): reads the v10 clip block, restates it in the v8 markers that
fake_provider.reply_for understands, and adds plan.draft (the plain text of the segments). Importing fake_provider also installs its
socket / urllib blockers, so any network attempt fails the run.

    python scripts/single_model/bplus_run.py --provider scripts/single_model/fake_provider_v10.py:build --similarity off ...
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_provider as FP  # noqa: E402  (installs the no-network patches)
from sdg.models import LLMRequest, LLMResponse  # noqa: E402
from sdg.providers import Providers  # noqa: E402


def _v8_view(prompt: str) -> str:
    if "THE CLIP" not in prompt:  # a v8 prompt (SDG_V10=0): hand it over unchanged
        return prompt
    tail = prompt.split("@@CACHE@@")[-1]
    out = []
    rows = [{"slot_id": m.group(1), "say": m.group(2), "type": m.group(1).rsplit("_", 1)[0]}
            for m in re.finditer(r'^- (\w+_\d+): "(.*?)" \(', tail, re.M)]
    if rows:
        out.append("Facts for this clip, chosen in advance (v10)\n" + json.dumps(rows, ensure_ascii=False))
    m = re.search(r"Also name (\d+) to (\d+) of these", tail)
    if m:
        out.append(f"Also choose {m.group(1)} to {m.group(2)} of the other")
    m = re.search(r"Choose (\d+) to (\d+) entities from this list", tail)
    if m:
        out.append(f"Entities needed: {m.group(1)} to {m.group(2)} distinct")
    i = tail.find("Entities for this clip (already chosen")
    if i >= 0:
        out.append(tail[i:])
    male = re.search(r"^You are .*?: a man,", tail, re.M) is not None
    out.append("Speaker: " + ("male" if male else "female"))
    out.append("About %s words" % re.search(r"about (\d+) words", tail).group(1))
    out.append("Disfluencies: %s to" % re.search(r"Disfluencies: (\d+) to", tail).group(1))
    out.append("use between %s and" % re.search(r"Delivery tags: (\d+) to", tail).group(1))
    hard = re.search(r"\nHard part: (.*)", tail).group(1)
    ents = "\n".join(re.findall(r"^E\d+ \[\w+\] .*$", tail, re.M))
    return "@@CACHE@@\n" + ents + "\n" + "\n".join(out) + "\nHard case: " + hard + "\n" + tail[-400:]


def _text(segs) -> list[str]:
    words = []
    for g in segs:
        if g.get("kind") in ("text", "entity", "disfluency"):
            words.append(g["t"])
        for k in ("segments", "reparandum", "repair", "antecedent", "consequent"):
            if isinstance(g.get(k), list):
                words += _text(g[k])
        if g.get("kind") == "repair" and g.get("edit"):
            pass
    return words


def reply_for(prompt: str) -> str:
    obj = json.loads(FP.reply_for(_v8_view(prompt)))
    obj["plan"]["draft"] = " ".join(" ".join(_text(s["segments"])) for s in obj["sentences"])
    obj.pop("speaker_gender_used", None)
    obj.pop("mode_used", None)
    return json.dumps(obj, ensure_ascii=False)


class FakeLLM:
    def complete(self, request: LLMRequest) -> LLMResponse:
        FP.CALLS["n"] += 1
        return LLMResponse(text=reply_for(request.prompt), model="fake-writer-v10", raw={"usage": {"cost": 0}})


def build(config) -> Providers:  # noqa: ARG001
    return Providers(llm=FakeLLM(), embedder=FP._Embed(), summary=lambda: f"{FP.CALLS['n']} fake calls, 0 network calls")
