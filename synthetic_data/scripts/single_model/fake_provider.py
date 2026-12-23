"""A deterministic stand-in writer for smoke tests of bplus_run.py: no network, no model, no key.

    python scripts/single_model/bplus_run.py --provider scripts/single_model/fake_provider.py:build --similarity off ...

It reads the prompt the runner built (facts or fixed entities, the numbered entity list, the hard-case line, word target, disfluency and
delivery budgets, speaker gender) and returns one valid JSON reply. Every socket connect and urllib call in the process is replaced by a
function that raises, so a request leaving the machine fails the run loudly. It writes nothing outside the run directory.
"""
from __future__ import annotations

import hashlib
import json
import re
import socket
import urllib.request

from sdg.models import LLMRequest, LLMResponse
from sdg.providers import Providers

CALLS = {"n": 0}


def _no_network(*_a, **_k):
    raise AssertionError("fake_provider: a network call was attempted")


socket.socket.connect = _no_network  # type: ignore[method-assign]
socket.create_connection = _no_network  # type: ignore[assignment]
urllib.request.urlopen = _no_network  # type: ignore[assignment]

LIST_SURFACES = {
    "person_name": ("सुनीता शर्मा", "Sunita Sharma", "female"), "relation": ("बड़ा भाई", "elder brother", None),
    "organization": ("गुप्ता ट्रेडर्स", "Gupta Traders", None), "place": ("स्टेशन रोड", "Station Road", None),
    "event": ("सालाना जलसा", "annual function", None), "item_product": ("स्टील का डिब्बा", "steel box", None),
    "document_or_scheme": ("पक्की रसीद", "final receipt", None), "media_entity": ("सुबह का समाचार", "morning news", None),
}
FILL = ["आज सुबह से यही बात चल रही है।", "इसमें ज़्यादा देर नहीं लगनी चाहिए।", "सब कुछ पहले से तय हो चुका था।", "अब बस आपकी हाँ का इंतज़ार है।",
        "घर पर भी सब यही पूछ रहे हैं।", "कागज़ सारे मेरे पास रखे हुए हैं।", "बाकी बात शाम को आराम से करेंगे।", "रास्ते में भीड़ बहुत ज़्यादा थी।",
        "पिछली बार भी यही परेशानी हुई थी।", "उन्होंने भी यही बात दोहराई थी।", "हम लोग थोड़ी देर और रुक सकते हैं।", "इस बार कोई गलती नहीं होनी चाहिए।",
        "दफ़्तर में सबको इसकी खबर है।", "किसी और से पूछने का मन नहीं है।", "बात छोटी है पर ज़रूरी है।", "वहाँ का काउंटर जल्दी बंद हो जाता है।"]
SWAP = {"एक": "दो", "दो": "तीन", "तीन": "चार", "चार": "पाँच", "पाँच": "छह", "छह": "सात", "सात": "आठ", "आठ": "नौ", "नौ": "आठ", "दस": "बारह",
        "बीस": "तीस", "तीस": "चालीस", "चालीस": "पचास", "पचास": "साठ", "सौ": "हज़ार", "शून्य": "एक",
        "वन": "टू", "टू": "थ्री", "थ्री": "फोर", "फोर": "फाइव", "फाइव": "सिक्स", "सिक्स": "सेवन", "सेवन": "एट", "एट": "नाइन", "नाइन": "एट",
        "ज़ीरो": "वन", "टेन": "ट्वेल्व", "ट्वेंटी": "थर्टी", "थर्टी": "फोर्टी", "फोर्टी": "फिफ्टी", "फिफ्टी": "सिक्सटी"}


def _after(prompt: str, head: str) -> str | None:
    i = prompt.find(head)
    if i < 0:
        return None
    line = prompt[i + len(head):].split("\n", 2)
    return line[1] if len(line) > 1 else None


def _wrong(surface: str) -> str:
    words = surface.split()
    for k, w in enumerate(words):
        if w in SWAP:
            return " ".join(words[:k] + [SWAP[w]] + words[k + 1:])
    return surface


def reply_for(prompt: str) -> str:
    rows = []
    for head in ("Facts for this clip, chosen in advance", "Entities for this clip (already chosen"):
        raw = _after(prompt, head)
        if raw:
            rows = json.loads(raw)
            break
    facts_mode = "Facts for this clip" in prompt
    fixed_mode = "Entities for this clip (already chosen" in prompt
    ents = re.findall(r"^E(\d+) \[(\w+)\] (.*)$", prompt.split("@@CACHE@@")[-1], re.M)
    plan_entities = []
    m = re.search(r"Also choose (\d+) to (\d+) of the other", prompt)
    want_list = int(m.group(1)) if m else 0
    m2 = re.search(r"Entities needed: (\d+) to (\d+) distinct", prompt)
    if m2:  # the old path (no facts): pick list entities, plus value entities would need created values: use list ones only
        want_list = int(m2.group(1))
    counters: dict[str, int] = {}
    if not fixed_mode and m2:  # v11 options mode: value entities from their first "starting point" (the created-value path)
        for idx, typ, desc in ents:
            if len(plan_entities) >= max(1, want_list - 1):
                break
            sp = re.search(r"\| starting points: ([^/|]+)", desc)
            if sp and typ not in LIST_SURFACES:
                surf, _, gloss = sp.group(1).strip().partition(" = ")
                plan_entities.append({"ref": f"E{idx}", "type": typ, "created_surface": surf.strip(), "created_value": gloss.strip() or "the value said"})
                surf = surf.strip()
                counters[typ] = counters.get(typ, 0) + 1
                rows.append({"slot_id": f"{typ}_{counters[typ]}", "say": surf, "type": typ})
    if not fixed_mode:
        for idx, typ, _desc in ents:
            if len(plan_entities) >= want_list:
                break
            if typ in LIST_SURFACES:
                surf, gloss, gender = LIST_SURFACES[typ]
                if any(r.get("surface") == surf or r.get("say") == surf for r in rows):
                    continue
                item = {"ref": f"E{idx}", "type": typ, "created_surface": surf, "created_value": gloss}
                if gender:
                    item["person_gender"] = gender
                plan_entities.append(item)
                counters[typ] = counters.get(typ, 0) + 1
                rows.append({"slot_id": f"{typ}_{counters[typ]}", "say": surf, "type": typ})
    say = lambda r: r.get("say") or r.get("surface")  # noqa: E731
    sid_type = {r["slot_id"]: r.get("type") or r["slot_id"].rsplit("_", 1)[0] for r in rows}
    hard = (_after(prompt, "Hard case:") or "")
    hline = re.search(r"\nHard case: (.*)", prompt).group(1)
    target = re.search(r"Use the fact (\w+) for it", hline)
    target = target.group(1) if target else None
    male = "Speaker: male" in prompt
    words_target = int(re.search(r"About (\d+) words", prompt).group(1))
    dmin = int(re.search(r"Disfluencies: (\d+) to", prompt).group(1))
    lo_tags = int(re.search(r"use between (\d+) and", prompt).group(1))
    sentences = []

    def ent(r, variant=None):
        seg = {"kind": "entity", "slot_id": r["slot_id"], "t": say(r)}
        if variant:
            seg["variant"] = variant
        return seg

    used = set()
    kind = hline.split(".")[0]
    num_types = ("amount_inr", "count_or_ordinal", "quantity_unit", "percentage", "date", "time", "phone_number", "reference_id",
                 "otp_code", "pin_code")
    tgt = next((r for r in rows if r["slot_id"] == target), None) or next((r for r in rows if sid_type[r["slot_id"]] in num_types), None)
    if kind.startswith("Put one self-correction"):  # the wrong value must read differently: take the first fact whose words can be swapped
        tgt = next((r for r in ([tgt] if tgt else []) + rows if r and sid_type[r["slot_id"]] in num_types and _wrong(say(r)) != say(r)), None)
    if kind.startswith("Put one self-correction") and tgt:
        sentences.append({"segments": [{"kind": "text", "t": "वो"}, {"kind": "repair", "reparandum": [ent(tgt, "wrong") | {"t": _wrong(say(tgt))}],
                                                                       "edit": "नहीं", "repair": [ent(tgt)]}, {"kind": "text", "t": "ही सही है।"}]})
        used.add(tgt["slot_id"])
    elif kind.startswith("Put one condition") and tgt:
        if "NOT met" in hline:
            sentences.append({"segments": [{"kind": "condition", "relation": "if_then", "target_slot_id": tgt["slot_id"],
                                            "antecedent": [ent(tgt), {"kind": "text", "t": "वाली बात नहीं हुई,"}],
                                            "consequent": [{"kind": "text", "t": "इसलिए हम रुक गए।"}]}]})
        else:
            sentences.append({"segments": [{"kind": "condition", "relation": "if_then", "target_slot_id": tgt["slot_id"],
                                            "antecedent": [{"kind": "text", "t": "अगर"}, ent(tgt), {"kind": "text", "t": "वाली बात पक्की हो"}],
                                            "consequent": [{"kind": "text", "t": "तो हम आगे बढ़ेंगे।"}]}]})
        used.add(tgt["slot_id"])
    elif kind.startswith("Put one claim inside one negation"):
        neg = "negated" in hline.split("polarity")[1][:12]
        sentences.append({"segments": [{"kind": "negation", "polarity": "negated" if neg else "affirmed", "object_slot_id": None,
                                        "segments": [{"kind": "text", "t": "वो काम अभी तक नहीं हुआ" if neg else "वो काम पूरा हो चुका है"}]},
                                       {"kind": "text", "t": "।"}]})
    elif kind.startswith("approximate") and tgt:
        sentences.append({"segments": [{"kind": "text", "t": "बात"}, {"kind": "text", "t": "करीब"}, ent(tgt), {"kind": "text", "t": "की है।"}]})
        used.add(tgt["slot_id"])
    elif kind.startswith("refusal"):
        sentences.append({"segments": [{"kind": "text", "t": "नहीं, मुझे यह नहीं चाहिए, रहने दीजिए।"}]})
    elif kind.startswith("confirmation"):
        sentences.append({"segments": [{"kind": "text", "t": "हाँ, ठीक है, यह बिलकुल पक्का है।"}]})
    for r in rows:
        if r["slot_id"] in used:
            continue
        tail = "की बात है।" if words_target < 20 else "वाली बात भी शामिल है।"
        sentences.append({"segments": ([] if words_target < 20 else [{"kind": "text", "t": "इसमें"}]) + [ent(r), {"kind": "text", "t": tail}]})
    verb = "बता रहा हूँ" if male else "बता रही हूँ"
    seed = int(hashlib.sha256(prompt[-400:].encode()).hexdigest(), 16)
    opener = ("मैं आपको सीधी बात", "देखिए, एक ज़रूरी बात", "सुनिए, आज की बात", "जी, पहले यह बात")[seed % 4]
    if words_target >= 20 or not sentences:  # a short clip gets no opener
        sentences.insert(0, {"segments": [{"kind": "text", "t": f"{opener} {verb}।"}]})

    def count():
        n = 0
        for s in sentences:
            for g in s["segments"]:
                for k in ("t",):
                    if g.get(k):
                        n += len([w for w in re.split(r"\s+", g[k]) if re.search(r"[ऀ-ॿ]", w)])
                for k in ("segments", "antecedent", "consequent", "reparandum", "repair"):
                    for h in g.get(k) or []:
                        if h.get("t") and k != "reparandum":
                            n += len(h["t"].split())
                        elif h.get("t"):
                            n += len(h["t"].split())
        return n
    k = 0
    while count() < words_target * 0.85 and k < len(FILL):
        sentences.append({"segments": [{"kind": "text", "t": FILL[(seed + k) % len(FILL)]}]})
        k += 1
    for i in range(min(dmin, len(sentences))):
        sentences[i]["segments"].insert(0, {"kind": "disfluency", "type": "filled_pause", "t": "अ"})
    for i in range(min(lo_tags, len(sentences))):
        sentences[-1 - i]["segments"].insert(0, {"kind": "delivery", "tag": "<breath>"})
    out = {"plan": {"goal": "ask the listener to settle the matter", "moment": "a short call about the issue", "entities": plan_entities},
           "sentences": sentences, "speaker_gender_used": "male" if male else "female", "mode_used": "straight"}
    return json.dumps(out, ensure_ascii=False)


class FakeLLM:
    def complete(self, request: LLMRequest) -> LLMResponse:
        CALLS["n"] += 1
        return LLMResponse(text=reply_for(request.prompt), model="fake-writer", raw={"usage": {"cost": 0}})


class _Embed:
    model_name = "fake-embed"

    def embed(self, texts):
        return [[1.0] for _ in texts]


def build(config) -> Providers:  # noqa: ARG001 - same signature as scripts/llm_provider.py:build
    return Providers(llm=FakeLLM(), embedder=_Embed(), summary=lambda: f"{CALLS['n']} fake calls, 0 network calls")
