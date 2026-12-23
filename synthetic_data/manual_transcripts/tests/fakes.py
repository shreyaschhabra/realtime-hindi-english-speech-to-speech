"""Scripted stand-ins for the model, used by the writer tests. They read the machine-readable block in each prompt and answer with a reply
that is valid BY CONSTRUCTION, so the loops can be tested end to end without any provider, key or network."""
from __future__ import annotations

import json
import random
import re
from collections.abc import Callable

from recpipe.callcache import LLMRequest, LLMResponse
from recpipe.checks import tokens

BASE = ("बात घर काम समय लोग पैसा फिर अभी बहुत सब कुछ कहाँ कैसे क्यों जल्दी धीरे पास दूर रास्ता मदद चीज़ रोज़ हमेशा कभी सामने पीछे अंदर बाहर "
         "खाना पानी रात सुबह दुकान सड़क गाँव शहर बच्चा माँ दोस्त पड़ोसी ठीक सही ग़लत बड़ा छोटा नया पुराना साफ़ भारी हल्का").split()
VOCAB = [w + suffix for w in BASE for suffix in ("", "ों", "ीं", "ता")]


def block(prompt: str, name: str) -> dict:
    m = re.search(rf"<<<{name}\n(.*?)\n{name}>>>", prompt, re.S)
    assert m, f"no {name} block in the prompt"
    return json.loads(m.group(1))


def user_text(request: LLMRequest) -> str:
    return request.messages[-1]["content"]


def _words(rng: random.Random, n: int, avoid: str = "") -> str:
    pool = [w for w in VOCAB if not avoid or w[0] != avoid[0]]
    rng.shuffle(pool)
    out: list[str] = []
    for w in pool:
        if all(w[0] != o[0] for o in out):  # distinct first letters, so no run of four words can start alike
            out.append(w)
        if len(out) == n:
            break
    return " ".join(out)


def compose(spec: dict, attempt: int = 1) -> dict:
    """A transcript that satisfies every check for this spec: entity sentences, the phenomenon's own sentence, padding to the word range.
    Every sentence starts with its own random words so that no two clips repeat a sentence (a real writer is rejected when it does)."""
    rng = random.Random(f"{spec['clip_id']}/{attempt}")
    want = "चाहती हूँ" if spec["gender"] == "female" else "चाहता हूँ"
    ents = spec["entities"]
    ph = spec["phenomenon"]
    marker: dict = {"type": ph}
    sentences = [f"{_words(rng, 2)}, आपसे {_words(rng, 1)} बात करना {want}।"]
    for e in ents:
        sentences.append(f"{_words(rng, 1, e['surface'])}, {e['surface']}।")
    target = spec.get("target") or {}
    lead = _words(rng, 3)
    if ph == "negation":
        s = f"मैंने यह {_words(rng, 1)} काम नहीं किया था"
        marker["span"] = s
        sentences.append(f"{lead} {s}।")
    elif ph == "condition":
        s = f"अगर {target['surface']} नहीं आया, तो {_words(rng, 1)} मैं शिकायत करूँगा"
        marker["span"] = s
        sentences.append(f"{lead} {s}।")
    elif ph == "self_correction":
        ab = spec["abandoned"]["surface"]
        s = f"{ab} नहीं, मतलब {target['surface']}"
        marker.update(span=s, abandoned=ab, final=target["surface"])
        sentences.append(f"{lead} {s}।")
    elif ph == "refusal_or_confirmation":
        s = f"मैंने {_words(rng, 1)} मना कर दिया"
        marker["span"] = s
        sentences.append(f"{lead} {s}।")
    elif ph == "role_swap":
        people = [e["surface"] for e in ents if e["cls"] == "person"]
        s = f"मैंने {people[0]} को, {people[1]} के सामने {_words(rng, 1)} कुछ बताया था"
        marker.update(span=s, subject="मैंने", object=people[0], verb="बताया")
        sentences.append(f"{lead} {s}।")
    elif ph == "decisive_final_verb":
        stem = spec["stems"]["own"][0]
        s = f"{lead} मैंने कल अपना {_words(rng, 1)} काम जो मेरे नाम पर था, सुबह {_words(rng, 1)} {stem} दिया"
        marker.update(sentence=s + "।", pair_id=spec["verb_pair_id"], side=spec["verb_side"])
        sentences.append(s + "।")
    elif ph == "approximate_or_relative":
        marker["span"] = target["surface"]
        sentences.append(f"{lead}, मैं {target['surface']} का {_words(rng, 1)} इंतज़ाम करूँगा।")
    elif ph == "dictation":
        marker["span"] = target["surface"]
        sentences.append(f"{lead}, मेरा {_words(rng, 1)} नंबर लिख लीजिए, {target['surface']}।")
    elif ph == "question_vs_statement":
        s = f"{lead} क्या आप यह बात समझ गए"
        marker["span"] = s
        sentences.append(s + "?")
    else:
        marker["span"] = ""
    while len(tokens(" ".join(sentences))) < spec["word_target"]:
        sentences.append(_words(rng, 4) + ", " + _words(rng, 4) + "।")
    return {"text": " ".join(sentences), "entities": ents, "phenomenon": dict(marker)}


class Scripted:
    """Answers with a fixed list of replies, then keeps repeating the last one."""

    def __init__(self, replies: list[str], on_request: Callable[[LLMRequest], None] | None = None) -> None:
        self.replies = replies
        self.requests: list[LLMRequest] = []
        self.on_request = on_request

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        n = len(self.requests)
        return LLMResponse(text=self.replies[min(n, len(self.replies)) - 1])




class FakeSingleModel:
    """Answers a single-call prompt: reads the MENU and the CLIP blocks, chooses menu entries that satisfy each clip's constraints and composes a transcript
    that passes the checks. Retry prompts (listing REJECTED clips) get a fresh draw. ``break_clips`` makes the first answer for those clip ids invalid."""

    def __init__(self, break_clips: tuple[str, ...] = ()) -> None:
        self.calls = 0
        self.tries: dict[str, int] = {}
        self.break_clips = set(break_clips)
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        self.requests.append(request)
        text = request.messages[-1]["content"]
        menu = []
        for line in re.split(r"\n\n?(?:EARLIER CLIPS|CLIPS)", text.split("MENU (surface | kind)\n")[1])[0].splitlines():
            ref, surface, kind = [p.strip() for p in line.split("|", 2)]
            menu.append({"ref": ref, "surface": surface, "kind": kind, "cls": kind.split(" ")[0].rstrip(",")})
        clips = []
        for block_text in re.split(r"\n\n(?=CLIP )", text.split("\nCLIPS\n")[1].split("\nThe clip below was rejected")[0].strip()):
            cid = re.match(r"CLIP (\S+)", block_text).group(1)
            self.tries[cid] = self.tries.get(cid, 0) + 1
            clips.append(self._clip(cid, block_text, menu))
        return LLMResponse(text=json.dumps({"clips": clips}, ensure_ascii=False))

    def _clip(self, cid: str, b: str, menu: list[dict]) -> dict:
        rng = random.Random(f"{cid}/{self.tries[cid]}")
        n = int(re.search(r"EXACTLY (\d+) from the menu", b).group(1))
        word_min, word_max = (int(x) for x in re.search(r"Length: (\d+) to (\d+) words", b).groups())
        word_target = int(re.search(r"aim for (\d+)", b).group(1))
        ph = re.search(r"Hard part: (\w+) \(", b).group(1)
        style = re.search(r"digit style (\w+)\.", b)
        gender = "female" if "Speaker: woman" in b else "male"
        pool = [m for m in menu if m["cls"] != "phone" and m["cls"] != "account_id" or style and f"digit style {style.group(1)}" in m["kind"]]
        wrong = re.search(r"WRONG value to say first \(an amount\): (.+?)\. The right", b)
        chosen: list[dict] = []

        def take(pred) -> None:
            for m in rng.sample(pool, len(pool)):
                if m not in chosen and pred(m):
                    chosen.append(m)
                    return
            raise AssertionError(f"fake model cannot satisfy {cid}")

        if style:
            take(lambda m: m["cls"] in ("phone", "account_id") and (ph != "dictation" or m["cls"] in ("phone", "account_id")))
        if ph == "role_swap":
            take(lambda m: m["cls"] == "person")
            take(lambda m: m["cls"] == "person")
        elif "Needs a person or an organisation" in b:
            take(lambda m: m["cls"] in ("person", "org"))
        if ph == "self_correction":
            take(lambda m: m["cls"] == "amount" and "[approximate]" not in m["kind"])
        if ph == "approximate_or_relative":
            take(lambda m: "[approximate]" in m["kind"])
        cap = max(1, n // 2)
        if not any(m["cls"] in ("amount", "number", "date", "time", "phone", "account_id") for m in chosen):
            take(lambda m: m["cls"] in ("amount", "number", "date", "time") and "[approximate]" not in m["kind"])
        while len(chosen) < n:
            counts = {c: sum(1 for m in chosen if m["cls"] == c) for c in {m["cls"] for m in menu}}
            seen = {m["cls"] for m in chosen}
            want_new = len(seen) < 3
            take(lambda m: counts[m["cls"]] < cap and (not want_new or m["cls"] not in seen) and "[approximate]" not in m["kind"] and m["cls"] not in ("person",) or  # noqa: B023
                 counts[m["cls"]] < cap and m["cls"] == "person" and not want_new)  # noqa: B023
        if not any(m["cls"] in ("amount", "number", "date", "time", "phone", "account_id") for m in chosen):
            raise AssertionError("no numeric entity")
        ents = [{"cls": m["cls"], "surface": m["surface"]} for m in chosen]
        spec: dict = {"clip_id": cid, "gender": gender, "word_target": max(word_target, word_min + 5), "entities": ents, "phenomenon": ph}
        if ph == "self_correction":
            final = next(m for m in chosen if m["cls"] == "amount" and "[approximate]" not in m["kind"])
            spec["target"], spec["abandoned"] = {"surface": final["surface"]}, {"surface": wrong.group(1)}
        elif ph == "dictation":
            spec["target"] = {"surface": next(m for m in chosen if m["cls"] in ("phone", "account_id"))["surface"]}
        elif ph == "approximate_or_relative":
            spec["target"] = {"surface": next(m for m in chosen if "[approximate]" in m["kind"])["surface"]}
        elif ph == "condition":
            spec["target"] = {"surface": next(m for m in chosen if m["cls"] in ("amount", "number", "date", "time", "phone", "account_id"))["surface"]}
        elif ph == "decisive_final_verb":
            stems = re.search(r"built on one of the stems (\[.*?\])", b).group(1)
            spec["stems"] = {"own": json.loads(stems.replace("'", '"'))}
            spec["verb_pair_id"] = re.search(r"Verb pair (\S+):", b).group(1)
            spec["verb_side"] = re.search(r"\(side (\w)\)", b).group(1)
        done = compose(spec, self.tries[cid])
        done["text"] = done["text"]
        if cid in self.break_clips and self.tries[cid] == 1:
            done["text"] = done["text"] + " कुल 500 रुपये।"
        return {"clip_id": cid, "goal": "wants the matter settled", "moment": "on a phone call", "entities": [m["ref"] for m in chosen], "text": done["text"], "phenomenon": done["phenomenon"]}

