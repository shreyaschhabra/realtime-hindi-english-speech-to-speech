"""The single-call writer: one model call writes the four clips of one scenario (the design of PR 101 applied to the manual-transcript plan).

Code decides what code can decide exactly: the plan (speaker, listener, length, entity count, hard part, digit style, position), the
numbered menu of entity values with their exact spoken surfaces (so spelling, name caps and never-reused digit strings stay under the
ledger), the wrong value of a self-correction and the verb side of a decisive sentence. The model decides what only it can: which menu entries
each clip carries, what the speaker wants, and the words. After the call, every clip goes through the transcript checks and the overlap
index; only failed clips are asked for again, with the reasons and their previous reply, at most ``max_script_retries`` times.

Calls go through the call archive, so a rerun in the same folder repeats nothing. Accepted clips, attempts and rejects are appended to JSONL
files as each scenario finishes, so a long run can be inspected while it goes and resumed after a stop.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from recpipe.callcache import CachingLLM, CallArchive, LLMClient, LLMRequest
from recpipe.checks import ClipSpec, ExpectedEntity, Issue, Marker, Script, ScriptEntity, TranscriptChecker, tokens
from recpipe.config import PipelineConfig
from recpipe.lexicon import Lexicons
from recpipe.overlap import OverlapIndex, _mask, check_item
from recpipe.planner import ClipSlot, ScenarioPlan
from recpipe.taxonomy import Taxonomy
from recpipe.prompting import (ACCOUNT_BY_DOMAIN, PROMPT_DIR, GenerationSettings, NotConfigured, ReplyError, load_prompt, parse_json_object, render)
from recpipe.values import Value, ValueFactory, approx_surface

TEMPLATE = "writer_single_v2.md"
SEPARATOR = "=====VARIABLE=====\n"
AGE_TEXT = {"age_18_30": "18 to 30 years old", "age_31_50": "31 to 50 years old", "age_51_plus": "over 50 years old"}
TECH_TEXT = {"low": "not comfortable with technology (unsure of terms, explains in their own words)", "medium": "reasonably comfortable with phones and apps",
             "high": "comfortable with technology (uses the terms confidently)"}
MIX_TEXT = {"low": "mostly Hindi, only a few English nouns", "medium": "Hindi with English nouns and short phrases mixed in",
            "high": "Hinglish: English phrases or whole clauses mixed in freely, always in Devanagari"}
REGISTER_TEXT = {"casual": "casual (friendly, everyday)", "formal": "formal (polite, respectful, still spoken)"}
LISTENER_TEXT = {"service_agent": "a service agent (bank, telecom, delivery, helpdesk)", "official_or_shop": "an official or a shopkeeper",
                 "family_or_friend": "a family member or friend"}
OPENINGS = (("starts straight with the problem or the news, no greeting", 0.20), ("starts with a short greeting or acknowledgment and then the matter", 0.12),
            ("starts with a question to the listener", 0.15), ("starts in the middle of the story with what happened", 0.18),
            ("starts with a request or an instruction", 0.12), ("starts by referring to an earlier call, visit or document", 0.10),
            ("starts with a feeling or reaction (worry, relief, irritation)", 0.08), ("starts with the main number, date or amount", 0.05))
POSITION_TEXT = {"early": "the first third", "mid": "the middle third", "late": "the last third"}
OTP_PIN_MENU_EVERY = 30  # one scenario in thirty is offered an OTP or PIN, so the set stays far below its 3 % cap


# ------------------------------------------------------------------ the menu
@dataclass(frozen=True)
class MenuItem:
    ref: str
    value: Value
    tag: str = ""  # '' or 'approximate'

    @property
    def surface(self) -> str:
        return self.value.surface if not self.tag else self.value.attrs["approx"]

    @property
    def kind(self) -> str:
        v = self.value
        if v.cls == "person":
            return f"person, {'woman' if v.attrs['gender'] == 'f' else 'man'}"
        if v.cls in ("phone", "account_id"):
            return f"{v.cls} ({v.subform}), digit style {v.attrs['style']}"
        extra = " [approximate]" if self.tag else ""
        return f"{v.cls} ({v.subform}){extra}"


@dataclass
class Menu:
    scenario_id: str
    items: list[MenuItem]
    wrong_value: Value | None  # for a self-correction clip: said first, then corrected
    wrong_clip: str | None

    def by_ref(self) -> dict[str, MenuItem]:
        return {i.ref: i for i in self.items}

    def block(self) -> str:
        return "\n".join(f"{i.ref} | {i.surface} | {i.kind}" for i in self.items)


def verb_side(scenario_id: str, slot: ClipSlot) -> str:
    return random.Random(f"{scenario_id}/{slot.clip_id}/side").choice("ab")


def build_menu(sc: ScenarioPlan, slots: Sequence[ClipSlot], factory: ValueFactory, occupation_far: bool, lex: Lexicons) -> Menu:
    """Draw the numbered entity menu of one scenario. Draw order is fixed, so menus are reproducible when built in scenario order."""
    d = sc.domain
    key = lambda name: f"{sc.scenario_id}/{name}"  # noqa: E731
    draws: list[tuple[Value, str]] = []

    def add(cls: str, subform: str, name: str, tag: str = "", _depth: int = 0, **kw: Any) -> Value:
        v = factory.draw(cls, subform, key=key(name), domain=d, **kw)
        if tag == "approximate":
            approx = approx_surface(v)
            if approx is None:
                return add(cls, subform, name + "x", tag, _depth + 1, **kw)
            v = Value(v.cls, v.subform, v.surface, v.canonical, {**v.attrs, "approx": approx})
        shown = v.attrs["approx"] if tag else v.surface
        if shown in {x.attrs["approx"] if t else x.surface for x, t in draws}:
            if _depth < 30:
                return add(cls, subform, name + "x", tag, _depth + 1, **kw)  # two entries that read the same would be ambiguous inside one clip
            return v  # this kind has too few distinct spoken forms: the menu simply offers one fewer
        draws.append((v, tag))
        return v

    for i, g in enumerate("fmfmfm"):
        add("person", "full", f"person{i}", gender=g)
    for i, sub in enumerate(("company", "company", "public", "public")):
        add("org", sub, f"org{i}")
    for i in range(3):
        add("place", "town", f"town{i}", allow_non_hindi_region=occupation_far and i == 0)
    add("place", "landmark", "landmark")
    for i in range(4):
        add("product", "generic", f"product{i}")
    for i, kind in enumerate(("small", "medium", "medium", "large")):
        add("amount", "rupees", f"amount{i}", kind=kind)
    add("amount", "rupees", "amount_approx0", "approximate", kind="medium")
    add("amount", "rupees", "amount_approx1", "approximate", kind="small")
    for sub in ("count", "quantity_unit", "percentage", "ordinal"):
        add("number", sub, f"number_{sub}")
    for sub in ("absolute", "absolute", "relative", "relative"):
        add("date", sub, f"date_{len(draws)}")
    for sub in ("clock", "clock", "relative", "duration", "deadline"):
        add("time", sub, f"time_{len(draws)}")
    accounts = ACCOUNT_BY_DOMAIN.get(d, ("reference", "bank_account", "ticket"))
    styles = sorted({s.digit_style for s in slots if s.digit_string and s.digit_style})
    for style in styles:
        add("phone", "mobile_10_digit", f"phone_{style}", digit_style=style)
        add("phone", "mobile_10_digit", f"phone2_{style}", digit_style=style)
        for j, sub in enumerate(accounts[:2]):
            add("account_id", sub, f"acct{j}_{style}", digit_style=style)
        add("account_id", accounts[2] if len(accounts) > 2 else accounts[0], f"acct2_{style}", digit_style=style)
    if styles and int(sc.scenario_id.rsplit("-", 1)[1]) % OTP_PIN_MENU_EVERY == 0:
        add("account_id", random.Random(key("otp")).choice(("otp", "pin")), "otp", digit_style=styles[0])
    order = random.Random(key("order"))
    shuffled = list(draws)
    order.shuffle(shuffled)  # a stable but mixed order, so position in the menu does not hint at a kind
    items = [MenuItem(f"E{i + 1:02d}", v, tag) for i, (v, tag) in enumerate(shuffled)]
    wrong, wrong_clip = None, None
    corr = next((s for s in slots if s.phenomenon == "self_correction"), None)
    if corr is not None:
        shown = {i.surface for i in items}
        for attempt in range(50):
            wrong = factory.draw("amount", "rupees", key=key(f"wrong{attempt}"), domain=d, kind="medium")
            if wrong.surface not in shown:
                break
        wrong_clip = corr.clip_id
    return Menu(sc.scenario_id, items, wrong, wrong_clip)


# ------------------------------------------------------------------ the prompt
def _slot_block(sl: ClipSlot, menu: Menu, cfg: PipelineConfig, tax: Taxonomy, lex: Lexicons, sc: ScenarioPlan) -> str:
    moment = next(m for m in tax.moment_types if m.id == sl.moment)
    phen = next(p for p in tax.phenomena if p.id == sl.phenomenon)
    lines = [f"CLIP {sl.clip_id}",
             f"- Speaker: {'woman' if sl.gender == 'female' else 'man'}, {AGE_TEXT[sl.age_band]}, {TECH_TEXT[sl.tech_familiarity]}. Register: {REGISTER_TEXT[sl.speech_register]}. "
             f"Mixing: {MIX_TEXT[sl.code_mix]}.",
             f"- Talking to: {LISTENER_TEXT[sl.listener]}.",
             f"- Moment this clip captures: {moment.label}.",
             f"- Length: {sl.word_min} to {sl.word_max} words (aim for {sl.word_target}); about {sl.target_s:g} seconds read aloud.",
             f"- Entities: EXACTLY {sl.entity_count} from the menu."]
    if sl.digit_string:
        lines.append(f"- Needs a digit string: include a phone or account entry in digit style {sl.digit_style}.")
    if sl.person_or_org:
        lines.append("- Needs a person or an organisation among its entities.")
    rng = random.Random(f"{sl.clip_id}/opening")
    lines.append(f"- Opening: {rng.choices([o for o, _ in OPENINGS], [w for _, w in OPENINGS])[0]}.")
    lines.append(f"- Hard part: {phen.id} ({phen.label})." + (f" Put it in {POSITION_TEXT[sl.position]} of the clip." if sl.position else ""))
    if sl.phenomenon == "self_correction" and menu.wrong_value is not None and menu.wrong_clip == sl.clip_id:
        lines.append(f"- The WRONG value to say first (an amount): {menu.wrong_value.surface}. The right value must be a different amount entity from the menu.")
    if sl.phenomenon == "decisive_final_verb" and sc.verb_pair_id:
        pair = next(p for p in lex.verb_pairs if p.id == sc.verb_pair_id)
        side = verb_side(sc.scenario_id, sl)
        own, other = (pair.a, pair.b) if side == "a" else (pair.b, pair.a)
        lines.append(f"- Verb pair {pair.id}: this clip ends on the verb meaning \"{own.gloss}\" (side {side}), built on one of the stems {list(own.stems)}; "
                     f"never use the opposite verb \"{other.gloss}\" (stems {list(other.stems)}) in that sentence. \"pair_id\": \"{pair.id}\", \"side\": \"{side}\".")
    return "\n".join(lines)


def earlier_block(done: Sequence[tuple[ClipSlot, Script, str, str]]) -> str:
    if not done:
        return ""
    lines = ["", "EARLIER CLIPS OF THIS STORY (already written; this clip must be different):"]
    for sl, script, goal, moment in done:
        lines.append(f"- {sl.clip_id}: wanted: {goal}; moment: {moment}; entities used: " + ", ".join(e.surface for e in script.entities))
    return "\n".join(lines) + "\n"


def build_request(sc: ScenarioPlan, slots: Sequence[ClipSlot], menu: Menu, cfg: PipelineConfig, tax: Taxonomy, lex: Lexicons, settings: GenerationSettings,
                  session: str, prompt_dir: Path = PROMPT_DIR, retry: dict[str, tuple[str, list[str]]] | None = None, earlier: str = "") -> LLMRequest:
    rt = cfg.reader_text
    static, variable = load_prompt(TEMPLATE, prompt_dir).split(SEPARATOR)
    english = ", ".join(f"{en}={hi}" for en, hi in sorted(lex.english_words.items()))
    system = render(static, {"english_words": english, "max_sentence_words": str(rt.max_sentence_words), "max_number_run": str(rt.max_consecutive_number_words),
                             "max_unbroken_seconds": f"{rt.max_unbroken_sentence_seconds:g}"})
    domain = next(x for x in tax.domains if x.id == sc.domain)
    situation = next(x for x in tax.situation_types if x.id == sc.situation_type)
    pair_line = ""
    if sc.verb_pair_id:
        pair = next(p for p in lex.verb_pairs if p.id == sc.verb_pair_id)
        pair_line = f"Verb pair for this scenario's decisive sentences: {pair.a.gloss} versus {pair.b.gloss}."
    todo = [s for s in sorted(slots, key=lambda s: s.clip_index) if retry is None or s.clip_id in retry]
    retry_block = ""
    if retry:
        parts = ["The clip below was rejected. Write it again (same JSON format, same clip_id), fixing every listed problem and changing nothing else about the plan."]
        for s in todo:
            previous, problems = retry[s.clip_id]
            parts.append(f"REJECTED {s.clip_id}. Problems:\n" + "\n".join(f"- {p}" for p in problems) + f"\nYour previous reply for it:\n{previous}")
        retry_block = "\n\n".join(parts)
    user = render(variable, {"scenario_id": sc.scenario_id, "domain_label": domain.label, "domain_topics": domain.topics, "situation_label": situation.label,
                             "occupation": sc.occupation.replace("_", " "), "verb_pair_line": pair_line, "menu_block": menu.block(), "earlier_block": earlier,
                             "clips_block": "\n\n".join(_slot_block(s, menu, cfg, tax, lex, sc) for s in todo), "retry_block": retry_block})
    params: dict[str, Any] = {"temperature": settings.temperature, "max_tokens": settings.max_output_tokens, "session_id": session}
    if cfg.generation.reasoning_max_tokens:
        params["reasoning"] = {"max_tokens": cfg.generation.reasoning_max_tokens}
    return LLMRequest(model=settings.model, messages=({"role": "system", "content": system}, {"role": "user", "content": user}), params=params,
                      purpose=f"scenario {sc.scenario_id}" + (" retry" if retry else ""))


# ------------------------------------------------------------------ reading the reply and the gates
def parse_reply(text: str) -> dict[str, dict[str, Any]]:
    obj = parse_json_object(text)
    clips = obj.get("clips")
    if not isinstance(clips, list):
        raise ReplyError('the reply needs a "clips" list')
    return {c["clip_id"]: c for c in clips if isinstance(c, dict) and isinstance(c.get("clip_id"), str)}


def _entity_for(item: MenuItem) -> ScriptEntity:
    return ScriptEntity(cls=item.value.cls, surface=item.surface)


_SPACE_BEFORE_MARK = re.compile(r"\s+([।?!])")


def clean(text: str) -> str:
    """Spacing only: no space before a sentence-final mark, single spaces, trimmed. Words are never touched."""
    return re.sub(r"[ \t]+", " ", _SPACE_BEFORE_MARK.sub(r"\1", text)).strip()


class PhraseLedger:
    """Set-wide repetition limits the pairwise overlap check cannot see: how many accepted clips share a clip opening or a five-word phrase."""

    def __init__(self, opening_max: int = 5, phrase_max: int = 20) -> None:
        self.opening_max, self.phrase_max = opening_max, phrase_max
        self.openings: Counter[str] = Counter()
        self.phrases: Counter[str] = Counter()

    @staticmethod
    def _keys(text: str, surfaces: Sequence[str]) -> tuple[str, set[str]]:
        toks = tokens(_mask(text, surfaces))
        grams = {" ".join(toks[i:i + 5]) for i in range(len(toks) - 4)}
        return " ".join(toks[:3]), {g for g in grams if "ENT" not in g.split()}  # a frame around a masked entity ("ENT ने कहा था ENT") is ordinary syntax, not a copied phrase

    def problems(self, text: str, surfaces: Sequence[str]) -> list[str]:
        opening, grams = self._keys(text, surfaces)
        out = []
        if self.openings[opening] >= self.opening_max:
            out.append(f"repeat_opening: the opening {opening!r} is already used by {self.openings[opening]} clips; start differently")
        worn = sorted((g for g in grams if self.phrases[g] >= self.phrase_max), key=lambda g: -self.phrases[g])[:2]
        out += [f"repeat_phrase: the phrase {g!r} is already in {self.phrases[g]} clips; say it another way" for g in worn]
        return out

    def add(self, text: str, surfaces: Sequence[str]) -> None:
        opening, grams = self._keys(text, surfaces)
        self.openings[opening] += 1
        self.phrases.update(grams)


def make_spec_and_script(sl: ClipSlot, reply: dict[str, Any], menu: Menu, sc: ScenarioPlan) -> tuple[ClipSpec, Script, list[Issue]]:
    """Turn one clip's reply into the objects the transcript checker takes; menu problems come back as issues."""
    issues: list[Issue] = []

    def err(code: str, message: str) -> None:
        issues.append(Issue(code=code, severity="error", message=message))

    refs = reply.get("entities")
    if not isinstance(refs, list) or not all(isinstance(r, str) for r in refs):
        raise ReplyError('"entities" must be a list of menu numbers such as ["E03", "E11"]')
    by_ref = menu.by_ref()
    unknown = [r for r in refs if r not in by_ref]
    if unknown:
        err("menu_ref", f"entities {unknown} are not in the menu")
    if len(set(refs)) != len(refs):
        err("menu_ref", "an entity is listed twice")
    chosen = [by_ref[r] for r in dict.fromkeys(refs) if r in by_ref]
    for item in chosen:
        if item.value.cls in ("phone", "account_id") and sl.digit_style and item.value.attrs.get("style") != sl.digit_style:
            err("menu_style", f"{item.ref} is in digit style {item.value.attrs.get('style')}, the clip needs {sl.digit_style}")
    if not isinstance(reply.get("text"), str) or not isinstance(reply.get("phenomenon"), dict):
        raise ReplyError('a clip needs "text" (string) and "phenomenon" (object)')
    try:
        marker = Marker(**{k: v for k, v in reply["phenomenon"].items() if v is not None})
    except (ValidationError, TypeError) as exc:
        raise ReplyError(f"the phenomenon object is malformed: {exc}") from exc
    entities = tuple(_entity_for(i) for i in chosen)
    surfaces = {e.surface: e for e in entities}
    target, abandoned = None, None
    if sl.phenomenon == "self_correction":
        if marker.final in surfaces:
            target = ExpectedEntity(cls=surfaces[marker.final].cls, surface=marker.final)
        if menu.wrong_value is not None and menu.wrong_clip == sl.clip_id:
            abandoned = ExpectedEntity(cls="amount", surface=menu.wrong_value.surface)
    elif sl.phenomenon in ("dictation", "approximate_or_relative", "condition"):
        hit = next((e for e in entities if marker.span and e.surface in marker.span and (sl.phenomenon != "dictation" or e.cls in ("phone", "account_id"))), None)
        if hit is not None:
            target = ExpectedEntity(cls=hit.cls, surface=hit.surface)
    if sl.phenomenon == "approximate_or_relative" and target is None and not any(i.tag for i in chosen):
        pass  # the checker's own approximation cue rule still applies
    spec = ClipSpec(slot=sl, entities=tuple(ExpectedEntity(cls=e.cls, surface=e.surface) for e in entities), verb_pair_id=sc.verb_pair_id if sl.phenomenon == "decisive_final_verb" else None,
                    verb_side=verb_side(sc.scenario_id, sl) if sl.phenomenon == "decisive_final_verb" else None, target=target, abandoned=abandoned)
    marker = marker.model_copy(update={k: clean(v) for k in ("span", "sentence") if isinstance(v := getattr(marker, k), str)})
    script = Script(clip_id=sl.clip_id, text=clean(reply["text"]), entities=entities, phenomenon=marker)
    return spec, script, issues


@dataclass(frozen=True)
class Attempt:
    number: int
    ok: bool
    messages: tuple[str, ...]


@dataclass
class ClipResult:
    clip_id: str
    script: Script | None = None
    spec: ClipSpec | None = None
    goal: str = ""
    moment: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    attempts: list[Attempt] = field(default_factory=list)
    last_reply: str = ""

    @property
    def ok(self) -> bool:
        return self.script is not None


def run_scenario(client: LLMClient, settings: GenerationSettings, sc: ScenarioPlan, slots: Sequence[ClipSlot], menu: Menu, cfg: PipelineConfig, tax: Taxonomy,
                 lex: Lexicons, checker: TranscriptChecker, index: OverlapIndex, lock: threading.Lock, session: str, prompt_dir: Path = PROMPT_DIR,
                 phrases: PhraseLedger | None = None) -> dict[str, ClipResult]:
    """One call per clip, in clip order. The scenario header and menu are the same text in every call of the scenario, so the provider can cache them;
    each later call also lists what the earlier accepted clips of the story wanted and used."""
    results: dict[str, ClipResult] = {}
    done: list[tuple[ClipSlot, Script, str, str]] = []
    for sl in sorted(slots, key=lambda s: s.clip_index):
        res = results[sl.clip_id] = ClipResult(sl.clip_id)
        retry: dict[str, tuple[str, list[str]]] | None = None
        for n in range(1, settings.max_retries + 2):
            request = build_request(sc, [sl], menu, cfg, tax, lex, settings, session, prompt_dir, retry, earlier_block(done))
            try:
                reply = parse_reply(client.complete(request).text).get(sl.clip_id)
                problems = [] if reply is not None else ["no reply for this clip_id"]
            except ReplyError as exc:
                reply, problems = None, [str(exc)]
            if reply is not None:
                res.last_reply = json.dumps(reply, ensure_ascii=False)
                try:
                    spec, script, issues = make_spec_and_script(sl, reply, menu, sc)
                    problems = [f"{i.code}: {i.message}" for i in issues]
                    result = checker.check(spec, script)
                    problems += [f"{i.code}: {i.message}" for i in result.errors]
                    if not problems:
                        with lock:
                            masked = [e.surface for e in script.entities] + ([script.phenomenon.abandoned] if script.phenomenon.abandoned else [])
                            index.add(sl.clip_id, script.text, "recording", domain=sl.domain, scenario_id=sl.scenario_id, entity_surfaces=masked)
                            dup = [f"{i.code}: {i.message}" for i in check_item(index, sl.clip_id, cfg) if i.severity == "error"]
                            if phrases is not None:
                                dup += phrases.problems(script.text, masked)
                            if dup:
                                index.remove(sl.clip_id)
                            elif phrases is not None:
                                phrases.add(script.text, masked)
                        problems = dup
                    if not problems:
                        res.script, res.spec, res.metrics = script, spec, result.metrics
                        res.goal, res.moment = str(reply.get("goal", "")), str(reply.get("moment", ""))
                        res.warnings = tuple(f"{i.code}: {i.message}" for i in result.issues if i.severity == "warning")
                except ReplyError as exc:
                    problems = [str(exc)]
            res.attempts.append(Attempt(n, not problems, tuple(problems)))
            if not problems:
                done.append((sl, res.script, res.goal, res.moment))  # type: ignore[arg-type]
                break
            retry = {sl.clip_id: (res.last_reply or "(no usable reply)", problems)}
    return results


# ------------------------------------------------------------------ the run
def _append(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if rows:
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows))


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def build_menus(scenarios: Sequence[ScenarioPlan], slots_by: dict[str, list[ClipSlot]], cfg: PipelineConfig, tax: Taxonomy, lex: Lexicons) -> dict[str, Menu]:
    factory = ValueFactory(cfg, tax, lex)
    return {sc.scenario_id: build_menu(sc, slots_by[sc.scenario_id], factory, sc.occupation == "migrant_or_abroad_worker", lex)
            for sc in sorted(scenarios, key=lambda s: s.scenario_id)}


def run_stage(client: LLMClient, settings: GenerationSettings, scenarios: Sequence[ScenarioPlan], slots_by: dict[str, list[ClipSlot]], cfg: PipelineConfig,
              tax: Taxonomy, lex: Lexicons, out_dir: Path, workers: int = 8, log: Callable[[str], None] = lambda _: None, session: str | None = None,
              prompt_dir: Path = PROMPT_DIR) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    session = session or out.name
    cached = CachingLLM(client, CallArchive(out / "llm_calls.jsonl"))
    checker = TranscriptChecker(cfg, tax, lex)
    menus = build_menus(scenarios, slots_by, cfg, tax, lex)
    accepted_path, attempts_path, rejects_path, done_path = (out / n for n in ("transcripts.jsonl", "attempts.jsonl", "clip_rejects.jsonl", "done_scenarios.jsonl"))
    done = {r["scenario_id"] for r in _read(done_path)}
    index = OverlapIndex()
    for r in _read(accepted_path):  # resuming: earlier accepted clips take part in the overlap check
        index.add(r["clip_id"], r["text"], "recording", domain=r["domain"], scenario_id=r["scenario_id"], entity_surfaces=[e["surface"] for e in r["entities"]])
    phrases = PhraseLedger()
    for r in _read(accepted_path):
        phrases.add(r["text"], [e["surface"] for e in r["entities"]])
    lock, io_lock = threading.Lock(), threading.Lock()
    todo = [s for s in sorted(scenarios, key=lambda s: s.scenario_id) if s.scenario_id not in done]
    started = time.time()
    counters: Counter[str] = Counter()

    def one(sc: ScenarioPlan) -> None:
        slots = slots_by[sc.scenario_id]
        res = run_scenario(cached, settings, sc, slots, menus[sc.scenario_id], cfg, tax, lex, checker, index, lock, session, prompt_dir, phrases)
        rows, att, rej = [], [], []
        for sl in sorted(slots, key=lambda s: s.clip_index):
            r = res[sl.clip_id]
            att.append({"clip_id": r.clip_id, "attempts": [a.__dict__ for a in r.attempts]})
            if r.script is not None and r.spec is not None:
                rows.append({"clip_id": r.clip_id, "scenario_id": sc.scenario_id, "domain": sc.domain, "text": r.script.text, "goal": r.goal, "moment": r.moment,
                             "entities": [e.model_dump() for e in r.script.entities], "phenomenon": r.script.phenomenon.model_dump(exclude_none=True),
                             "slot": {k: getattr(sl, k) for k in ("gender", "age_band", "speech_register", "tech_familiarity", "listener", "code_mix", "band", "target_s",
                                                                  "word_target", "entity_count", "phenomenon", "digit_string", "digit_style", "person_or_org", "moment", "position")},
                             "metrics": r.metrics, "warnings": list(r.warnings), "attempts": len(r.attempts)})
            else:
                rej.append({"clip_id": r.clip_id, "scenario_id": sc.scenario_id, "attempts": [a.__dict__ for a in r.attempts], "last_reply": r.last_reply})
        with io_lock:
            _append(accepted_path, rows)
            _append(attempts_path, att)
            _append(rejects_path, rej)
            _append(done_path, [{"scenario_id": sc.scenario_id}])
            counters["scenarios"] += 1
            counters["accepted"] += len(rows)
            counters["rejected"] += len(rej)
            counters["first_try"] += sum(1 for r in res.values() if r.attempts and r.attempts[0].ok)
            counters["attempts"] += sum(len(r.attempts) for r in res.values())
            log(f"{sc.scenario_id}: {len(rows)}/{len(slots)} accepted, attempts {[len(res[s.clip_id].attempts) for s in slots]} "
                f"[{counters['scenarios']}/{len(todo)}, {int(time.time() - started)}s]")

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(one, todo))
    return summarize_run(out, cfg)


def summarize_run(out: Path, cfg: PipelineConfig) -> dict[str, Any]:
    rows = _read(out / "transcripts.jsonl")
    attempts = _read(out / "attempts.jsonl")
    rejects = _read(out / "clip_rejects.jsonl")
    calls = _read(out / "llm_calls.jsonl")
    usage = [(c.get("meta") or {}).get("usage") or {} for c in calls]
    first = sum(1 for a in attempts if a["attempts"] and a["attempts"][0]["ok"])
    codes = Counter(m.split(":", 1)[0] for a in attempts for at in a["attempts"] if not at["ok"] for m in at["messages"])
    words = sum(r["metrics"].get("words", 0) for r in rows)
    prompt_tokens = sum(u.get("prompt_tokens") or 0 for u in usage)
    cached_tokens = sum(((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for u in usage)
    report = {"config_version": cfg.config_version, "scenarios_done": len(_read(out / "done_scenarios.jsonl")), "clips_accepted": len(rows), "clips_rejected": len(rejects),
              "first_try_pass_clips": first, "first_try_pass_rate": round(first / max(1, len(attempts)), 4), "model_calls": len(calls),
              "estimated_hours_at_config_wps": round(words / cfg.words.per_second / 3600, 3), "cost_usd": round(sum(u.get("cost") or 0 for u in usage), 4),
              "prompt_tokens": prompt_tokens, "cached_prompt_tokens": cached_tokens, "cache_share": round(cached_tokens / prompt_tokens, 3) if prompt_tokens else 0.0,
              "completion_tokens": sum(u.get("completion_tokens") or 0 for u in usage), "failure_codes": dict(codes.most_common())}
    (out / "run_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def settings_from_config(cfg: PipelineConfig) -> GenerationSettings:
    g = cfg.generation
    missing = [n for n, v in (("clip_writer_model", g.clip_writer_model), ("temperature", g.temperature), ("max_output_tokens", g.max_output_tokens)) if v is None]
    if missing:
        raise NotConfigured("generation settings not decided yet: " + ", ".join(missing))
    return GenerationSettings(str(g.clip_writer_model), float(g.temperature), int(g.max_output_tokens), g.max_script_retries)  # type: ignore[arg-type]


__all__ = ["Menu", "MenuItem", "build_menu", "build_menus", "build_request", "make_spec_and_script", "parse_reply", "run_scenario", "run_stage", "settings_from_config",
           "summarize_run", "verb_side"]
