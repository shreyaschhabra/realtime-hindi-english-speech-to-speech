"""Judge-based reward for the GRPO pilot, reusing ajitesh-neon's r11A streaming reward (sw_reward.py).

Our Hibiki output (words with emission times) becomes their item format: the Hindi transcript words (real
word end times), and English "pieces" = runs of words with no gap longer than --piece-gap seconds and no Hindi
word ending inside the run, each attached to the last Hindi word that had ended (after the speaker stops = END flush).
The judge reads the Hindi and our English only: no English reference is given (Mayookh's rule; the
reference is one machine translation). Their combine() adds the speech-time lag, listener silence, rule
penalties (filler, repeats, loops, length) and health. We add reward v1's never-ended penalty.

The judge is a local vLLM OpenAI-compatible server (31B INT4); no paid API. JudgeClient is replaceable
by a stub in tests.
"""
import concurrent.futures
import hashlib
import importlib.util
import json
import urllib.request

# ajitesh-neon's r11A settings, from their hub post cc9a (w_q 4, listener silence 0.25, premature off)
CFG_R11A = {"w_q": 4.0, "w_sil": 0.25, "sil_free": 3.0, "w_premature": 0.0, "w_frag": 0.0}
NOT_ENDED = 1.0


def load_sw_reward(path):
    spec = importlib.util.spec_from_file_location("sw_reward", path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(path).parent))  # it imports tts_clock from its folder
    spec.loader.exec_module(module)
    module.SHA256 = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return module


def clean_word(word, limit=40):
    """The judge prompt embeds the policy's own words: strip anything that is not plain speech (braces, backticks,
    newlines, quotes, markup) so a rollout cannot inject instructions or break the JSON, and cap the length."""
    import re
    return re.sub(r"[^\w\-'.,?!%$/:;()]", "", word.replace("\n", " "))[:limit]


def early_words(hindi_words, times):
    """Words the policy spoke before the first Hindi word had ended (nothing was heard yet). to_item credits them to
    Hindi word 1, so the judge cannot see the guess; the caller charges them separately."""
    if not hindi_words:
        return len(times)
    first = hindi_words[0]["end"]
    return sum(t < first for t in times)


def to_item(clip_id, hindi_words, words, times, piece_gap=.6):
    """hindi_words: [{"w", "start", "end"}]. words/times: our output words and their times (input seconds)."""
    ends = [w["end"] for w in hindi_words]
    pieces = []
    for word, t in zip(words, times):
        word = clean_word(word)
        if not word:
            continue
        heard = max(1, sum(e <= t for e in ends))
        # same piece only if no pause AND no further Hindi word has ended: each word is then judged
        # against exactly the Hindi heard before it was spoken
        if pieces and t - pieces[-1]["last"] <= piece_gap and heard == pieces[-1]["hi_end"]:
            pieces[-1]["en"] += " " + word
            pieces[-1]["last"] = t
            continue
        pieces.append({"en": word, "hi_end": heard, "after_end": bool(ends) and t > ends[-1], "last": t})
    chunks = [{"en": p["en"], "hi_end": p["hi_end"], **({"after_end": True} if p["after_end"] else {})} for p in pieces]
    return {"id": clip_id, "words": [w["w"] for w in hindi_words], "hi_times": ends, "ref": None, "chunks": chunks}


class JudgeClient:
    """Strict checklist judge on a local vLLM server; returns parsed dicts (None when unparseable)."""

    def __init__(self, sw, url, model, workers=32, timeout=300):
        self.sw, self.url, self.model, self.workers, self.timeout = sw, url.rstrip("/"), model, workers, timeout

    def _one(self, item):
        body = {"model": self.model, "temperature": 0, "max_tokens": 3000, "seed": 0,
                "messages": [{"role": "user", "content": self.sw.judge_prompt(item, checklist=True, strict=True)}],
                "structured_outputs": {"json": self.sw.SCHEMA_ST},
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                text = json.loads(r.read())["choices"][0]["message"]["content"]
            return self.sw.parse(text, len(item["chunks"]))
        except Exception as error:  # HTTP 5xx, timeout, bad JSON, over-long output: the group is dropped, training goes on
            self.errors = getattr(self, "errors", 0) + 1
            self.last_error = repr(error)[:200]
            return None

    def __call__(self, items):
        with concurrent.futures.ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self._one, items))


def score_items(sw, items, verdicts, ended, cfg=None):
    """Reward per item: their combine() total, minus NOT_ENDED when the stream never ended.
    An unparseable verdict gives None (the caller drops that group)."""
    cfg = {**sw.CFG, **CFG_R11A, **(cfg or {})}
    out = []
    for item, verdict, done in zip(items, verdicts, ended):
        if not item["chunks"]:
            verdict = verdict or {"score": 0, "bad": [], "points": [], "missing": [], "wrong": []}
        c = sw.combine(item, verdict, cfg)
        total = c["total"]
        if total is not None and not done:
            total -= NOT_ENDED
        out.append({"total": total, "q": c["q"], "lag": c["lag"], "lat_pen": c["lat_pen"], "rule_pen": c["rule_pen"],
                    "health": c["health"], "missing": c["missing"], "wrong": c["wrong"], "pieces": c["n_pieces"]})
    return out
