"""Hindi punctuation in the scripts (1 Nov 2026, owner request: "use all punctuations of hindi language correctly").

Allowed (Hindi viram chinh used in written speech):
    ।  purn viram     ends a statement
    ?  prashnavachak  ends a question
    !  vismayadibodhak ends an exclamation
    ,  alp viram      short pause, after हाँ / जी / नहीं or a name being addressed, between list items
    ;  ardh viram     between two linked clauses
    :  colon          before something dictated or listed (vivaran chinh)
    " " ' ' (or “ ” ‘ ’)  quotation marks around words someone said
    -  yojak          joins paired words (धीरे-धीरे, आते-जाते)
    —  nirdeshak      a sudden break
    …  trailing off
    ॰  laghav         abbreviation (डॉ॰)
Not allowed: digits, Latin letters, brackets (nothing in a spoken monologue is bracketed, and brackets look like markup),
and other symbols (/ \\ | * _ = + ~ ` @ # $ % ^ &). An ASCII full stop is not Hindi: code turns it into । (or ॰ after an
abbreviation).

Code fixes layout (spacing, "..." -> …, "|" -> ।, a doubled mark) without a retry. A retry is asked only for real errors:
a forbidden symbol, unbalanced quotes, a sentence that does not end with । ? ! or …, or a mark at the start of a sentence.
"""
from __future__ import annotations

import re

END_MARKS = ("।", "?", "!", "…")
CLOSE_QUOTES = "\"'”’"
ALLOWED = set("।?!,;:-—…॰\"'“”‘’")
FORBIDDEN_RE = re.compile(r"""[()\[\]{}<>/\\|*_=+~`@#$%^&]""")
ABBREVIATIONS = {"डॉ", "प्रो", "कं", "स्व", "सं", "ई", "पृ", "डा"}
_NO_SPACE_BEFORE = "।?!,;:…”’॰"
_PUNCT_CHARS = "।?!,;:—…॰\"'“”‘’-"


def words(text: str) -> list[str]:
    """Spoken words: punctuation stripped from the edges, tokens that are only punctuation dropped. A hyphenated pair is one word."""
    out = []
    for tok in text.split():
        w = tok.strip(_PUNCT_CHARS)
        if w:
            out.append(w)
    return out


def tidy(text: str) -> str:
    """Layout fixes only: ASCII stand-ins become Hindi marks and spacing follows Hindi typing (no space before । ? ! , ; : …)."""
    t = text.replace("...", "…").replace("..", "…").replace("–", "—").replace("|", "।")
    t = re.sub(r"\s+-\s+", " — ", t)  # a spaced hyphen is a dash
    t = re.sub(r"\s+\.", ".", t)  # "थे ." -> "थे."
    t = re.sub(r"(\S+)\.(?=\s|$|[\"'”’])", lambda m: m.group(1) + ("॰" if m.group(1) in ABBREVIATIONS else "।"), t)
    t = t.replace(".", "॰")  # a dot inside a token is an abbreviation (डॉ.शर्मा)
    t = re.sub(r"([।?!,;:])\1+", r"\1", t)  # doubled marks
    t = re.sub(r"[।,;:]+([?!])", r"\1", t)
    t = re.sub(r"\s+([" + re.escape(_NO_SPACE_BEFORE) + r"])", r"\1", t)
    t = re.sub(r"([।?!,;:])(?=[^\s\"'”’।?!])", r"\1 ", t)  # one space after a mark before the next word
    return " ".join(t.split())


def issues(sentences: list[str]) -> list[str]:
    """Real punctuation errors in the rendered sentences (each already laid out)."""
    out = []
    joined = " ".join(sentences)
    bad = sorted(set(FORBIDDEN_RE.findall(joined)))
    if bad:
        out.append(f"not Hindi punctuation: {bad}; use । ? ! , ; : quotes - — … only")
    if joined.count('"') % 2 or joined.count("“") != joined.count("”"):
        out.append("unbalanced quotation marks: close every quote you open")
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if s[0] in "।?!,;:…":
            out.append(f"a sentence starts with a punctuation mark: {s[:20]!r}")
        if not s.rstrip(CLOSE_QUOTES).endswith(END_MARKS):
            out.append(f"a sentence does not end with । ? ! or …: {s[-25:]!r}")
    return out
