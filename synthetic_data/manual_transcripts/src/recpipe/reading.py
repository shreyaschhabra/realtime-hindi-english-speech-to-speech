"""Reading sheets: the transcripts of a batch with bracketed notes that tell the person recording how to read each one.

The notes come from code, never from a model: the speaker profile and length of the plan, plus one cue per hard part (a number to read digit by digit, a mistake to
correct, a question to raise the voice on). They are for the reader only. The clean transcript (``transcripts.jsonl``, the batch files) never contains a bracket,
and the reader is told not to say the bracketed words aloud.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

AGE = {"age_18_30": "18 से 30 साल", "age_31_50": "31 से 50 साल", "age_51_plus": "50 से ऊपर"}
LISTENER = {"service_agent": "सेवा/हेल्पलाइन का कर्मचारी (service agent)", "official_or_shop": "कोई अधिकारी या दुकानदार (official or shopkeeper)",
            "family_or_friend": "परिवार या दोस्त (family or friend)"}
REGISTER = {"casual": "आराम से, रोज़मर्रा की बातचीत के लहजे में (casual, everyday)", "formal": "विनम्र और सलीके से, फिर भी बोलचाल की तरह (polite, formal but spoken)"}
STYLE = {"hindi_names": "हिंदी अंक-नामों में (एक, दो, तीन ...)", "english_names": "अंग्रेज़ी अंक-नामों में (वन, टू, थ्री ...)",
         "grouped": "दो-दो अंकों के जोड़ों में, जैसा लिखा है", "english_grouped": "अंग्रेज़ी में दो-दो अंकों के जोड़ों में, जैसा लिखा है"}
GENERAL = ("जैसा लिखा है वैसा ही बोलिए: कोई शब्द न जोड़ें, न छोड़ें। अल्पविराम (,) पर हल्की साँस, । ? ! पर ठहराव। ब्रैकेट [ ] वाली बातें सिर्फ़ आपके लिए हैं, उन्हें बोलना नहीं है। "
           "(Read exactly as written. Short breath at commas, pause at । ? !. Do NOT say the bracketed notes aloud.)")
CUES = {
    "dictation": "धीरे-धीरे, एक-एक अंक साफ़ बोलिए, जैसे सामने वाला लिख रहा हो (slowly, clearly, as if the listener is writing it down)",
    "self_correction_wrong": "पहली, ग़लत रकम सामान्य ढंग से बोलिए (say this first, mistaken figure naturally)",
    "self_correction_fix": "अब अपनी ग़लती सुधारते हुए सही बात बोलिए, जैसे अभी याद आया हो (now correct yourself, as if you just noticed)",
    "question_vs_statement": "यहाँ सवाल की तरह आवाज़ ऊपर उठाइए (raise your voice like a real question)",
    "negation": "यहाँ 'नहीं/न/ना' पर थोड़ा ज़ोर दीजिए (stress the negation)",
    "refusal_or_confirmation": "यहाँ साफ़ और पक्के लहजे में बोलिए (say it firmly, clearly)",
    "condition": "'अगर' के बाद थोड़ा रुकिए और 'तो' से पहले हल्का ठहराव लीजिए (small pause before 'तो')",
    "decisive_final_verb": "इस पूरे लंबे वाक्य को एक बहाव में पढ़िए; आख़िरी क्रिया पर रुकिए मत और उसे साफ़ बोलिए (one flow, last verb clear)",
    "approximate_or_relative": "यहाँ अंदाज़ से बोलने जैसा, सहज लहजा रखिए (casual, like an estimate)",
    "role_swap": "यहाँ साफ़ बोलिए कि किसने किसके लिए क्या किया, नाम स्पष्ट रखिए (say clearly who did what to whom)",
}


def _insert_before(text: str, phrase: str | None, note: str) -> str:
    if not phrase:
        return text
    i = text.find(phrase)
    return text if i < 0 else text[:i] + f"[{note}] " + text[i:]


def annotate(item: Mapping[str, Any]) -> tuple[str, list[str]]:
    """The transcript with inline cues in brackets, and the per-clip reminders."""
    text = item["text"]
    t = item["phenomenon"]
    marker = item.get("marker") or {}
    span = marker.get("span") or ""
    notes: list[str] = []
    dictated = ""
    if t == "self_correction":
        if marker.get("final") and marker["final"] != marker.get("abandoned"):
            text = _insert_before(text, marker["final"], CUES["self_correction_fix"])
        text = _insert_before(text, marker.get("abandoned"), CUES["self_correction_wrong"])
    elif t == "decisive_final_verb":
        text = _insert_before(text, (marker.get("sentence") or "").rstrip("।?! "), CUES[t])
    elif t == "dictation" and span:
        dictated = span
        text = _insert_before(text, span, CUES["dictation"])
    elif t in CUES and t != "none" and span:
        text = _insert_before(text, span, CUES[t])
    for e in item.get("entities", []):
        if e["cls"] in ("phone", "account_id") and e["surface"] != dictated and e["surface"] in text:
            text = _insert_before(text, e["surface"], CUES["dictation"])
    style = (item.get("slot") or {}).get("digit_style")
    if style and any(e["cls"] in ("phone", "account_id") for e in item.get("entities", [])):
        notes.append(f"संख्या/नंबर बोलने का तरीका: {STYLE[style]}।")
    return text, notes


def render_item(item: Mapping[str, Any]) -> str:
    slot = item["slot"]
    text, notes = annotate(item)
    who = "महिला (woman)" if slot["gender"] == "female" else "पुरुष (man)"
    header = (f"[कैसे पढ़ें / How to read: {who}, {AGE[slot['age_band']]} की उम्र; {REGISTER[slot['speech_register']]}। सामने: {LISTENER[slot['listener']]}। "
              f"लंबाई करीब {round(slot['target_s'])} सेकंड (about {item['words']} शब्द)। " + " ".join(notes) + "]")
    return f"==== {item['id']} · {item['clip_id']} ====\n{header}\n\n{text}\n"


def render_sheet(items: Sequence[Mapping[str, Any]], first: int, last: int) -> str:
    top = f"पढ़ने की शीट: ट्रांसक्रिप्ट {first:06d} से {last:06d}\n{GENERAL}\n"
    return top + "\n\n".join(render_item(i) for i in items) + "\n"

