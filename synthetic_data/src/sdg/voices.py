"""Which speech voice reads a clip.

One voice per clip, chosen from the speaker's gender and age band in ``data/resources/voice_map.json``. The choice is a pure
function of the clip id, so the same clip always gets the same voice and a re-run changes nothing. A clip with no profile (old
runs) or a profile the map does not cover gets the default voice, ``Kore``, which is what every clip got before the map existed.
Register (casual or formal) is not used: it was not labelled.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

DEFAULT_VOICE = "Kore"
VOICE_MAP_PATH = Path(__file__).resolve().parents[2] / "data" / "resources" / "voice_map.json"


@lru_cache(maxsize=4)
def load_voice_map(path: str | None = None) -> dict:
    return json.loads(Path(path or VOICE_MAP_PATH).read_text(encoding="utf-8"))


def pick_voice(script_id: str, gender: str | None, age_band: str | None, voice_map: dict | None = None) -> str:
    vm = voice_map or load_voice_map()
    pool = (vm.get("pools") or {}).get(str(gender), {}).get(str(age_band))
    if not pool:
        return vm.get("default", DEFAULT_VOICE)
    return pool[int(hashlib.sha256(script_id.encode("utf-8")).hexdigest(), 16) % len(pool)]


def voice_for_row(row: dict, voice_map: dict | None = None) -> str:
    """Voice for a ``handoff.jsonl`` row: reads ``slot.profile.gender`` and ``slot.profile.age_band``."""
    profile = (row.get("slot") or {}).get("profile") or {}
    return pick_voice(row["script_id"], profile.get("gender"), profile.get("age_band"), voice_map)


# Whole-turn delivery goes in the speech model's style field, never in the text (the text is read as a verbatim transcript) and never
# age, gender or accent (Google's guidance; those are chosen by the voice). One phrase for the mode, one for the register.
REGISTER_STYLE = {"formal": "polite and formal", "casual": "casual and relaxed"}
MODE_STYLE = {
    "straight": "matter-of-fact", "already_talking": "conversational", "question": "inquiring",
    "complaint": "frustrated", "short_hello": "friendly", "announcement": "clear, speaking to a group",
    "voice_note": "relaxed, like a voice message",
}
STYLE_VERSION = "style-v0"


def style_for_row(row: dict) -> str:
    """Style phrase for a ``handoff.jsonl`` row from ``slot.mode`` and ``slot.profile.speech_register``; empty if either is unknown."""
    slot = row.get("slot") or {}
    mode = MODE_STYLE.get(str(slot.get("mode")))
    register = REGISTER_STYLE.get(str((slot.get("profile") or {}).get("speech_register")))
    return f"{mode}, {register}" if mode and register else ""
