"""Per-clip speech voices from the speaker profile. No network, no live call."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from sdg.tts_queue import TtsJob
from sdg.voices import DEFAULT_VOICE, load_voice_map, pick_voice, voice_for_row

ROOT = Path(__file__).resolve().parents[1]
GENDERS = ("female", "male")
AGES = ("age_18_30", "age_31_50", "age_51_plus")
GEMINI_VOICES = {
    "Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda", "Orus", "Aoede", "Callirrhoe", "Autonoe", "Enceladus", "Iapetus", "Umbriel", "Algieba",
    "Despina", "Erinome", "Algenib", "Rasalgethi", "Laomedeia", "Achernar", "Alnilam", "Schedar", "Gacrux", "Pulcherrima", "Achird",
    "Zubenelgenubi", "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
}


def test_every_profile_cell_has_a_pool_of_real_voices():
    vm = load_voice_map()
    for g in GENDERS:
        for a in AGES:
            pool = vm["pools"][g][a]
            assert len(pool) >= 3 and len(pool) == len(set(pool))
            assert set(pool) <= GEMINI_VOICES


def test_a_voice_is_never_shared_between_the_two_genders():
    vm = load_voice_map()
    female = {v for pool in vm["pools"]["female"].values() for v in pool}
    male = {v for pool in vm["pools"]["male"].values() for v in pool}
    assert not female & male
    assert len(female) + len(male) == 30 and (female | male) == GEMINI_VOICES  # every voice is in exactly one pool (second labelling pass)


def test_choice_is_stable_and_stays_inside_the_pool():
    vm = load_voice_map()
    for g in GENDERS:
        for a in AGES:
            seen = set()
            for i in range(200):
                v = pick_voice(f"clip-{i:03d}", g, a)
                assert v == pick_voice(f"clip-{i:03d}", g, a) and v in vm["pools"][g][a]
                seen.add(v)
            assert seen == set(vm["pools"][g][a])  # every voice in the pool is used


def test_missing_or_unknown_profile_falls_back_to_kore():
    assert DEFAULT_VOICE == "Kore"
    assert pick_voice("x", None, None) == "Kore" and pick_voice("x", "female", "age_99") == "Kore"
    assert voice_for_row({"script_id": "x"}) == "Kore"
    assert voice_for_row({"script_id": "x", "slot": {"hard_case_type": "none"}}) == "Kore"
    row = {"script_id": "x", "slot": {"profile": {"gender": "male", "age_band": "age_51_plus"}}}
    assert voice_for_row(row) in load_voice_map()["pools"]["male"]["age_51_plus"]


def _speaker_module():
    spec = importlib.util.spec_from_file_location("tts_voices", ROOT / "scripts" / "tts_openrouter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Resp:
    headers = {"Content-Type": "audio/pcm"}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return b"\x00\x00" * 10


class _Limiter:
    def wait(self):
        return 0.0

    def back_off(self, _s):
        return None


def _job(voice: str = "") -> TtsJob:
    return TtsJob(script_id="telecom-001-01", domain="telecom", status="accept", verbatim="ठीक है।", chunks=(("ठीक है।", 0),),
                  expected_words=2, expected_s_range=(5.0, 8.0), voice=voice)


def test_speaker_uses_the_job_voice_then_its_own_default_and_records_it(tmp_path, monkeypatch):
    module = _speaker_module()
    sent = []
    monkeypatch.setattr(module.urllib.request, "urlopen", lambda req, timeout=0: sent.append(json.loads(req.data)["voice"]) or _Resp())
    speaker = module.OpenRouterSpeaker("sk-test", base="https://openrouter.ai/api/v1", limiter=_Limiter())
    speaker.speak(_job("Gacrux"), tmp_path / "a")
    speaker.speak(_job(), tmp_path / "b")
    assert sent == ["Gacrux", "Kore"]
    assert json.loads((tmp_path / "a" / "telecom-001-01.tts.json").read_text(encoding="utf-8"))["voice"] == "Gacrux"
    assert json.loads((tmp_path / "b" / "telecom-001-01.tts.json").read_text(encoding="utf-8"))["voice"] == "Kore"


def test_a_cached_clip_is_respoken_when_its_voice_changes(tmp_path, monkeypatch):
    module = _speaker_module()
    calls = []
    monkeypatch.setattr(module.urllib.request, "urlopen", lambda req, timeout=0: calls.append(1) or _Resp())
    speaker = module.OpenRouterSpeaker("sk-test", base="https://openrouter.ai/api/v1", limiter=_Limiter())
    speaker.speak(_job("Gacrux"), tmp_path)
    speaker.speak(_job("Gacrux"), tmp_path)   # same voice: cached
    speaker.speak(_job("Fenrir"), tmp_path)   # new voice: called again
    assert len(calls) == 2


def _run_dir(tmp_path, rows):
    run = tmp_path / "run"
    run.mkdir()
    (run / "handoff.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return run


def _dry_run(tmp_path, run, *extra):
    out = tmp_path / "o"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "single_model" / "tts_batch.py"), "submit", "--run-dir", str(run), "--out-dir", str(out),
                    "--dry-run", *extra], check=True)
    body = json.loads((out / "dry_run_1.json").read_text(encoding="utf-8"))
    reqs = body["batch"]["input_config"]["requests"]["requests"]
    return {r["metadata"]["key"]: r["request"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] for r in reqs}, out


def _row(sid, gender=None, age=None):
    r = {"script_id": sid, "views": {"tts_input": [{"text": "नमस्ते।", "pause_after_ms": 0}]}, "slot": {}}
    if gender:
        r["slot"]["profile"] = {"gender": gender, "age_band": age, "speech_register": "casual"}
    return r


def test_batch_auto_voice_follows_the_profile_and_is_written_to_voices_json(tmp_path):
    rows = [_row("a-001-01", "female", "age_51_plus"), _row("a-001-02", "male", "age_18_30"), _row("a-001-03")]
    voices, out = _dry_run(tmp_path, _run_dir(tmp_path, rows))
    vm = load_voice_map()["pools"]
    assert voices["a-001-01"] in vm["female"]["age_51_plus"] and voices["a-001-02"] in vm["male"]["age_18_30"] and voices["a-001-03"] == "Kore"
    assert json.loads((out / "voices.json").read_text(encoding="utf-8")) == voices


def test_batch_explicit_voice_still_forces_one_voice(tmp_path):
    rows = [_row("a-001-01", "female", "age_51_plus"), _row("a-001-02", "male", "age_18_30")]
    voices, _ = _dry_run(tmp_path, _run_dir(tmp_path, rows), "--voice", "Charon")
    assert set(voices.values()) == {"Charon"}
