"""Integration boundaries for the v17 qualitative-check writer."""
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "single_model"))
from bplus_run import Run
from sdg.prompts import MODE_INSTRUCTIONS, PromptRenderer


def test_v17_renders_with_existing_fields_without_spelling_dump():
    directory = Path(__file__).resolve().parents[1] / "config" / "prompts"
    old = (directory / "writer_single_v15.md").read_text(encoding="utf-8")
    new = (directory / "writer_single_v17.md").read_text(encoding="utf-8")
    names = lambda text: set(re.findall(r"\$\{(\w+)\}", text))
    assert names(new) == names(old) - {"loanword_block"}
    fields = {name: "example" for name in names(old)}
    fields["loanword_block"] = "SENTINEL_LEXICON_DUMP"
    rendered, _ = PromptRenderer(directory).render("writer_single_v17.md", **fields)
    assert "SENTINEL_LEXICON_DUMP" not in rendered
    assert rendered.count("@@CACHE@@") == 1
    assert re.findall(r"^## (Plan|Entities|Draft|Check|Clip)$", rendered, re.M) == ["Plan", "Entities", "Draft", "Check", "Clip"]


def test_v17_opening_guidance_changes_without_changing_v15():
    run = Run.__new__(Run)
    run.template = "writer_single_v15.md"
    for mode in MODE_INSTRUCTIONS:
        assert run.mode_instruction(mode) == MODE_INSTRUCTIONS[mode]
    run.template = "writer_single_v17.md"
    for mode in MODE_INSTRUCTIONS:
        instruction = run.mode_instruction(mode)
        assert "No hello" not in instruction and "Do not" not in instruction


def test_v17_disfluency_upper_bound_is_strict_and_legacy_is_unchanged():
    import bplus_checks as B
    import md_reply as M
    from sdg.models import AnnotatedTranscript
    obj = M.md_object("## Clip\n[filled_pause: अं] मैं [discourse_filler: मतलब] कल आऊँगा।")
    obj.pop("plan")
    transcript = AnnotatedTranscript.model_validate({**obj, "speaker_gender_used": "male", "mode_used": "straight"})
    band = {"min_count": 1, "max_count": 1, "allowed": ["filled_pause", "discourse_filler"]}
    assert B.disfluency_issues(transcript, band) == []
    assert B.disfluency_issues(transcript, {**band, "strict_count": True}) == ["2 disfluencies, at most 1"]
