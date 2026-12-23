from pathlib import Path

from recpipe.config import load_config
from recpipe.sizing import compute_sizing, largest_remainder

CONFIG = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "pipeline_5clip.yaml"


def test_plan_numbers_match_the_written_plan():
    """manual_transcript_plan.md section 2: 823 scenarios x 5 = 4,115 clips, about 40 h, 124 reserve scenarios."""
    s = compute_sizing(load_config(CONFIG).pipeline)
    assert s.mean_target_s == 35.0
    assert (s.scenarios_main, s.scenarios_reserve, s.scenarios_total) == (823, 124, 947)
    assert (s.clips_main, s.clips_reserve) == (4115, 620)
    assert s.band_clips == {"b20_30": 1235, "b30_40": 1646, "b40_50": 1234}
    assert sum(s.band_clips.values()) == s.clips_main
    assert abs(s.hours_main - 40.0) < 0.01
    assert abs(s.hours_reserve - 6.03) < 0.01


def test_main_hours_reach_the_target():
    cfg = load_config(CONFIG).pipeline
    assert compute_sizing(cfg).hours_main >= cfg.budget.hours_target - 0.01


def test_largest_remainder_sums_exactly_and_breaks_ties_by_order():
    assert largest_remainder(10, {"a": 0.5, "b": 0.5}) == {"a": 5, "b": 5}
    assert largest_remainder(5, {"a": 0.5, "b": 0.5}) == {"a": 3, "b": 2}
    parts = largest_remainder(4115, {"a": 0.3, "b": 0.4, "c": 0.3})
    assert sum(parts.values()) == 4115 and parts["a"] == 1235 and parts["c"] == 1234
    assert largest_remainder(0, {"a": 1.0}) == {"a": 0}


def test_every_share_gets_within_one_of_its_ideal():
    shares = {"a": 0.15, "b": 0.10, "c": 0.12, "d": 0.63}
    parts = largest_remainder(823, shares)
    assert sum(parts.values()) == 823
    assert all(abs(parts[k] - 823 * v) < 1 for k, v in shares.items())
