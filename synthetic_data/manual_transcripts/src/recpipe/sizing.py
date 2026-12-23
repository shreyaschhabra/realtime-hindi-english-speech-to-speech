"""How many scenarios and clips the hours target needs. Pure arithmetic on the config; no randomness."""

from __future__ import annotations

import math
from dataclasses import dataclass

from recpipe.config import PipelineConfig, mean_target_seconds
from recpipe.rounding import largest_remainder  # noqa: F401  (re-exported)


@dataclass(frozen=True)
class Sizing:
    mean_target_s: float
    scenarios_main: int
    scenarios_reserve: int
    clips_main: int
    clips_reserve: int
    band_clips: dict[str, int]
    hours_main: float
    hours_reserve: float

    @property
    def scenarios_total(self) -> int:
        return self.scenarios_main + self.scenarios_reserve


def compute_sizing(cfg: PipelineConfig) -> Sizing:
    mean_s = mean_target_seconds(cfg)
    per = cfg.budget.clips_per_scenario
    scenarios_main = math.ceil(cfg.budget.hours_target * 3600 / (mean_s * per))
    scenarios_reserve = math.ceil(cfg.budget.reserve_share * scenarios_main)
    clips_main = scenarios_main * per
    band_clips = largest_remainder(clips_main, {b.name: b.share for b in cfg.duration_bands})
    seconds = sum(band_clips[b.name] * b.mid for b in cfg.duration_bands)
    return Sizing(
        mean_target_s=mean_s,
        scenarios_main=scenarios_main,
        scenarios_reserve=scenarios_reserve,
        clips_main=clips_main,
        clips_reserve=scenarios_reserve * per,
        band_clips=band_clips,
        hours_main=seconds / 3600,
        hours_reserve=scenarios_reserve * per * mean_s / 3600,
    )
