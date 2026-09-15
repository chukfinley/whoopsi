"""algo12.2 — clean up the end of the night.

Measured over 78 nights, algo12's error is close to flat across the night
(22-29% per decile) with one exception: the **last 45 minutes sit at 30.0%**
against 24.5% overall, while the first 45 minutes are better than average at
22.8%. So this variant touches the trailing edge only.

What happens there is waking up: heart rate climbs, the sleeper moves, and
algo12 keeps emitting sleep stages for a while into it. Whoop scores that as
wake. This trims a trailing sleep run back to the last *sustained* sleep, and
leaves the rest of the night exactly as algo12 produced it.
"""
from __future__ import annotations

from ...core.base import SleepStageAlgorithm
from ...core.registry import register
from ...core.types import Hypnogram, NightInput, Stage
from ..algo12.algorithm import Algo12


@register
class Algo12Edges(Algo12, SleepStageAlgorithm):
    name = "algo12_edges"
    version = "v3+tail"
    source = "algo12 with the trailing edge trimmed (last 45 min carry 30% error vs 24.5% overall)"
    license = "ours"

    def __init__(self, tail_min: float = 45.0, solid_run_min: float = 10.0) -> None:
        super().__init__()
        self.tail_min = tail_min
        self.solid_run_min = solid_run_min

    def stage_night(self, night: NightInput) -> Hypnogram:
        hyp = super().stage_night(night)
        if not hyp.stages:
            return hyp
        stages: list[Stage] = list(hyp.stages)
        n = len(stages)
        per_min = hyp.epoch_s / 60.0
        tail = max(1, int(self.tail_min / per_min))
        solid = max(1, int(self.solid_run_min / per_min))

        # walk back from the end over the tail window, find the last run of
        # sleep long enough to be real, and call everything after it wake
        start = max(0, n - tail)
        last_solid_end = None
        run = 0
        for i in range(start, n):
            if stages[i] != "wake":
                run += 1
                if run >= solid:
                    last_solid_end = i
            else:
                run = 0
        if last_solid_end is not None and last_solid_end < n - 1:
            for i in range(last_solid_end + 1, n):
                stages[i] = "wake"
        return Hypnogram(hyp.start_ts, hyp.epoch_s, stages)
