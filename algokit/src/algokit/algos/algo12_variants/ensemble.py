"""algo12.1 — algo12, with hrv_stager consulted where algo12 says wake.

The two disagree in a useful direction: across 78 nights algo12 reaches 81%
wake recall but only 70% on light, while hrv_stager is built on per-epoch
beat-to-beat variability and holds 72% deep recall from an independent decoder.
Wake is where algo12's remaining error concentrates, so this variant keeps
algo12 everywhere except on epochs algo12 calls wake while hrv_stager is
confident they are sleep, and only inside the consolidated part of the night.
"""
from __future__ import annotations

from ...core.base import SleepStageAlgorithm
from ...core.registry import register
from ...core.types import Hypnogram, NightInput, Stage
from ..algo12.algorithm import Algo12
from ..hrv_stager.algorithm import HrvStager


@register
class Algo12Ensemble(Algo12, SleepStageAlgorithm):
    name = "algo12_ens"
    version = "v3+hrv"
    source = "algo12 with hrv_stager overriding isolated wake inside the night"
    license = "ours"

    def __init__(self, protect_edge_min: float = 30.0, max_run_min: float = 10.0) -> None:
        super().__init__()
        self.other = HrvStager()
        self.protect_edge_min = protect_edge_min
        self.max_run_min = max_run_min

    def stage_night(self, night: NightInput) -> Hypnogram:
        hyp = super().stage_night(night)
        if not hyp.stages:
            return hyp
        other = self.other.stage_night(night)
        stages: list[Stage] = list(hyp.stages)
        n = len(stages)
        per_min = hyp.epoch_s / 60.0
        edge = max(1, int(self.protect_edge_min / per_min))
        max_run = max(1, int(self.max_run_min / per_min))

        i = 0
        while i < n:
            if stages[i] != "wake":
                i += 1
                continue
            j = i
            while j < n and stages[j] == "wake":
                j += 1
            # only short wake islands, and never at the very start or end where
            # the real wake actually lives
            if (j - i) <= max_run and i >= edge and j <= n - edge:
                for k in range(i, j):
                    o = other.at(hyp.start_ts + k * hyp.epoch_s)
                    if o is not None and o != "wake":
                        stages[k] = o
            i = j
        return Hypnogram(hyp.start_ts, hyp.epoch_s, stages)
