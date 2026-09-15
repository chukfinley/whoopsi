"""A stager built from what actually separates the stages in this data.

Transparent threshold cascade on per-night z-scores, in the order that the
measured separations justify: wake first (motion + elevated, variable HR),
then deep (the strongest signal: low beat-to-beat variability), then REM
(variable HR without the motion), light as the remainder.

The thresholds live in one dataclass and are fitted, not published — see
`fit.py` for how they were chosen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...core.base import SleepStageAlgorithm
from ...core.registry import register
from ...core.types import Hypnogram, NightInput, Stage
from . import features


@dataclass
class Thresholds:
    wake_motion_pctl: float = 0.80
    wake_hr_z: float = 0.80
    wake_hr_std_z: float = 1.10
    deep_rmssd_z: float = -0.35
    deep_hr_std_z: float = -0.10
    rem_hr_std_z: float = 0.25
    rem_rmssd_z: float = -0.15
    min_run: int = 3
    passes: int = 2


def despeckle(stages: list[Stage], min_run: int, passes: int) -> list[Stage]:
    out = list(stages)
    for _ in range(passes):
        changed = False
        i = 0
        while i < len(out):
            j = i
            while j + 1 < len(out) and out[j + 1] == out[i]:
                j += 1
            if (j - i + 1) < min_run:
                left = out[i - 1] if i > 0 else None
                right = out[j + 1] if j + 1 < len(out) else None
                fill = left if left is not None else right
                if left is not None and right is not None and left != right:
                    fill = right
                if fill is not None and fill != out[i]:
                    for k in range(i, j + 1):
                        out[k] = fill
                    changed = True
            i = j + 1
        if not changed:
            break
    return out


def classify(f: features.EpochFeatures, t: Thresholds) -> list[Stage]:
    stages: list[Stage] = []
    for i in range(len(f.ts)):
        if not f.valid[i]:
            stages.append("wake")
            continue
        if (f.motion_pctl[i] >= t.wake_motion_pctl and f.hr_z[i] >= t.wake_hr_z) \
                or f.hr_std_z[i] >= t.wake_hr_std_z:
            stages.append("wake")
        elif f.rmssd_z[i] <= t.deep_rmssd_z and f.hr_std_z[i] <= t.deep_hr_std_z:
            stages.append("deep")
        elif f.hr_std_z[i] >= t.rem_hr_std_z and f.rmssd_z[i] >= t.rem_rmssd_z:
            stages.append("rem")
        else:
            stages.append("light")
    return despeckle(stages, t.min_run, t.passes)


@register
class HrvStager(SleepStageAlgorithm):
    name = "hrv_stager"
    version = "1.0"
    source = "fitted on this dataset; features chosen by measured stage separation"
    license = "ours"
    epoch_s = 60

    def __init__(self, thresholds: Thresholds | None = None) -> None:
        self.t = thresholds or Thresholds()

    def stage_night(self, night: NightInput) -> Hypnogram:
        f = features.build(night.samples, night.start_ts, night.end_ts, self.epoch_s)
        return Hypnogram(night.start_ts, self.epoch_s, classify(f, self.t))
