"""Stage estimation by banding the night's OWN heart-rate distribution.

No absolute cutoffs anywhere: the bottom ~22% of this night's sleeping heart
rate is deep, the top ~21% is REM, an erratic mid-band epoch is REM, the rest
is light. Upstream deliberately dropped HR-variability gating because it
misfired on minute-averaged data.
"""
from __future__ import annotations

import numpy as np

from ...core.types import Stage
from .epochs import Minute

DEEP_QUANTILE = 0.22
REM_QUANTILE = 0.79
SPREAD_LO, SPREAD_HI = 0.10, 0.90
JUMP_FLOOR_BPM = 6.0
JUMP_SPREAD_FRACTION = 0.6


def estimate_stages(sleep_epochs: list[Minute], rhr: float) -> list[Stage]:
    if not sleep_epochs:
        return []
    hrs = [m.hr_avg for m in sleep_epochs if m.hr_avg > 0]
    mean_hr = float(np.mean(hrs)) if hrs else rhr
    acts = [m.activity for m in sleep_epochs]
    mean_act = float(np.mean(acts)) if acts else 0.0
    ordered = sorted(hrs)

    def q(p: float) -> float:
        if not ordered:
            return mean_hr
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))]

    deep_edge = q(DEEP_QUANTILE)
    rem_edge = q(REM_QUANTILE)
    spread = max(1.0, q(SPREAD_HI) - q(SPREAD_LO)) if hrs else 1.0
    big_jump = max(JUMP_FLOOR_BPM, spread * JUMP_SPREAD_FRACTION)

    out: list[Stage] = []
    for i, m in enumerate(sleep_epochs):
        low_act = m.activity <= mean_act
        hr = m.hr_avg if m.hr_avg > 0 else mean_hr
        prev = sleep_epochs[i - 1].hr_avg if i > 0 and sleep_epochs[i - 1].hr_avg > 0 else hr
        nxt = (sleep_epochs[i + 1].hr_avg if i + 1 < len(sleep_epochs)
               and sleep_epochs[i + 1].hr_avg > 0 else hr)
        jump = max(abs(hr - prev), abs(hr - nxt))
        if low_act and hr <= deep_edge:
            out.append("deep")
        elif low_act and hr >= rem_edge:
            out.append("rem")
        elif low_act and jump > big_jump:
            out.append("rem")
        else:
            out.append("light")
    return out
