"""Classic actigraphy sleep/wake scoring, as a toolkit algorithm.

This family answers one question only: asleep or awake, per epoch. It has no
notion of deep or REM — it never sees heart rate. That is the point of having
it next to GenieMax: it is the honest floor. Anything that claims four stages
should at least beat a 1992 regression on wrist movement at telling sleep from
wake.

Emitted stages are therefore "wake" and "light" (light = generic sleep), and
it should be scored with `metrics.compare_sleep_wake`, not stage accuracy.
"""
from __future__ import annotations

from ...core.base import SleepStageAlgorithm
from ...core.registry import register
from ...core.types import Hypnogram, NightInput, Stage
from .counts import CountParams, activity_counts
from .scoring import cole_kripke, sadeh, webster_rescore

SCORERS = {"cole_kripke": cole_kripke, "sadeh": sadeh}


class _ActigraphyBase(SleepStageAlgorithm):
    scorer = "cole_kripke"
    rescore = True
    epoch_s = 60

    def __init__(self, counts: CountParams | None = None,
                 rescore: bool | None = None, threshold: float | None = None) -> None:
        self.counts = counts or CountParams(epoch_s=self.epoch_s)
        if rescore is not None:
            self.rescore = rescore
        self.threshold = threshold

    def stage_night(self, night: NightInput) -> Hypnogram:
        ts, c = activity_counts(night.samples, night.start_ts, night.end_ts, self.counts)
        fn = SCORERS[self.scorer]
        asleep = fn(c) if self.threshold is None else fn(c, self.threshold)
        if self.rescore:
            asleep = webster_rescore(asleep)
        stages: list[Stage] = ["light" if a else "wake" for a in asleep]
        return Hypnogram(night.start_ts, self.counts.epoch_s, stages)


@register
class ColeKripke(_ActigraphyBase):
    name = "cole_kripke"
    version = "1.0"
    source = "Cole & Kripke 1992, Sleep 15(5):461-9 (+ Webster 1982 rescoring)"
    license = "public formula"
    scorer = "cole_kripke"


@register
class Sadeh(_ActigraphyBase):
    name = "sadeh"
    version = "1.0"
    source = "Sadeh et al. 1994, Sleep 17(3):201-7 (+ Webster 1982 rescoring)"
    license = "public formula"
    scorer = "sadeh"
