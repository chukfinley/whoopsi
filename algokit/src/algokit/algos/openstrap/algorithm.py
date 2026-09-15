"""OpenStrap, wired together.

Port of OpenStrap's analytics (openstrap/edge, sleep.ts / hrv.ts / strain.ts /
stress.ts) onto the toolkit interface. Distinct from GenieMax in every layer:
sleep/wake by actigraphy+HR fusion instead of quiet bouts, staging by the
night's own HR quantiles instead of thresholds relative to a floor, and
log-normal z-scores instead of a normal-CDF blend.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.base import DailyScoreAlgorithm, SleepStageAlgorithm
from ...core.registry import register
from ...core.types import DailyScores, DayInput, Hypnogram, NightInput, Profile, Stage
from ..geniemax import hrv as hrv_mod
from . import fusion, scores, staging
from .epochs import build_minutes

RHR_PERCENTILE = 5.0


@register
class OpenStrap(DailyScoreAlgorithm, SleepStageAlgorithm):
    name = "openstrap"
    version = "1.0"
    source = "OpenStrap/edge analytics (sleep.ts, hrv.ts, strain.ts, stress.ts)"
    license = "see upstream"
    epoch_s = 60

    def __init__(self, profile: Profile | None = None,
                 baseline_nights: int = 30) -> None:
        self.profile = profile or Profile()
        self.baseline_nights = baseline_nights
        self.reset()

    def reset(self) -> None:
        self.rmssd_history: list[float] = []
        self.si_history: list[float] = []
        self.rhr_history: list[float] = []

    # ── helpers ──────────────────────────────────────────────────────────
    def _rhr_night(self, samples) -> float | None:
        """This night's own resting floor — reported, not used for gating."""
        hr = samples.df["hr"].to_numpy(dtype=float)
        hr = hr[np.isfinite(hr) & (hr > 30)]
        if len(hr) < 30:
            return None
        return float(np.percentile(hr, RHR_PERCENTILE))

    def _rhr_baseline(self, night_value: float | None) -> float:
        """The gate's resting HR.

        Upstream compares against the user's *standing* resting heart rate, not
        against the floor of the night being scored. Using tonight's own 5th
        percentile makes `HR > 1.15 * RHR` fire across most of the night and
        calls real sleep awake, so the baseline is the median of previous
        nights, seeded from tonight until there is history.
        """
        if self.rhr_history:
            return float(np.median(self.rhr_history[-self.baseline_nights:]))
        if night_value is not None:
            return night_value
        return 60.0

    # ── staging ──────────────────────────────────────────────────────────
    def stage_night(self, night: NightInput) -> Hypnogram:
        minutes = build_minutes(night.samples, night.start_ts, night.end_ts)
        if not minutes:
            return Hypnogram(night.start_ts, 60, [])
        rhr = self._rhr_baseline(self._rhr_night(night.samples))
        asleep = fusion.asleep_mask(minutes, rhr)
        period = fusion.main_sleep_period(asleep)
        if period is None:
            return Hypnogram(night.start_ts, 60, ["wake"] * len(minutes))

        start, end = period
        in_bed = minutes[start:end + 1]
        sleep_epochs = [in_bed[i] for i in range(len(in_bed)) if asleep[start + i]]
        labels = staging.estimate_stages(sleep_epochs, rhr)

        # rebuild the full timeline: before/after the period is wake, interior
        # awake epochs stay wake, asleep epochs take their stage label
        stages: list[Stage] = ["wake"] * len(minutes)
        si = 0
        for i in range(start, end + 1):
            if asleep[i]:
                stages[i] = labels[si] if si < len(labels) else "light"
                si += 1
        return Hypnogram(minutes[0].ts, 60, stages)

    # ── daily scores ─────────────────────────────────────────────────────
    def score_day(self, day: DayInput) -> DailyScores:
        prof = day.profile or self.profile
        out = DailyScores(day=day.day)

        rmssd = None
        si = None
        if day.night is not None and not day.night.samples.empty:
            hyp = self.stage_night(day.night)
            out.efficiency = hyp.efficiency()
            out.extra["tst_h"] = hyp.total_sleep_min() / 60.0
            h = hrv_mod.analyse(day.night.samples.rr_ms())
            if math.isfinite(h.rmssd):
                rmssd = h.rmssd
                out.hrv_ms = h.rmssd
            if math.isfinite(h.stress_index):
                si = h.stress_index
            out.rhr_bpm = self._rhr_night(day.night.samples)

        rec = scores.recovery(rmssd, self.rmssd_history[-self.baseline_nights:])
        out.recovery = rec["score"]
        if rec["z"] is not None:
            out.extra["hrv_z"] = rec["z"]
        out.extra["recovery_confidence"] = rec["confidence"]

        st = scores.stress(si, self.si_history[-self.baseline_nights:])
        if st["score"] is not None:
            out.extra["stress"] = st["score"]

        rhr = self._rhr_baseline(out.rhr_bpm)
        max_hr = 208.0 - 0.7 * prof.age
        if not day.samples.empty:
            minutes = build_minutes(day.samples)
            hrs = [m.hr_avg for m in minutes if m.wrist_on and m.hr_avg > 0]
            s = scores.strain(hrs, rhr, max_hr, prof.sex)
            out.strain = s["score"]
            out.extra["trimp"] = s["trimp"]
            out.extra["strain_confidence"] = s["confidence"]

        if rmssd:
            self.rmssd_history.append(rmssd)
        if si:
            self.si_history.append(si)
        if out.rhr_bpm:
            self.rhr_history.append(out.rhr_bpm)
        return out
