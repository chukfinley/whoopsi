"""GenieMax, wired together.

Port of the published formula set in satayutata/geniemax-core
(docs/HOW-IT-WORKS.md, MIT). Every constant that upstream publishes is used
verbatim; the handful upstream leaves open (strain tau, staging thresholds,
sleep-score weighting) is collected in explicit parameter objects so they can
be fitted instead of guessed in place.

The algorithm is stateful across days on purpose: baselines and CTL/ATL are
recursive. Feed days in chronological order, or call `reset()` between runs.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.base import DailyScoreAlgorithm, SleepStageAlgorithm
from ...core.baseline import BaselineSet
from ...core.registry import register
from ...core.types import DailyScores, DayInput, Hypnogram, NightInput, Profile
from . import energy, fitness, hrv, recovery as rec, sleep as slp, strain as stn, zones


@register
class GenieMax(DailyScoreAlgorithm, SleepStageAlgorithm):
    name = "geniemax"
    version = "1.0"
    source = "satayutata/geniemax-core docs/HOW-IT-WORKS.md (MIT)"
    license = "MIT"

    def __init__(self, profile: Profile | None = None,
                 tau: float = stn.TAU_DEFAULT,
                 staging: slp.StagingParams | None = None,
                 baseline_alpha: float = 1.0 / 14.0,
                 min_observations: int = 7) -> None:
        self.profile = profile or Profile()
        self.tau = tau
        self.staging = staging or slp.StagingParams()
        self.epoch_s = self.staging.epoch_s
        self._baseline_alpha = baseline_alpha
        self._min_obs = min_observations
        self.reset()

    def reset(self) -> None:
        self.baselines = BaselineSet(self._baseline_alpha, self._min_obs)
        self.load: stn.Load | None = None
        self.strain_history: list[float] = []
        self.sleep_debt_h: float = 0.0

    # ── sleep staging ────────────────────────────────────────────────────
    def stage_night(self, night: NightInput) -> Hypnogram:
        return slp.stage_night(night.samples, night.start_ts, night.end_ts, self.staging)

    # ── daily scores ─────────────────────────────────────────────────────
    def score_day(self, day: DayInput) -> DailyScores:
        prof = day.profile or self.profile
        out = DailyScores(day=day.day)

        # --- night-derived vitals: HRV, RHR, respiratory rate, sleep -------
        hyp = None
        if day.night is not None and not day.night.samples.empty:
            night = day.night
            hyp = self.stage_night(night)
            out.efficiency = hyp.efficiency()

            h = hrv.analyse(night.samples.rr_ms())
            if math.isfinite(h.rmssd):
                out.hrv_ms = h.rmssd
                out.extra["sdnn_ms"] = h.sdnn
                out.extra["hrv_balance"] = h.balance
                out.extra["baevsky_si"] = h.stress_index

            hr = night.samples.df["hr"].to_numpy(dtype=float)
            hr = hr[np.isfinite(hr) & (hr > 25)]
            if len(hr) >= 10:
                # resting HR = the floor of the night, not its mean
                out.rhr_bpm = float(np.percentile(hr, 5))

            if "resp_rate" in night.samples.df.columns:
                rr_series = night.samples.df["resp_rate"].to_numpy(dtype=float)
                rr_series = rr_series[np.isfinite(rr_series) & (rr_series > 4)]
                if len(rr_series):
                    out.resp_rate = float(np.median(rr_series))

        # --- strain from the whole day ------------------------------------
        hr_rest = out.rhr_bpm or 60.0
        hrmax = zones.hr_max(prof.age)
        day_strain = 0.0
        if not day.samples.empty:
            d = day.samples.df
            hr = d["hr"].to_numpy(dtype=float)
            valid = np.isfinite(hr) & (hr > 25)
            if valid.sum() >= 10:
                ts = d["ts"].to_numpy(dtype=float)
                dt_min = np.diff(ts, prepend=ts[0] - 1.0) / 60.0
                dt_min = np.clip(dt_min, 0.0, 1.0)  # a sync gap is not training
                hrr = zones.hr_reserve(hr[valid], hr_rest, hrmax)
                trimp = stn.trimp_total(hrr, dt_min[valid], prof.sex)
                day_strain = stn.day_strain(trimp, self.tau)
                out.strain = day_strain
                out.extra["trimp"] = trimp

                z_min = zones.minutes_per_zone(hrr, dt_min[valid])
                for zi, mins in z_min.items():
                    out.extra[f"zone{zi}_min"] = mins

                out.calories_kcal = energy.blended_kcal(
                    hr[valid], hrr, dt_min[valid], prof.weight_kg,
                    prof.height_cm, prof.age, prof.sex, prof.lean_mass_kg)

        # --- training load -------------------------------------------------
        self.strain_history.append(day_strain)
        self.load = stn.update_load(self.load, day_strain, self.strain_history)
        out.extra["ctl"] = self.load.ctl
        out.extra["atl"] = self.load.atl
        out.extra["tsb"] = self.load.tsb
        if math.isfinite(self.load.acwr):
            out.extra["acwr"] = self.load.acwr

        # --- sleep score + debt --------------------------------------------
        if hyp is not None:
            need = slp.sleep_need_h(day_strain, self.sleep_debt_h)
            out.sleep_score = slp.sleep_score(hyp, need)
            out.extra["sleep_need_h"] = need
            tst_h = hyp.total_sleep_min() / 60.0
            out.extra["tst_h"] = tst_h
            # debt decays as you pay it back, and is capped so one bad week
            # does not poison the model forever
            self.sleep_debt_h = max(0.0, min(self.sleep_debt_h + (need - tst_h), 12.0))
            out.extra["sleep_debt_h"] = self.sleep_debt_h

        # --- baselines -> recovery -----------------------------------------
        z_hrv = self.baselines.observe("hrv", out.hrv_ms)
        z_rhr = self.baselines.observe("rhr", out.rhr_bpm)
        z_rr = self.baselines.observe("resp", out.resp_rate)
        z_sleep = self.baselines.observe("sleep", out.sleep_score)
        out.recovery = rec.recovery(z_hrv, z_rhr, z_rr, z_sleep)
        for k, z in (("z_hrv", z_hrv), ("z_rhr", z_rhr), ("z_rr", z_rr), ("z_sleep", z_sleep)):
            if z is not None:
                out.extra[k] = z

        pen = rec.illness_penalty(None, z_rr, z_rhr)
        out.readiness = rec.readiness(out.recovery, out.sleep_score, self.load.tsb_norm, pen)

        # --- fitness -------------------------------------------------------
        if out.rhr_bpm:
            out.vo2max = zones.vo2max(hrmax, out.rhr_bpm)
            out.fitness_age = fitness.fitness_age(out.vo2max, out.rhr_bpm, prof.sex, prof.body_fat)

        return out
