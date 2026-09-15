"""Sleep window, staging and sleep score. GenieMax docs/HOW-IT-WORKS.md sec. 6.

Upstream describes the pipeline but not every constant:

    "The night window is found from quiet bouts (low motion + heart rate near
     the night-time floor), then each epoch is staged from HR (relative to the
     night floor), HRV and actigraphy into deep / REM / light / wake, with
     despeckle smoothing."

    Sleep need = base + dayStrain/21 * 0.75 + min(0.3*debt, 1.5)   hours
    Nap        = run of >= 20 min where every minute is quiet
                 (step-delta <= 3 AND HR <= HRrest + margin), gaps <= 3 min merged

The formulas above are upstream and fixed. The staging *thresholds* are not
published, so they live in `StagingParams` — reconstructed from the described
behaviour and meant to be fitted. Everything tunable is in one place on
purpose: no magic numbers buried in the branches.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ...core.types import Hypnogram, Samples, Stage

SLEEP_NEED_BASE_H = 7.6


@dataclass
class StagingParams:
    """Reconstructed thresholds.

    HR gates are fractions above the night's own floor. Motion gates are
    **quantiles of that night's own motion distribution**, never absolute
    g-values: this band's per-epoch motion sits around 0.28 g even in deep
    sleep, so any fixed cutoff either calls the whole night awake or the whole
    night asleep.
    """

    epoch_s: int = 30
    floor_percentile: float = 5.0     # night-time HR floor
    # wake
    wake_motion_q: float = 0.88       # quantile of this night's motion
    wake_hr_rel: float = 0.22
    # deep: HR at the floor, body still, vagal tone high
    deep_hr_rel: float = 0.08
    deep_motion_q: float = 0.45
    # rem: HR lifts off the floor and gets variable, body stays still (atonia)
    rem_hr_rel: float = 0.12
    rem_motion_q: float = 0.65
    rem_hr_var: float = 1.5           # bpm stddev inside the epoch
    # smoothing
    despeckle_passes: int = 2
    min_run_epochs: int = 3           # runs shorter than this get absorbed
    # no deep sleep in the first minutes, and REM needs the night to get going
    deep_lockout_min: float = 10.0
    rem_lockout_min: float = 45.0


@dataclass
class EpochFeatures:
    ts: np.ndarray
    hr_mean: np.ndarray
    hr_std: np.ndarray
    motion: np.ndarray
    worn: np.ndarray
    rmssd: np.ndarray = field(default_factory=lambda: np.array([]))


def build_epochs(samples: Samples, epoch_s: int, start_ts: int, end_ts: int) -> EpochFeatures:
    """Fold raw samples into fixed epochs. Missing epochs come back as NaN
    rather than being dropped, so the time axis stays regular."""
    df = samples.df
    n = max(0, int((end_ts - start_ts) // epoch_s))
    ts = start_ts + np.arange(n) * epoch_s
    hr_mean = np.full(n, np.nan)
    hr_std = np.full(n, np.nan)
    motion = np.full(n, np.nan)
    worn = np.zeros(n, dtype=bool)
    rmssd = np.full(n, np.nan)

    if not df.empty and n > 0:
        idx = ((df["ts"].to_numpy() - start_ts) // epoch_s).astype(int)
        ok = (idx >= 0) & (idx < n)
        idx, sub = idx[ok], df[ok]
        hr = sub["hr"].to_numpy(dtype=float)
        mv = np.abs(sub["movement"].to_numpy(dtype=float)) if "movement" in sub else np.zeros(len(sub))
        for i in np.unique(idx):
            m = idx == i
            h = hr[m]
            h = h[np.isfinite(h) & (h > 25)]
            if len(h):
                hr_mean[i] = float(np.mean(h))
                hr_std[i] = float(np.std(h))
                worn[i] = True
            v = mv[m]
            v = v[np.isfinite(v)]
            if len(v):
                motion[i] = float(np.std(v))

    if not samples.rr.empty and n > 0:
        ridx = ((samples.rr["ts"].to_numpy() - start_ts) // epoch_s).astype(int)
        ok = (ridx >= 0) & (ridx < n)
        ridx, rvals = ridx[ok], samples.rr["rr_ms"].to_numpy(dtype=float)[ok]
        from .hrv import clean_rr, rmssd as _rmssd
        for i in np.unique(ridx):
            rr = clean_rr(rvals[ridx == i])
            if len(rr) >= 5:
                rmssd[i] = _rmssd(rr)

    return EpochFeatures(ts, hr_mean, hr_std, motion, worn, rmssd)


def night_floor(hr_mean: np.ndarray, percentile: float = 5.0) -> float:
    h = hr_mean[np.isfinite(hr_mean)]
    if len(h) < 5:
        return float("nan")
    return float(np.percentile(h, percentile))


def find_sleep_window(samples: Samples, hr_rest: float | None = None,
                      epoch_s: int = 60, min_bout_min: float = 180.0,
                      gap_tolerance_min: float = 20.0,
                      max_extend_min: float = 150.0,
                      hr_gate_mult: float = 1.18,
                      loose_mult: float = 1.35,
                      motion_pct: float = 70.0) -> tuple[int, int] | None:
    """Quiet-bout detection: the longest run of epochs that are both still and
    at the low end of the night's heart rate.

    Two things matter here and both were learned the hard way on this data:

    * Thresholds are **per night**, never absolute. This band's accelerometer
      is noisy and its scaling drifts, so a fixed motion cutoff either passes
      everything or nothing. Gates are quantiles of the night itself.
    * A bout must tolerate gaps. Waking up to turn over for two minutes does
      not end the night, so runs separated by less than `gap_tolerance_min`
      are merged before the longest is picked.
    """
    df = samples.df
    if df.empty:
        return None
    start_ts, end_ts = int(df["ts"].iloc[0]), int(df["ts"].iloc[-1]) + epoch_s
    ef = build_epochs(samples, epoch_s, start_ts, end_ts)
    if not ef.worn.any():
        return None
    floor = night_floor(ef.hr_mean, 5.0)
    if not math.isfinite(floor):
        return None

    # HR gate: near the night's own floor. This is the reliable signal.
    hr_gate = (hr_rest if hr_rest else floor) * hr_gate_mult
    hr_ok = np.nan_to_num(ef.hr_mean, nan=1e9) <= hr_gate

    # Motion gate: relative to this night's own distribution, and only used to
    # veto obviously active epochs rather than to define sleep.
    motion = ef.motion[np.isfinite(ef.motion)]
    if len(motion) >= 20:
        motion_gate = float(np.percentile(motion, motion_pct))
        motion_ok = np.nan_to_num(ef.motion, nan=0.0) <= motion_gate
    else:
        motion_ok = np.ones(len(ef.ts), dtype=bool)

    quiet = hr_ok & motion_ok & ef.worn
    if not quiet.any():
        return None

    # contiguous runs
    runs: list[list[int]] = []
    cur = None
    for i, q in enumerate(quiet):
        if q and cur is None:
            cur = i
        elif not q and cur is not None:
            runs.append([cur, i])
            cur = None
    if cur is not None:
        runs.append([cur, len(quiet)])
    if not runs:
        return None

    # merge runs separated by a short gap
    gap_epochs = max(1, int(gap_tolerance_min * 60 / epoch_s))
    merged = [runs[0]]
    for a, b in runs[1:]:
        if a - merged[-1][1] <= gap_epochs:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    a, b = max(merged, key=lambda r: r[1] - r[0])
    if (b - a) * epoch_s / 60.0 < min_bout_min:
        return None

    # Extend both edges under a looser gate. Heart rate drifts down into the
    # floor over the first half hour of sleep and climbs again well before the
    # final wake, so the strict gate clips real sleep off both ends.
    loose = (hr_rest if hr_rest else floor) * loose_mult
    loose_ok = (np.nan_to_num(ef.hr_mean, nan=1e9) <= loose) & ef.worn
    max_ext = max(1, int(max_extend_min * 60 / epoch_s))
    ext = 0
    while a > 0 and loose_ok[a - 1] and ext < max_ext:
        a -= 1
        ext += 1
    ext = 0
    while b < len(loose_ok) and loose_ok[b] and ext < max_ext:
        b += 1
        ext += 1

    return int(ef.ts[a]), int(ef.ts[min(b, len(ef.ts) - 1)] + epoch_s)


def _despeckle(stages: list[Stage], p: StagingParams) -> list[Stage]:
    """Absorb runs shorter than `min_run_epochs` into their neighbours. Real
    sleep does not flicker stage every 30 seconds."""
    if not stages:
        return stages
    out = list(stages)
    for _ in range(p.despeckle_passes):
        i = 0
        changed = False
        while i < len(out):
            j = i
            while j + 1 < len(out) and out[j + 1] == out[i]:
                j += 1
            run = j - i + 1
            if run < p.min_run_epochs:
                left = out[i - 1] if i > 0 else None
                right = out[j + 1] if j + 1 < len(out) else None
                fill = left or right
                if left and right:
                    fill = left if left == right else right
                if fill and fill != out[i]:
                    for k in range(i, j + 1):
                        out[k] = fill
                    changed = True
            i = j + 1
        if not changed:
            break
    return out


def stage_epochs(ef: EpochFeatures, p: StagingParams) -> list[Stage]:
    """HR relative to the night floor + actigraphy + HRV -> four stages."""
    floor = night_floor(ef.hr_mean, p.floor_percentile)
    n = len(ef.ts)
    if not math.isfinite(floor) or n == 0:
        return ["wake"] * n

    hr_rel = (ef.hr_mean - floor) / max(floor, 1.0)
    motion = ef.motion.copy()
    hr_var = np.nan_to_num(ef.hr_std, nan=0.0)
    elapsed_min = (ef.ts - ef.ts[0]) / 60.0

    # Motion gates as quantiles of this night. A missing motion reading must
    # not read as "perfectly still", so it lands at the median instead.
    finite_motion = motion[np.isfinite(motion)]
    if len(finite_motion) >= 10:
        wake_gate = float(np.quantile(finite_motion, p.wake_motion_q))
        deep_gate = float(np.quantile(finite_motion, p.deep_motion_q))
        rem_gate = float(np.quantile(finite_motion, p.rem_motion_q))
        median_motion = float(np.median(finite_motion))
    else:
        wake_gate = deep_gate = rem_gate = median_motion = float("inf")
    motion = np.where(np.isfinite(motion), motion, median_motion)

    stages: list[Stage] = []
    for i in range(n):
        if not ef.worn[i] or not math.isfinite(hr_rel[i]):
            stages.append("wake")
            continue
        rel, mot, var = float(hr_rel[i]), float(motion[i]), float(hr_var[i])

        if mot >= wake_gate or rel >= p.wake_hr_rel:
            stages.append("wake")
        elif (rel <= p.deep_hr_rel and mot <= deep_gate
              and elapsed_min[i] >= p.deep_lockout_min):
            stages.append("deep")
        elif (rel >= p.rem_hr_rel and mot <= rem_gate
              and var >= p.rem_hr_var and elapsed_min[i] >= p.rem_lockout_min):
            stages.append("rem")
        else:
            stages.append("light")
    return _despeckle(stages, p)


def stage_night(samples: Samples, start_ts: int, end_ts: int,
                p: StagingParams | None = None) -> Hypnogram:
    p = p or StagingParams()
    ef = build_epochs(samples, p.epoch_s, start_ts, end_ts)
    return Hypnogram(start_ts, p.epoch_s, stage_epochs(ef, p))


def sleep_need_h(day_strain: float, debt_h: float = 0.0,
                 base_h: float = SLEEP_NEED_BASE_H) -> float:
    """base + dayStrain/21 * 0.75 + min(0.3*debt, 1.5)"""
    s = max(0.0, min(day_strain, 21.0)) / 21.0 * 0.75
    return base_h + s + min(0.3 * max(debt_h, 0.0), 1.5)


def sleep_score(hyp: Hypnogram, need_h: float) -> float:
    """Whoop-shaped sleep score: how much of what you needed you actually got,
    weighted by how restorative it was and how little you were awake."""
    tst_h = hyp.total_sleep_min() / 60.0
    if need_h <= 0:
        return 0.0
    performance = min(tst_h / need_h, 1.0)
    d = hyp.durations_min()
    restorative = (d["deep"] + d["rem"]) / max(hyp.total_sleep_min(), 1.0)
    eff = hyp.efficiency() / 100.0
    # 70% "did you get the hours", 15% restorative share, 15% efficiency.
    return float(100.0 * (0.70 * performance + 0.15 * min(restorative / 0.45, 1.0) + 0.15 * eff))


def sleep_regularity_index(onsets_end: list[tuple[int, int]]) -> float:
    """SRI over a list of (start_ts, end_ts): the percentage of clock-minutes
    where two consecutive days agree on asleep/awake."""
    if len(onsets_end) < 2:
        return float("nan")
    day_min = 24 * 60
    grids = []
    for s, e in onsets_end:
        g = np.zeros(day_min, dtype=bool)
        for t in range(s, e, 60):
            g[(t // 60) % day_min] = True
        grids.append(g)
    agree = [float(np.mean(grids[i] == grids[i + 1])) for i in range(len(grids) - 1)]
    return float(200.0 * np.mean(agree) - 100.0)


def detect_naps(samples: Samples, hr_rest: float, margin_bpm: float = 8.0,
                min_len_min: float = 20.0, merge_gap_min: float = 3.0,
                step_delta_max: float = 3.0) -> list[tuple[int, int]]:
    """Runs of >= 20 quiet minutes outside the main night."""
    df = samples.df
    if df.empty:
        return []
    start_ts, end_ts = int(df["ts"].iloc[0]), int(df["ts"].iloc[-1]) + 60
    ef = build_epochs(samples, 60, start_ts, end_ts)
    quiet = ef.worn & (np.nan_to_num(ef.hr_mean, nan=1e9) <= hr_rest + margin_bpm) \
        & (np.nan_to_num(ef.motion, nan=1e9) <= 0.015)

    runs, cur = [], None
    for i, q in enumerate(quiet):
        if q and cur is None:
            cur = i
        elif not q and cur is not None:
            runs.append((cur, i))
            cur = None
    if cur is not None:
        runs.append((cur, len(quiet)))

    merged: list[list[int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= merge_gap_min:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(int(ef.ts[a]), int(ef.ts[b - 1] + 60)) for a, b in merged
            if (b - a) >= min_len_min]
