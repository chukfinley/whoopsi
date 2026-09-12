"""Idea #7: Gyro-focused sleep-window detector.

Emphasize gyro dynamics:
  - gy_mean / gy_std raw
  - per-night z-scores of gy_mean, gy_std (still-vs-active relative to THIS night)
  - rolling gyro activity over +/-10min (5 epochs) and +/-30min (15 epochs)
  - "current low-gyro stretch length" per epoch (how long we've been below the
    night's low-gyro threshold up to here) + symmetric surrounding low-gyro run
  - gyro slope (local derivative)
Plus HR core (hr_mean, hr_min, hr_z, hr_below_med, rmssd) and circadian
(hod_sin, hod_cos, hr_z). Test whether gyro+HR beats the full 19-feat base set.

Run from /home/user/git/whoop/algorithms:
    python3 algo_sleepwindow/variants/idea_7.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from algo_sleepwindow import lib as L


def _nanz(a):
    """Per-night z-score of an array, nan-safe."""
    m = np.nanmean(a)
    s = np.nanstd(a)
    if not np.isfinite(s) or s < 1e-9:
        return np.zeros_like(a)
    z = (a - m) / s
    return np.nan_to_num(z, nan=0.0)


def _roll_mean(a, half):
    """Centered rolling mean over +/-half epochs, nan-safe."""
    n = len(a)
    out = np.zeros(n)
    filled = np.nan_to_num(a, nan=np.nanmean(a) if np.isfinite(np.nanmean(a)) else 0.0)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = np.mean(filled[lo:hi])
    return out


def _low_stretch(a, thr):
    """For each epoch, length (in epochs) of the contiguous low (<=thr) run it
    belongs to. High-activity epochs get 0."""
    n = len(a)
    low = np.nan_to_num(a, nan=1e9) <= thr
    out = np.zeros(n)
    i = 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            out[i:j] = (j - i)
            i = j
        else:
            i += 1
    return out


def _slope(a):
    """Local first difference (centered), nan-safe."""
    filled = np.nan_to_num(a, nan=np.nanmean(a) if np.isfinite(np.nanmean(a)) else 0.0)
    g = np.gradient(filled)
    return g


NAMES = [
    "gy_mean", "gy_std",
    "gy_mean_z", "gy_std_z",
    "gy_roll10", "gy_roll30",
    "gy_roll10_z", "gy_roll30_z",
    "gy_low_stretch", "gy_slope",
    "gy_below_lowq",
    "hr_mean", "hr_min", "hr_z", "hr_below_med", "rmssd",
    "hod_sin", "hod_cos",
]


def build_features(night):
    gm = L.epoch_series(night, "gy_mean")
    gs = L.epoch_series(night, "gy_std")

    gm_z = _nanz(gm)
    gs_z = _nanz(gs)

    r10 = _roll_mean(gm, 5)     # +/-10 min
    r30 = _roll_mean(gm, 15)    # +/-30 min
    r10z = _nanz(r10)
    r30z = _nanz(r30)

    # low-gyro threshold = 40th percentile of this night's gyro activity
    finite = gm[np.isfinite(gm)]
    if finite.size:
        thr = np.percentile(finite, 40)
        lowq = np.percentile(finite, 25)
    else:
        thr = 0.0
        lowq = 0.0
    stretch = _low_stretch(gm, thr)
    slope = _slope(gm)
    below_lowq = (np.nan_to_num(gm, nan=1e9) <= lowq).astype(float)

    rows, idxs = [], []
    for e, f in enumerate(night["feats"]):
        if f is None:
            continue
        rows.append([
            f.get("gy_mean", 0.0), f.get("gy_std", 0.0),
            gm_z[e], gs_z[e],
            r10[e], r30[e],
            r10z[e], r30z[e],
            stretch[e], slope[e],
            below_lowq[e],
            f.get("hr_mean", 0.0), f.get("hr_min", 0.0), f.get("hr_z", 0.0),
            f.get("hr_below_med", 0.0), f.get("rmssd", 0.0),
            f.get("hod_sin", 0.0), f.get("hod_cos", 0.0),
        ])
        idxs.append(e)
    return np.array(rows, dtype=float), np.array(idxs), list(NAMES)


if __name__ == "__main__":
    print("=== Idea #7: Gyro-focused ===")
    res = L.evaluate(build_features=build_features, tol=30, sweep=True,
                     label="idea7-gyro")
    print()
    print(f"correct@30 = {res['correct']}/{res['n']} ({100*res['correct']/res['n']:.0f}%)")
    print(f"correct@60 = {res['correct60']}/{res['n']} ({100*res['correct60']/res['n']:.0f}%)")
    print(f"median onset err = {res['median_onset_err']:.1f} min")
    print(f"median wake  err = {res['median_wake_err']:.1f} min")
    print(f"n_features = {res['n_features']}")
    print(f"best params: thr={res['thr']} bridge={res['bridge']} min_run={res['min_run']}")
