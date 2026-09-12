"""Idea #4: Proper HRV feature set.

From the rmssd + rr_mean timeline, build:
  - per-night z-scored rmssd (HRV rises in sleep -> positive z during bout)
  - rolling rmssd mean over +-20min (+-10 epochs)
  - rolling rmssd z (rolling mean, night-normalized)
  - rmssd / rr_mean ratio (normalized HRV, removes HR-length dependence)
  - coefficient-of-variation proxy: rolling std / rolling mean of rmssd
  - rr_mean per-night z (longer RR intervals = lower HR = sleep)

Appended to the 19 base features. HistGBT handles NaN natively, so gaps
(rmssd present ~35% of epochs) are left as NaN rather than fabricated.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from algo_sleepwindow import lib as L


def _roll_nanmean(x, half):
    """Centered rolling nanmean with window +-half epochs."""
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        seg = x[lo:hi]
        m = seg[~np.isnan(seg)]
        if m.size > 0:
            out[i] = m.mean()
    return out


def _roll_nanstd(x, half):
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        seg = x[lo:hi]
        m = seg[~np.isnan(seg)]
        if m.size > 1:
            out[i] = m.std()
    return out


def build_features(night):
    # base 19
    Xb, idxs, names = L.build_features_base(night)

    rmssd = L.epoch_series(night, "rmssd")
    rr = L.epoch_series(night, "rr_mean")

    valid = ~np.isnan(rmssd)
    if valid.sum() >= 3:
        mu, sd = np.nanmean(rmssd), np.nanstd(rmssd)
    else:
        mu, sd = np.nan, np.nan
    sd = sd if (sd and sd > 1e-6) else 1.0
    rmssd_z = (rmssd - mu) / sd

    rvalid = ~np.isnan(rr)
    if rvalid.sum() >= 3:
        rmu, rsd = np.nanmean(rr), np.nanstd(rr)
    else:
        rmu, rsd = np.nan, np.nan
    rsd = rsd if (rsd and rsd > 1e-6) else 1.0
    rr_z = (rr - rmu) / rsd

    roll_mean = _roll_nanmean(rmssd, 10)   # +-20 min
    roll_std = _roll_nanstd(rmssd, 10)
    roll_z = (roll_mean - mu) / sd
    cov = roll_std / roll_mean             # coefficient of variation proxy
    ratio = rmssd / rr                     # normalized HRV

    extra_keys = ["rmssd_z", "rmssd_roll20", "rmssd_roll_z",
                  "rmssd_cov", "rmssd_rr_ratio", "rr_z"]
    extra_series = [rmssd_z, roll_mean, roll_z, cov, ratio, rr_z]

    extra_rows = []
    for e in idxs:
        extra_rows.append([s[e] for s in extra_series])
    extra_rows = np.array(extra_rows, dtype=float)

    X = np.hstack([Xb, extra_rows])
    return X, idxs, names + extra_keys


if __name__ == "__main__":
    print("=== Idea #4: Proper HRV feature set ===")
    m = L.evaluate(build_features=build_features, tol=30, sweep=True,
                   label="idea4_hrv")
    print()
    print(f"correct@30 = {m['correct']}/{m['n']} "
          f"({100*m['correct']/m['n']:.0f}%)")
    print(f"correct@60 = {m['correct60']}/{m['n']} "
          f"({100*m['correct60']/m['n']:.0f}%)")
    print(f"median onset err = {m['median_onset_err']:.1f} min")
    print(f"median wake  err = {m['median_wake_err']:.1f} min")
    print(f"n_features = {m['n_features']}")
    print(f"best params: thr={m['thr']} bridge={m['bridge']} "
          f"min_run={m['min_run']}")
