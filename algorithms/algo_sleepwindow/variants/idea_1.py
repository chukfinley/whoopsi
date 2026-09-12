"""IDEA #1: HR dynamics++

Keep ALL base features, append:
  - HR 1st derivative (diff of hr_mean over epoch timeline)
  - HR 2nd derivative (diff-of-diff)
  - very-long rolling HR baseline (+-60min = +-30 epochs, +-90min = +-45 epochs)
  - deviation of hr_mean from each long baseline

All computed over the per-night hr_mean timeline (nan-aware), then emitted
only for valid epochs in the same order as base features.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L


def _nan_rolling_mean(x, half):
    """Centered rolling mean over window +-half epochs, nan-aware."""
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        seg = x[a:b]
        m = np.nanmean(seg) if np.any(~np.isnan(seg)) else np.nan
        out[i] = m
    return out


def build_features(night):
    keys = L.BASE_KEYS
    hr = L.epoch_series(night, "hr_mean")  # over ALL epochs, nan where invalid

    # 1st / 2nd derivative over the timeline (nan-safe via forward/back fill for diff)
    d1 = np.full_like(hr, np.nan)
    d1[1:] = hr[1:] - hr[:-1]
    d2 = np.full_like(hr, np.nan)
    d2[1:] = d1[1:] - d1[:-1]

    base60 = _nan_rolling_mean(hr, 30)   # +-60 min
    base90 = _nan_rolling_mean(hr, 45)   # +-90 min
    dev60 = hr - base60
    dev90 = hr - base90

    extra_names = ["hr_d1", "hr_d2", "hr_base60", "hr_base90", "hr_dev60", "hr_dev90"]
    extras = [d1, d2, base60, base90, dev60, dev90]

    rows, idxs = [], []
    for e, f in enumerate(night["feats"]):
        if f is None:
            continue
        row = [f.get(k, 0.0) for k in keys]
        for arr in extras:
            v = arr[e]
            row.append(0.0 if (v is None or np.isnan(v)) else float(v))
        rows.append(row)
        idxs.append(e)
    return np.array(rows, dtype=float), np.array(idxs), list(keys) + extra_names


if __name__ == "__main__":
    m = L.evaluate(build_features=build_features, tol=30, sweep=True,
                   label="idea1_hrdyn++")
    print(f"\nRESULT idea1_hrdyn++:")
    print(f"  correct@30 = {m['correct']}/{m['n']}")
    print(f"  correct@60 = {m['correct60']}/{m['n']}")
    print(f"  median onset err = {m['median_onset_err']:.1f} min")
    print(f"  median wake err  = {m['median_wake_err']:.1f} min")
    print(f"  n_features = {m['n_features']}")
    print(f"  best params thr/bridge/min_run = {m['thr']}/{m['bridge']}/{m['min_run']}")
