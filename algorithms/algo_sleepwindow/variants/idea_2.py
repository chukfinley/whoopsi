"""Idea #2: Skin-temperature trend features.

Add per-epoch skin-temp features on top of the baseline 19:
  - temp slope over +-20min (linear fit on interpolated tmp)
  - temp z-score per night
  - temp rise-from-evening-baseline (asleep skin temp rises)
  - interpolated temp value + validity flag

tmp is 0 or NaN when missing -> mask, interpolate, ffill/bfill gracefully.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
from algo_sleepwindow import lib as L


def _clean_tmp(night):
    """Return interpolated tmp array over ALL epochs + validity mask.

    0 and NaN treated as missing. Linear interpolation between valid points,
    forward/back fill at the ends. If a night has no valid temp -> all NaN.
    """
    t = L.epoch_series(night, "tmp").astype(float)
    valid = np.isfinite(t) & (t > 1.0)  # >1C to drop 0/near-0 sentinels
    n = len(t)
    out = np.full(n, np.nan)
    idx = np.where(valid)[0]
    if len(idx) >= 2:
        out = np.interp(np.arange(n), idx, t[idx])
    elif len(idx) == 1:
        out[:] = t[idx[0]]
    return out, valid


def _slope(y, half=10):
    """Local linear slope (per epoch) over +-half window. y has no NaN."""
    n = len(y)
    s = np.zeros(n)
    xs = np.arange(-half, half + 1, dtype=float)
    xden = (xs * xs).sum()
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        yy = y[a:b]
        xx = np.arange(a, b, dtype=float) - i
        xx -= xx.mean()
        yc = yy - yy.mean()
        d = (xx * xx).sum()
        s[i] = (xx * yc).sum() / d if d > 0 else 0.0
    return s


def build_features(night):
    Xb, idxs, names = L.build_features_base(night)
    tmp, valid = _clean_tmp(night)
    has_temp = np.isfinite(tmp).any()

    if not has_temp:
        tz = np.zeros(len(tmp))
        tslope = np.zeros(len(tmp))
        trise = np.zeros(len(tmp))
        tval = np.zeros(len(tmp))
        tflag = np.zeros(len(tmp))
    else:
        m = np.nanmean(tmp)
        sd = np.nanstd(tmp)
        tz = (tmp - m) / sd if sd > 1e-6 else np.zeros(len(tmp))
        tz = np.nan_to_num(tz, nan=0.0)
        yfill = np.nan_to_num(tmp, nan=m)
        tslope = _slope(yfill, half=10)  # +-20min
        # evening baseline: median of first valid quarter of the night
        vi = np.where(np.isfinite(tmp))[0]
        base_n = max(3, len(vi) // 4)
        base = np.nanmedian(tmp[vi[:base_n]])
        trise = np.nan_to_num(yfill - base, nan=0.0)
        tval = yfill - m  # centered temp value
        tflag = valid.astype(float)

    extra = np.column_stack([
        tz[idxs], tslope[idxs], trise[idxs], tval[idxs], tflag[idxs],
    ])
    X = np.hstack([Xb, extra])
    names = names + ["tmp_z", "tmp_slope20", "tmp_rise", "tmp_centered", "tmp_valid"]
    return X, idxs, names


if __name__ == "__main__":
    m = L.evaluate(build_features=build_features, tol=30, sweep=True,
                   label="idea2-temp")
    print("\nRESULT SUMMARY")
    print(f"  correct@30 = {m['correct']}/{m['n']}")
    print(f"  correct@60 = {m['correct60']}/{m['n']}")
    print(f"  median onset err = {m['median_onset_err']:.1f} min")
    print(f"  median wake  err = {m['median_wake_err']:.1f} min")
    print(f"  n_features = {m['n_features']}")
    print(f"  best thr/bridge/min_run = {m['thr']}/{m['bridge']}/{m['min_run']}")
