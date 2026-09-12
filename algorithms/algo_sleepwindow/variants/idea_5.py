"""Idea #5: Respiration-stability proxy features.

Add to the base 19 features:
  - resp_hrstd_rollvar : rolling variance of hr_std over +-30min
    (breathing-regularity proxy; sleep -> steadier hr_std)
  - resp_lf_osc        : std of hr_z_roll over +-30min
    (low-frequency oscillation proxy)
Plus a couple of closely-related variants of the same idea so the model can
pick whichever carries signal:
  - resp_hrstd_med     : rolling median of hr_std over +-30min (level)
  - resp_rr_rollstd    : rolling std of rr_mean over +-30min (resp-rate stability)

Everything is built from cached per-epoch SCALAR timelines (2-min epochs).
+-30min == +-15 epochs.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from algo_sleepwindow import lib as L

HALF = 15  # +-30 min at 2-min epochs


def _roll(x, half, fn):
    """Centered rolling stat over window [i-half, i+half], nan-aware."""
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = x[lo:hi]
        seg = seg[~np.isnan(seg)]
        if seg.size >= 3:
            out[i] = fn(seg)
    return out


def build_features(night):
    # base rows
    Xb, idxs, names = L.build_features_base(night)

    # full-epoch timelines
    hr_std = L.epoch_series(night, "hr_std")
    hr_z_roll = L.epoch_series(night, "hr_z_roll")
    rr_mean = L.epoch_series(night, "rr_mean")

    resp_hrstd_rollvar = _roll(hr_std, HALF, np.var)
    resp_lf_osc = _roll(hr_z_roll, HALF, np.std)
    resp_hrstd_med = _roll(hr_std, HALF, np.median)
    resp_rr_rollstd = _roll(rr_mean, HALF, np.std)

    extra = np.column_stack([
        resp_hrstd_rollvar[idxs],
        resp_lf_osc[idxs],
        resp_hrstd_med[idxs],
        resp_rr_rollstd[idxs],
    ])
    # nan -> 0 (HistGBT tolerates nan too, but keep base convention)
    extra = np.nan_to_num(extra, nan=0.0)

    X = np.column_stack([Xb, extra])
    names = names + [
        "resp_hrstd_rollvar", "resp_lf_osc",
        "resp_hrstd_med", "resp_rr_rollstd",
    ]
    return X, idxs, names


if __name__ == "__main__":
    res = L.evaluate(build_features=build_features, tol=30, sweep=True,
                     label="idea5_resp")
    print()
    print("=== IDEA #5 RESPIRATION PROXY — FINAL ===")
    print(f"correct@30      : {res['correct']}/{res['n']}")
    print(f"correct@60      : {res['correct60']}/{res['n']}")
    print(f"median onset err: {res['median_onset_err']:.1f} min")
    print(f"median wake  err: {res['median_wake_err']:.1f} min")
    print(f"n_features      : {res['n_features']}")
    print(f"best params     : thr={res['thr']} bridge={res['bridge']} "
          f"min_run={res['min_run']}")
