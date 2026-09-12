"""Idea #3: SpO2 stability features.

Add per-epoch SpO2 features derived from the spo timeline:
  - rolling std of spo over +/-20min (+/-10 epochs), missing-aware
  - rolling min spo over the same window
  - fraction of VALID spo readings in the window (spo>0 & not nan)
  - night-level valid-spo fraction (broadcast to every epoch)

Hypothesis: during stable sleep SpO2 is present and low-variability; awake /
transition periods have gaps or jitter. spo==0 (and nan) treated as MISSING.

Base = the 19 baseline keys; we append the 4 new features -> 23 features.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from algo_sleepwindow import lib as L

WIN = 10  # +/-10 epochs = +/-20 min


def _spo_valid(night):
    """spo series with invalid (nan or <=0) set to nan."""
    s = L.epoch_series(night, "spo").astype(float)
    s = np.where((s > 0) & np.isfinite(s), s, np.nan)
    return s


def build_features(night):
    base_X, idxs, base_names = L.build_features_base(night)
    n = len(night["feats"])
    spo = _spo_valid(night)
    valid = np.isfinite(spo).astype(float)
    night_valid_frac = float(np.mean(valid)) if n else 0.0

    roll_std = np.full(n, np.nan)
    roll_min = np.full(n, np.nan)
    roll_vfrac = np.zeros(n)
    for e in range(n):
        lo = max(0, e - WIN)
        hi = min(n, e + WIN + 1)
        w = spo[lo:hi]
        wv = w[np.isfinite(w)]
        roll_vfrac[e] = len(wv) / (hi - lo)
        if len(wv) >= 2:
            roll_std[e] = np.std(wv)
            roll_min[e] = np.min(wv)
        elif len(wv) == 1:
            roll_std[e] = 0.0
            roll_min[e] = wv[0]

    # median-impute the nan rolling features (missing -> neutral)
    def _imp(a):
        m = np.nanmedian(a) if np.any(np.isfinite(a)) else 0.0
        return np.where(np.isfinite(a), a, m)

    roll_std = _imp(roll_std)
    roll_min = _imp(roll_min)

    extra = np.column_stack([
        roll_std[idxs],
        roll_min[idxs],
        roll_vfrac[idxs],
        np.full(len(idxs), night_valid_frac),
    ])
    X = np.hstack([base_X, extra])
    names = base_names + ["spo_roll_std", "spo_roll_min",
                          "spo_roll_vfrac", "spo_night_vfrac"]
    return X, idxs, names


if __name__ == "__main__":
    print("=== Idea #3: SpO2 stability ===")
    m = L.evaluate(build_features=build_features, tol=30,
                   sweep=True, label="idea3_spo2")
    print(f"\ncorrect@30 = {m['correct']}/{m['n']}  "
          f"({100*m['correct']/m['n']:.0f}%)")
    print(f"correct@60 = {m['correct60']}/{m['n']}  "
          f"({100*m['correct60']/m['n']:.0f}%)")
    print(f"median onset err = {m['median_onset_err']:.1f} min")
    print(f"median wake  err = {m['median_wake_err']:.1f} min")
    print(f"n_features = {m['n_features']}  "
          f"| thr={m['thr']} bridge={m['bridge']} min_run={m['min_run']}")
