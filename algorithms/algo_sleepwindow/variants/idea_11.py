"""Idea #11: Temp x HR interaction cross-terms added to base features.

Non-linear cross terms the tree may not split on easily:
  - hr_z * tmp_z        (both drop at sleep onset -> product large+ when asleep)
  - hr_z * mov_std      (low HR AND stillness)
  - hr_below_med * hr_z_roll     (asleep-ness proxies interacting)
  - hr_below_med * (1 - mov_roll_norm)  (below-median HR while still)
  - tmp_z * mov_std
tmp_z / mov_roll are z-scored / normalized within the night from the timeline.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from algo_sleepwindow import lib as L

BASE = L.BASE_KEYS


def _znight(a):
    m = np.nanmean(a)
    s = np.nanstd(a)
    if not np.isfinite(s) or s < 1e-6:
        return np.zeros_like(a)
    z = (a - m) / s
    return np.nan_to_num(z, nan=0.0)


def build_features(night):
    # night-level derived timelines
    tmp = L.epoch_series(night, "tmp")
    mov_roll = L.epoch_series(night, "mov_roll")
    tmp_z = _znight(tmp)
    mr = mov_roll.copy()
    mr = np.nan_to_num(mr, nan=np.nanmean(mr) if np.isfinite(np.nanmean(mr)) else 0.0)
    mr_max = np.nanmax(mr) if np.isfinite(np.nanmax(mr)) and np.nanmax(mr) > 1e-6 else 1.0
    mr_norm = mr / mr_max  # 0..1, high=moving
    still = 1.0 - mr_norm   # high=still

    rows, idxs = [], []
    for e, f in enumerate(night["feats"]):
        if f is None:
            continue
        base = [f.get(k, 0.0) for k in BASE]
        hr_z = f.get("hr_z", 0.0)
        hr_bm = f.get("hr_below_med", 0.0)
        hr_zr = f.get("hr_z_roll", 0.0)
        mov_std = f.get("mov_std", 0.0)
        cross = [
            hr_z * tmp_z[e],
            hr_z * mov_std,
            hr_bm * hr_zr,
            hr_bm * still[e],
            tmp_z[e] * mov_std,
            hr_z * still[e],
        ]
        rows.append(base + cross)
        idxs.append(e)
    names = list(BASE) + [
        "hrz_x_tmpz", "hrz_x_movstd", "hrbm_x_hrzr",
        "hrbm_x_still", "tmpz_x_movstd", "hrz_x_still",
    ]
    return np.array(rows, dtype=float), np.array(idxs), names


if __name__ == "__main__":
    print("=== BASELINE (base 19 feats) ===")
    L.evaluate(build_features=L.build_features_base, label="base19")
    print("=== IDEA 11 (base + 6 interaction terms) ===")
    m = L.evaluate(build_features=build_features, label="idea11")
    print()
    print(f"RESULT idea11: correct@30={m['correct']}/{m['n']} "
          f"correct@60={m['correct60']}/{m['n']} "
          f"onErr={m['median_onset_err']:.1f} wakeErr={m['median_wake_err']:.1f} "
          f"feats={m['n_features']} "
          f"thr/bridge/min_run={m['thr']}/{m['bridge']}/{m['min_run']}")
