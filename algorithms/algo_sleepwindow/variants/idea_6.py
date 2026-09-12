"""Idea #6: Actigraphy bouts.

Classic sleep/wake actigraphy: derive movement-burst features from the
mov_std / mov_max timeline. A "burst" = an epoch whose mov_std exceeds the
per-night 75th percentile. From the burst indicator build:
  - rolling count of bursts in +/-20min (+/-10 epochs)
  - time since last burst (epochs, capped)
  - local burst rate (fraction of bursts in a trailing window)
Also mirror the same for mov_max. These get appended to the base feature set.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from algo_sleepwindow import lib as L

WIN = 10          # +/-10 epochs = +/-20 min
CAP = 60          # cap "time since last burst" (epochs)


def _burst_feats(vals):
    """vals: 1D array over ALL epochs (nan where invalid). Returns dict of arrays."""
    n = len(vals)
    finite = vals[np.isfinite(vals)]
    if finite.size < 4:
        thr = np.inf
    else:
        thr = np.nanpercentile(finite, 75)
    burst = (vals >= thr) & np.isfinite(vals)  # bool per epoch

    # rolling count in +/-WIN (centered)
    roll_cnt = np.zeros(n)
    # trailing burst rate over last WIN epochs
    trail_rate = np.zeros(n)
    # time since last burst (epochs), capped
    since = np.full(n, float(CAP))
    last = -10 ** 6
    bi = burst.astype(float)
    csum = np.concatenate([[0.0], np.cumsum(bi)])
    for e in range(n):
        a = max(0, e - WIN)
        b = min(n, e + WIN + 1)
        roll_cnt[e] = csum[b] - csum[a]
        ta = max(0, e - WIN)
        trail_rate[e] = (csum[e + 1] - csum[ta]) / max(1, e + 1 - ta)
        if burst[e]:
            last = e
        since[e] = min(CAP, e - last) if last > -10 ** 5 else float(CAP)
    return {
        "roll_cnt": roll_cnt,
        "trail_rate": trail_rate,
        "since": since,
    }


def build_features(night):
    # base features
    Xb, idxs, names = L.build_features_base(night)

    mov_std = L.epoch_series(night, "mov_std")
    mov_max = L.epoch_series(night, "mov_max")

    fs = _burst_feats(mov_std)
    fm = _burst_feats(mov_max)

    extra_names = [
        "acti_std_rollcnt", "acti_std_trailrate", "acti_std_since",
        "acti_max_rollcnt", "acti_max_trailrate", "acti_max_since",
    ]
    extra_cols = []
    for e in idxs:
        extra_cols.append([
            fs["roll_cnt"][e], fs["trail_rate"][e], fs["since"][e],
            fm["roll_cnt"][e], fm["trail_rate"][e], fm["since"][e],
        ])
    Xe = np.array(extra_cols, dtype=float)
    X = np.hstack([Xb, Xe])
    return X, idxs, names + extra_names


if __name__ == "__main__":
    m = L.evaluate(build_features=build_features, tol=30, sweep=True,
                   label="idea6_actigraphy")
    print()
    print(f"correct@30 = {m['correct']}/{m['n']}")
    print(f"correct@60 = {m['correct60']}/{m['n']}")
    print(f"median onset err = {m['median_onset_err']:.1f} min")
    print(f"median wake  err = {m['median_wake_err']:.1f} min")
    print(f"n_features = {m['n_features']}")
    print(f"best thr/bridge/min_run = {m['thr']}/{m['bridge']}/{m['min_run']}")
