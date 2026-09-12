"""Idea #10: HR percentile context features.

Add trailing/leading HR percentile features on top of the base 19:
  - hr_pct_trail3h : percentile rank of current hr_mean within trailing 3h
  - hr_pct_night   : percentile rank of current hr_mean within whole night
  - hr_gap_min     : (current hr_mean) - (night-min hr_mean)
  - hr_gap_min_z   : hr_gap_min normalized by night hr range (robust)
  - hr_pct_lead1h  : percentile rank within a centered +/-1h window (local ctx)

Hypothesis: sleep = HR near the night minimum, so low percentile rank / small
gap-to-min should be a strong, night-normalized "asleep" signal that the raw
hr_mean / hr_z features don't capture directly.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L


def _pct_rank_trailing(vals, win):
    """For each i, fraction of finite vals[j] (j in (i-win, i]) that are <= vals[i].
    Returns nan where vals[i] is nan. 0=lowest HR in window (deep asleep-ish)."""
    n = len(vals)
    out = np.full(n, np.nan)
    for i in range(n):
        vi = vals[i]
        if not np.isfinite(vi):
            continue
        lo = max(0, i - win + 1)
        w = vals[lo:i + 1]
        w = w[np.isfinite(w)]
        if len(w) < 3:
            continue
        out[i] = float(np.mean(w <= vi))
    return out


def _pct_rank_centered(vals, half):
    n = len(vals)
    out = np.full(n, np.nan)
    for i in range(n):
        vi = vals[i]
        if not np.isfinite(vi):
            continue
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        w = vals[lo:hi]
        w = w[np.isfinite(w)]
        if len(w) < 3:
            continue
        out[i] = float(np.mean(w <= vi))
    return out


def build_features(night):
    # base rows / idxs / names
    Xb, idxs, names = L.build_features_base(night)

    hr = L.epoch_series(night, "hr_mean")
    finite = hr[np.isfinite(hr)]
    if len(finite) >= 3:
        night_min = np.nanmin(hr)
        night_max = np.nanmax(hr)
        night_rng = max(night_max - night_min, 1e-6)
    else:
        night_min, night_rng = 0.0, 1.0

    WIN_3H = 90          # 90 * 2min = 180 min = 3h
    HALF_1H = 30         # +/-30 epochs = +/-1h

    pct_trail = _pct_rank_trailing(hr, WIN_3H)
    pct_lead = _pct_rank_centered(hr, HALF_1H)

    # whole-night percentile rank of each epoch's hr_mean
    order = np.full(len(hr), np.nan)
    if len(finite) >= 3:
        for i in range(len(hr)):
            if np.isfinite(hr[i]):
                order[i] = float(np.mean(finite <= hr[i]))

    gap = hr - night_min                     # >=0, distance above night min
    gap_z = gap / night_rng                  # 0..1

    extra_rows = []
    for e in idxs:
        extra_rows.append([
            pct_trail[e] if np.isfinite(pct_trail[e]) else 0.5,
            order[e] if np.isfinite(order[e]) else 0.5,
            gap[e] if np.isfinite(gap[e]) else 0.0,
            gap_z[e] if np.isfinite(gap_z[e]) else 0.5,
            pct_lead[e] if np.isfinite(pct_lead[e]) else 0.5,
        ])
    extra = np.array(extra_rows, dtype=float)
    X = np.hstack([Xb, extra])
    names = names + ["hr_pct_trail3h", "hr_pct_night", "hr_gap_min",
                     "hr_gap_min_z", "hr_pct_lead1h"]
    return X, idxs, names


if __name__ == "__main__":
    import json
    OUT = Path(__file__).resolve().parent / "idea_10_result.json"
    # Baseline (given): correct@30=46/77, @60=59/77
    B30, B60 = 46, 59
    res = L.evaluate(build_features=build_features, label="idea10_hrpct")
    beat = (res['correct'] > B30) or (res['correct'] == B30 and res['correct60'] > B60)
    summary = {
        "correct30": res['correct'], "correct60": res['correct60'],
        "n": res['n'], "median_onset_err": res['median_onset_err'],
        "median_wake_err": res['median_wake_err'],
        "n_features": res['n_features'],
        "best_params": f"thr={res['thr']}/bridge={res['bridge']}/min_run={res['min_run']}",
        "beats_baseline": bool(beat),
        "baseline30": B30, "baseline60": B60,
    }
    with open(OUT, "w") as fh:
        json.dump(summary, fh, indent=2)
    print("RESULT " + json.dumps(summary))
