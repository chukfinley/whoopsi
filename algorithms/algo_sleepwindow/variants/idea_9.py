"""Idea #9: Rich circadian features.

Augment the base feature set with a richer circadian encoding built from each
epoch's local timestamp:
  - hours-from-local-midnight (signed, wrapped to [-12, 12])
  - hours-from-typical-sleep-onset  (anchor 01:00, wrapped)
  - a night-prior gaussian bump centered ~03:00 (peak sleep-likelihood)
  - hod_sin/hod_cos second harmonic (2x frequency)

These are added on top of the 19 base features. Everything else (HistGBT model,
post-proc sweep) stays identical to the baseline so the delta is attributable to
the new circadian features.
"""
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from algo_sleepwindow import lib as L

TWO_PI = 2.0 * math.pi


def _local_hour(ts):
    """Fractional local hour-of-day in [0, 24)."""
    dt = datetime.fromtimestamp(ts, L.TZ)
    return dt.hour + dt.minute / 60.0 + dt.second / 3600.0


def _wrap12(x):
    """Wrap a signed hour difference into [-12, 12]."""
    return (x + 12.0) % 24.0 - 12.0


def build_features(night):
    rows, idxs = [], []
    ep_ts = night["ep_ts"]
    base_keys = L.BASE_KEYS
    for e, f in enumerate(night["feats"]):
        if f is None:
            continue
        base = [f.get(k, 0.0) for k in base_keys]

        h = _local_hour(ep_ts[e])

        # 1) hours-from-local-midnight (signed, [-12,12]); midnight -> 0
        hfm = _wrap12(h)

        # 2) hours-from-typical-sleep-onset, anchor 01:00 (signed, [-12,12])
        hfo = _wrap12(h - 1.0)

        # 3) night-prior gaussian bump centered ~03:00, sigma ~4h
        d3 = _wrap12(h - 3.0)
        bump = math.exp(-(d3 * d3) / (2.0 * 4.0 * 4.0))

        # 4) second-harmonic hod sin/cos (2x frequency)
        theta2 = 2.0 * TWO_PI * (h / 24.0)
        hod_sin2 = math.sin(theta2)
        hod_cos2 = math.cos(theta2)

        rows.append(base + [hfm, hfo, bump, hod_sin2, hod_cos2])
        idxs.append(e)

    names = list(base_keys) + [
        "hrs_from_midnight", "hrs_from_onset", "night_bump",
        "hod_sin2", "hod_cos2",
    ]
    return np.array(rows, dtype=float), np.array(idxs), names


if __name__ == "__main__":
    print("=== Idea #9: Rich circadian ===")
    print("Baseline: correct@30=46/77 (60%), @60=59/77 (77%), "
          "onErr=12 wakeErr=12, 19 feats")
    m = L.evaluate(build_features=build_features, tol=30, sweep=True,
                   label="idea9_rich_circadian")
    print()
    print(f"RESULT correct@30={m['correct']}/{m['n']} "
          f"correct@60={m['correct60']}/{m['n']} "
          f"median_onset_err={m['median_onset_err']:.1f} "
          f"median_wake_err={m['median_wake_err']:.1f} "
          f"n_features={m['n_features']}")
    print(f"best_params thr={m['thr']} bridge={m['bridge']} min_run={m['min_run']}")
