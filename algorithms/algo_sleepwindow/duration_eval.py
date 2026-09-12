"""How well do we hit sleep DURATION? (the number the user actually cares about)

Leave-one-night-out over the champion feature set (base19 + respiration-stability +
HR-percentile, circadian decoder). Reports the error distribution of
  - total time in the sleep window (onset..wake)
  - onset and wake separately
against Whoop's own window, plus how often we land inside +/-10, 20, 30, 60 min.

    python3 algorithms/algo_sleepwindow/duration_eval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algo_sleepwindow import lib as L  # noqa: E402
from algo_sleepwindow.combined_best import build_features  # noqa: E402
from algo_sleepwindow.variants.idea_27 import circadian_window, _hours_array  # noqa: E402

THR, BRIDGE, MIN_RUN = 0.35, 15, 30


def main() -> None:
    cache = L.load_cache()
    dates = sorted(cache)
    mats = {}
    for d in dates:
        X, idxs, names = build_features(cache[d])
        mats[d] = (X, idxs, L.labels_for(cache[d], idxs))
    print(f"nights {len(dates)}  features {mats[dates[0]][0].shape[1]}")

    oof = {}
    for td in dates:
        Xtr = np.vstack([mats[d][0] for d in dates if d != td])
        ytr = np.concatenate([mats[d][2] for d in dates if d != td])
        clf = L.default_model()
        clf.fit(Xtr, ytr)
        oof[td] = {"idxs": mats[td][1], "prob": clf.predict_proba(mats[td][0])[:, 1]}

    hrs = {d: _hours_array(cache[d]) for d in dates}
    rows = []
    for d in dates:
        n = cache[d]
        win = circadian_window(n, oof[d]["idxs"], oof[d]["prob"], THR, BRIDGE, MIN_RUN, hrs[d])
        if win is None:
            rows.append((d, None, None, None))
            continue
        gt = n["gt"]
        rows.append((d,
                     (win[0] - gt[0]) / 60.0,
                     (win[1] - gt[1]) / 60.0,
                     ((win[1] - win[0]) - (gt[1] - gt[0])) / 60.0))

    det = [r for r in rows if r[1] is not None]
    dur = np.array([r[3] for r in det])
    on = np.array([r[1] for r in det])
    off = np.array([r[2] for r in det])
    print(f"detected a window on {len(det)}/{len(rows)} nights\n")

    def dist(name, e):
        a = np.abs(e)
        print(f"{name:18} median {np.median(a):5.1f} min   mean {a.mean():5.1f}   "
              f"p90 {np.percentile(a, 90):5.1f}   bias {e.mean():+5.1f}")
        for tol in (10, 20, 30, 60):
            print(f"{'':18}   within +/-{tol:2d} min: {(a <= tol).sum():2d}/{len(a)} "
                  f"({100 * (a <= tol).mean():.0f}%)")

    dist("duration error", dur)
    dist("onset error", on)
    dist("wake error", off)

    worst = sorted(det, key=lambda r: -abs(r[3]))[:8]
    print("\nworst duration misses:")
    for d, o, f, du in worst:
        print(f"  {d}  dur {du:+6.0f} min   onset {o:+6.0f}   wake {f:+6.0f}")


if __name__ == "__main__":
    main()
