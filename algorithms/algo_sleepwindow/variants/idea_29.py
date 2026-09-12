"""Idea #29: Drop nap/outlier nights FROM TRAINING (not eval).

Some Whoop GT windows are extreme (>12h, or onset in the afternoon/early
evening -> evening naps merged into the main window). These pollute the
per-epoch "asleep" labels the classifier learns. We EXCLUDE such nights from
each LONO training fold, but still evaluate on ALL nights.

Outlier night := GT duration > 12h OR GT onset hour in [8, 20).
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from algo_sleepwindow import lib as L


def is_outlier(night):
    s, e = night["gt"]
    dur_h = (e - s) / 3600.0
    oh = datetime.fromtimestamp(s, L.TZ).hour
    return dur_h > 12.0 or (8 <= oh < 20)


def run(drop_from_train=True, tol=30):
    cache = L.load_cache()
    dates = sorted(cache)

    # per-night matrices (same as lib.evaluate)
    mats = {}
    for d in dates:
        X, idxs, names = L.build_features_base(cache[d])
        y = L.labels_for(cache[d], idxs)
        mats[d] = (X, idxs, y)

    outlier = {d: is_outlier(cache[d]) for d in dates}
    n_out = sum(outlier.values())

    oof = {}
    for td in dates:
        # training set: every OTHER night, optionally minus outliers
        tr = [d for d in dates if d != td and
              not (drop_from_train and outlier[d])]
        Xtr = np.vstack([mats[d][0] for d in tr])
        ytr = np.concatenate([mats[d][2] for d in tr])
        clf = L.default_model()
        clf.fit(Xtr, ytr)
        Xte = mats[td][0]
        try:
            prob = clf.predict_proba(Xte)[:, 1]
        except Exception:
            prob = clf.predict(Xte).astype(float)
        oof[td] = {"idxs": mats[td][1], "prob": prob}

    # sweep post-proc, pick best correct@tol
    grid = [(t, b, m) for t in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)
            for b in (10, 15, 20, 30, 45) for m in (30, 45, 60, 90)]
    best = None
    for (t, b, m) in grid:
        ok, det, on_e, off_e, dur_e = L._metrics(cache, dates, oof, t, b, m, tol)
        if best is None or ok > best[0]:
            ok60 = L._metrics(cache, dates, oof, t, b, m, 60)[0]
            best = (ok, ok60, det, t, b, m,
                    float(np.median(on_e)) if on_e else None,
                    float(np.median(off_e)) if off_e else None)
    return best, len(dates), n_out


if __name__ == "__main__":
    print("=== Idea #29: drop outlier nights from TRAINING ===")
    drop, n, n_out = run(drop_from_train=True)

    def show(tag, r):
        ok, ok60, det, t, b, m, on, off = r
        print(f"[{tag}] correct@30={ok}/{n} ({100*ok/n:.0f}%) "
              f"| @60={ok60}/{n} ({100*ok60/n:.0f}%) "
              f"| onErr={on:.0f} wakeErr={off:.0f} "
              f"| thr={t} bridge={b} min_run={m}")

    print(f"outlier nights excluded from train folds: {n_out}/{n}")
    print("baseline (harness, no drop): correct@30=46/77 @60=59/77 onErr=12 wakeErr=12")
    show("DROP    ", drop)
