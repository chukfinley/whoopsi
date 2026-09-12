"""IDEA #16: Wake-weighted edges.

HistGBT with per-epoch sample_weight that up-weights epochs near the GT
onset/offset transitions (within 20 min of either edge) so the model learns
sharper wake/sleep boundaries. Same base 19 features.

The shared evaluate() calls clf.fit(X, y) WITHOUT sample_weight and cannot know
per-epoch edge distances, so we run our own LONO loop here: build the base
feature matrices, compute per-epoch edge-proximity weights from night["gt"],
fit HistGBT with sample_weight, collect OOF probs, then sweep post-proc with
the shared L.extract_window / metric helpers.

We try a few edge up-weight factors and pick the best correct@30 (tie-break @60).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.ensemble import HistGradientBoostingClassifier

from algo_sleepwindow import lib as L

EDGE_MIN = 20.0  # minutes window around each GT edge to up-weight


def make_model():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_depth=5,
        l2_regularization=1.0, random_state=0)


def edge_weights(night, idxs, edge_factor, edge_min=EDGE_MIN):
    """Weight = edge_factor if the valid epoch center is within edge_min of the
    GT onset OR offset, else 1.0. Ramp linearly to 1.0 across the window edge."""
    start_ts, end_ts = night["gt"]
    w = np.ones(len(idxs), dtype=float)
    span = edge_min * 60.0
    for k, e in enumerate(idxs):
        ts = night["ep_ts"][e]
        d = min(abs(ts - start_ts), abs(ts - end_ts))
        if d <= span:
            # linear ramp: full edge_factor at the edge, → 1.0 at span
            frac = 1.0 - d / span
            w[k] = 1.0 + (edge_factor - 1.0) * frac
    return w


def run_lono(cache, dates, mats, weights, label):
    oof = {}
    for td in dates:
        Xtr = np.vstack([mats[d][0] for d in dates if d != td])
        ytr = np.concatenate([mats[d][2] for d in dates if d != td])
        wtr = np.concatenate([weights[d] for d in dates if d != td])
        clf = make_model()
        clf.fit(Xtr, ytr, sample_weight=wtr)
        prob = clf.predict_proba(mats[td][0])[:, 1]
        oof[td] = {"idxs": mats[td][1], "prob": prob}
    # sweep post-proc (same grid as lib.evaluate)
    grid = [(t, b, m) for t in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)
            for b in (10, 15, 20, 30, 45) for m in (30, 45, 60, 90)]
    best = None
    for (t, b, m) in grid:
        ok, det, on_e, off_e, dur_e = L._metrics(cache, dates, oof, t, b, m, 30)
        if best is None or ok > best["correct"]:
            ok60, _, _, _, _ = L._metrics(cache, dates, oof, t, b, m, 60)
            best = {
                "label": label, "n": len(dates), "correct": ok, "correct60": ok60,
                "thr": t, "bridge": b, "min_run": m,
                "median_onset_err": float(np.median(on_e)) if on_e else None,
                "median_wake_err": float(np.median(off_e)) if off_e else None,
                "n_features": mats[dates[0]][0].shape[1],
            }
    pct = 100 * best["correct"] / best["n"]
    pct60 = 100 * best["correct60"] / best["n"]
    print(f"[{label}] correct@30={best['correct']}/{best['n']} ({pct:.0f}%) "
          f"| @60={best['correct60']}/{best['n']} ({pct60:.0f}%) "
          f"| onErr={best['median_onset_err']:.0f} wakeErr={best['median_wake_err']:.0f} "
          f"| thr={best['thr']} bridge={best['bridge']} min_run={best['min_run']} "
          f"| feats={best['n_features']}")
    return best


def main():
    cache = L.load_cache()
    dates = sorted(cache)
    mats = {}
    for d in dates:
        X, idxs, names = L.build_features_base(cache[d])
        y = L.labels_for(cache[d], idxs)
        mats[d] = (X, idxs, y)

    results = {}
    for ef in (3.0, 6.0):
        weights = {d: edge_weights(cache[d], mats[d][1], ef) for d in dates}
        results[ef] = run_lono(cache, dates, mats, weights, f"edgeW={ef}")

    best_ef = max(results, key=lambda k: (results[k]["correct"], results[k]["correct60"]))
    b = results[best_ef]
    print("\n==== BEST (idea16 wake-weighted) ====")
    print(f"edge_factor = {best_ef}  (edge window = {EDGE_MIN:.0f} min)")
    print(f"correct@30 = {b['correct']}/{b['n']} ({100*b['correct']/b['n']:.0f}%)")
    print(f"correct@60 = {b['correct60']}/{b['n']} ({100*b['correct60']/b['n']:.0f}%)")
    print(f"median onset err = {b['median_onset_err']:.1f} min")
    print(f"median wake err  = {b['median_wake_err']:.1f} min")
    print(f"n_features = {b['n_features']}")
    print(f"thr/bridge/min_run = {b['thr']}/{b['bridge']}/{b['min_run']}")
    return b


if __name__ == "__main__":
    main()
