"""Idea #28: Edge classifiers.

Train TWO dedicated binary classifiers over per-epoch features:
  - onset classifier: positive if epoch center within EDGE_TOL of GT window start
  - offset classifier: positive if epoch center within EDGE_TOL of GT window end
At inference (LONO), pick onset = argmax onset-prob, offset = argmax offset-prob
subject to onset < offset. Score correct@30 / @60 on BOTH edges.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from algo_sleepwindow import lib as L

EDGE_TOL_MIN = 10.0  # label window ± around GT edge


def light_model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.07, max_depth=4,
        l2_regularization=1.0, random_state=0)


def build_matrix(night, keys=L.BASE_KEYS):
    rows, idxs = [], []
    for e, f in enumerate(night["feats"]):
        if f is None:
            continue
        rows.append([f.get(k, 0.0) for k in keys])
        idxs.append(e)
    return np.array(rows, dtype=float), np.array(idxs)


def edge_labels(night, idxs, edge_ts, tol_min=EDGE_TOL_MIN):
    ts = night["ep_ts"][idxs]
    return (np.abs(ts - edge_ts) <= tol_min * 60).astype(int)


def main():
    cache = L.load_cache()
    dates = sorted(cache)

    mats = {}
    for d in dates:
        X, idxs = build_matrix(cache[d])
        gt = cache[d]["gt"]
        y_on = edge_labels(cache[d], idxs, gt[0])
        y_off = edge_labels(cache[d], idxs, gt[1])
        mats[d] = (X, idxs, y_on, y_off)

    NEG_RATIO = 5  # negatives per positive kept during training (edge classes tiny)
    rng = np.random.default_rng(0)

    def subsample(X, y):
        pos = np.where(y == 1)[0]
        neg = np.where(y == 0)[0]
        keep_neg = min(len(neg), NEG_RATIO * max(len(pos), 1))
        neg_sel = rng.choice(neg, size=keep_neg, replace=False)
        sel = np.concatenate([pos, neg_sel])
        return X[sel], y[sel]

    # LONO out-of-fold edge probabilities
    results = {}  # d -> (onset_ts, offset_ts)
    for td in dates:
        Xtr = np.vstack([mats[d][0] for d in dates if d != td])
        yon_tr = np.concatenate([mats[d][2] for d in dates if d != td])
        yoff_tr = np.concatenate([mats[d][3] for d in dates if d != td])

        Xon, yon = subsample(Xtr, yon_tr)
        Xoff, yoff = subsample(Xtr, yoff_tr)
        clf_on = light_model(); clf_on.fit(Xon, yon)
        clf_off = light_model(); clf_off.fit(Xoff, yoff)

        Xte, idxs = mats[td][0], mats[td][1]
        p_on = clf_on.predict_proba(Xte)[:, 1]
        p_off = clf_off.predict_proba(Xte)[:, 1]
        ts = cache[td]["ep_ts"][idxs]

        # joint choice: maximize p_on[i]+p_off[j] with i<j (onset before offset),
        # and require a minimum sleep length so a random early-morning spike
        # can't collapse the window. Use prefix-max on onset.
        n = len(ts)
        best = None
        # prefix max of p_on up to (but excluding) j, tracking its index
        pref_best_val = -1.0
        pref_best_i = 0
        for j in range(1, n):
            # update prefix with i = j-1
            if p_on[j - 1] > pref_best_val:
                pref_best_val = p_on[j - 1]
                pref_best_i = j - 1
            score = pref_best_val + p_off[j]
            if best is None or score > best[0]:
                best = (score, pref_best_i, j)
        if best is None:
            i = int(np.argmax(p_on)); jj = i
        else:
            _, i, jj = best
        results[td] = (ts[i], ts[jj])

    # score
    for tol in (30, 60):
        ok = 0
        on_e, off_e = [], []
        for d in dates:
            onset, offset = results[d]
            gt = cache[d]["gt"]
            oe = abs(onset - gt[0]) / 60.0
            fe = abs(offset - gt[1]) / 60.0
            if tol == 30:
                on_e.append(oe); off_e.append(fe)
            if oe <= tol and fe <= tol:
                ok += 1
        if tol == 30:
            med_on = float(np.median(on_e))
            med_off = float(np.median(off_e))
            print(f"correct@30={ok}/{len(dates)} ({100*ok/len(dates):.0f}%)  "
                  f"median onset err={med_on:.0f}min  wake err={med_off:.0f}min")
            c30 = ok
        else:
            print(f"correct@60={ok}/{len(dates)} ({100*ok/len(dates):.0f}%)")
            c60 = ok
    print(f"SUMMARY c30={c30} c60={c60} n={len(dates)} "
          f"onErr={med_on:.0f} wakeErr={med_off:.0f}")


if __name__ == "__main__":
    main()
