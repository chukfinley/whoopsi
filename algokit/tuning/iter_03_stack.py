"""Stacked sequential learning: feed the context model's own output back in.

Round 1 is the shipped context model (+-8 windows of base posteriors). Round 2
sees a window of ROUND-1 probabilities, which are already context-aware, so its
+-8 reaches further in effective time than round 1's does.

The trap is leakage. Round 2 must never train on a round-1 probability produced
by a model that saw that window's own night. So round-1 probabilities for the
training part of an outer fold come from an INNER GroupKFold inside that fold,
and round-1 probabilities for the test part come from a round-1 model fitted on
the whole outer training set. Both levels are grouped by night.

Round-1 probabilities are the expensive part (25 fits) and are cached in
`iter_r1.npz`, so the round-2 variants below cost 5 fits each.
"""
from __future__ import annotations

import os as _os
# This machine runs many agents at once. With the default thread count the
# BLAS/OpenMP pools of every process fight for the same 16 cores and one fit
# took 244s; pinned to one thread the same fit takes 5s. Set before numpy.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")


import json
import os
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold

import ctx_lib as C
from harness import bout_stats

LAB = ("awake", "light", "deep", "rem")
MAX_ITER = int(os.environ.get("MAX_ITER", 300))
WAKE_W = 3.0
THR = 0.30
OFFS1 = list(range(-8, 9))


def build_from(P, offsets, d):
    """Design matrix from any per-window probability array, night by night."""
    offs = list(offsets)
    n_cols = P.shape[1] * len(offs) + 2
    X = np.zeros((P.shape[0], n_cols), dtype=np.float32)
    for idx in d.order:
        X[idx] = C.context_features(P[idx], offs)
    return X


def fit_predict(Xtr, ytr, Xte, seed=0):
    sw = np.ones(len(ytr))
    sw[ytr == 0] = WAKE_W
    clf = HistGradientBoostingClassifier(max_iter=MAX_ITER, random_state=seed)
    clf.fit(Xtr, ytr, sample_weight=sw)
    return clf.predict_proba(Xte)


def metrics(y, pred, d):
    acc = float((pred == y).mean())
    kap = float(cohen_kappa_score(y, pred))
    rec = {LAB[k]: float((pred[y == k] == k).mean()) for k in range(4)}
    b = bout_stats(pred, d.night_ids, d.order)
    return {"acc": acc, "kappa": kap, "recall": rec,
            "min_recall": float(min(rec.values())),
            "median_bout_len": b["median_bout_len"],
            "beats_context_ref": bool(acc > C.CONTEXT_REF["acc"]),
            "beats_shipped": bool(acc > C.BASELINE["acc"])}


def show(label, r, n_feat=None):
    print(f"{label:<36} acc={r['acc']*100:6.2f}%  kap={r['kappa']:.4f}  "
          f"min_rec={r['min_recall']*100:5.1f}%  | "
          + " ".join(f"{k[:1]}={v*100:.1f}" for k, v in r["recall"].items())
          + (f"  feats={n_feat}" if n_feat else ""))


def main():
    d = C.data()
    y, groups = d.y, d.night_ids
    n = len(y)
    dummy = np.zeros((n, 1))
    outer = list(GroupKFold(n_splits=5).split(dummy, y, groups))

    X1 = build_from(C.posteriors(), OFFS1, d)
    print(f"round-1 design {X1.shape}")

    cache = "iter_r1.npz"
    if os.path.exists(cache):
        A = np.load(cache)["A"]
        print("loaded cached round-1 probabilities")
    else:
        A = np.zeros((5, n, 4), dtype=np.float32)
        t0 = time.time()
        for f, (tr, te) in enumerate(outer):
            inner = GroupKFold(n_splits=4).split(dummy[tr], y[tr], groups[tr])
            for itr, ite in inner:
                A[f, tr[ite]] = fit_predict(X1[tr[itr]], y[tr[itr]], X1[tr[ite]])
            A[f, te] = fit_predict(X1[tr], y[tr], X1[te])
            print(f"  fold {f}: round-1 done  {time.time()-t0:.0f}s")
        np.savez_compressed(cache, A=A)

    # sanity: the test-part slices of A are exactly the reference round-1 model
    r1 = np.zeros((n, 4))
    for f, (tr, te) in enumerate(outer):
        r1[te] = A[f, te]
    ref = np.where(r1[:, 0] >= THR, 0, r1.argmax(1))
    r_ref = metrics(y, ref, d)
    show("ROUND 1 = reference ctx+-8", r_ref, X1.shape[1])

    # how good the inner-CV round-1 probabilities are (they train round 2)
    inner_pred = np.zeros(n, dtype=np.int64)
    seen = np.zeros(n, dtype=bool)
    for f, (tr, te) in enumerate(outer):
        inner_pred[tr] = A[f, tr].argmax(1)
        seen[tr] = True
    print(f"  inner-CV round-1 argmax acc (training signal) = "
          f"{float((inner_pred[seen] == y[seen]).mean())*100:.2f}%")
    print()

    variants = {
        "R2 ctx(r1,+-8) only": (OFFS1, None),
        "R2 ctx(r1,+-8) + round-1 feats": (OFFS1, "X1"),
        "R2 ctx(r1,+-8) + base p at 0": (OFFS1, "p0"),
        "R2 ctx(r1, wide sparse)": ([-30, -20, -14, -10, -7, -5, -3, -2, -1,
                                     0, 1, 2, 3, 5, 7, 10, 14, 20, 30], None),
    }
    P0 = C.posteriors()
    results = {}
    B_best = None
    best_key = None
    for name, (offs, extra) in variants.items():
        t0 = time.time()
        proba2 = np.zeros((n, 4))
        store = np.zeros((5, n, 4), dtype=np.float32)
        for f, (tr, te) in enumerate(outer):
            X2 = build_from(A[f], offs, d)
            if extra == "X1":
                X2 = np.hstack([X2, X1])
            elif extra == "p0":
                X2 = np.hstack([X2, P0])
            proba2[te] = fit_predict(X2[tr], y[tr], X2[te])
            store[f, te] = proba2[te]
        pred = np.where(proba2[:, 0] >= THR, 0, proba2.argmax(1))
        r = metrics(y, pred, d)
        results[name] = r
        show(name, r, X2.shape[1])
        print(f"    ({time.time()-t0:.0f}s)")
        np.savez_compressed(f"iter_r2_{abs(hash(name))%100000}.npz",
                            proba=proba2, name=name)
        if best_key is None or r["kappa"] > results[best_key]["kappa"]:
            best_key, B_best = name, proba2

    print()
    best = max(results, key=lambda k: results[k]["kappa"])
    print(f"best round-2 variant by kappa: {best}")
    show("  -> " + best, results[best])
    print(f"reference: acc={r_ref['acc']*100:.2f}% kappa={r_ref['kappa']:.4f} "
          f"min_rec={r_ref['min_recall']*100:.1f}%")

    np.savez_compressed("iter_r2_best.npz", proba=B_best, name=best_key)
    json.dump({"reference": r_ref, **results},
              open("iter_03_results.json", "w"), indent=1, default=str)
    C.record("iter_03_stacked_round2",
             "a second pass over the context model's own output probabilities "
             "(nested night-grouped CV, no leakage) beats one pass",
             results[best], {"variant": best, "max_iter": MAX_ITER,
                             "inner_splits": 4, "wake_weight": WAKE_W,
                             "wake_threshold": THR},
             notes=("round 1 in the same script: acc=%.4f kappa=%.4f min_rec=%.3f"
                    % (r_ref["acc"], r_ref["kappa"], r_ref["min_recall"])))


if __name__ == "__main__":
    main()
