"""Reproduce the +-8 context reference and cache its out-of-fold probabilities.

`ctx_lib.evaluate` returns metrics only. Every experiment downstream of this
one needs the per-window probability vectors, so the CV loop is copied here
(GroupKFold on night_ids, unchanged) and the probabilities are written to
`iter_ctx_oof.npz`.
"""
from __future__ import annotations

import os as _os
# This machine runs many agents at once. With the default thread count the
# BLAS/OpenMP pools of every process fight for the same 16 cores and one fit
# took 244s; pinned to one thread the same fit takes 5s. Set before numpy.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")


import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

import ctx_lib as C

OFFSETS = range(-8, 9)


def cv_proba(X, y, groups, wake_weight=3.0, n_splits=5, seed=0, max_iter=300):
    proba = np.zeros((len(y), 4))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        sw = np.ones(len(tr))
        sw[y[tr] == 0] = wake_weight
        clf = HistGradientBoostingClassifier(max_iter=max_iter, random_state=seed)
        clf.fit(X[tr], y[tr], sample_weight=sw)
        proba[te] = clf.predict_proba(X[te])
    return proba


def main():
    d = C.data()
    y, groups = d.y, d.night_ids
    print(f"windows={len(y)}  nights={len(d.order)}  "
          f"class counts={np.bincount(y)}")

    t0 = time.time()
    X = C.build(OFFSETS)
    print(f"design matrix {X.shape}  built in {time.time()-t0:.1f}s")

    t0 = time.time()
    r = C.evaluate(X)
    C.show("reference +-8 (ctx_lib.evaluate)", r)
    print(f"  {time.time()-t0:.1f}s")

    t0 = time.time()
    proba = cv_proba(X, y, groups)
    print(f"copied CV loop: {time.time()-t0:.1f}s")
    pred = np.where(proba[:, 0] >= 0.30, 0, proba.argmax(1))
    acc = float((pred == y).mean())
    print(f"copied loop acc={acc*100:.2f}%  (must equal the line above)")

    np.savez_compressed("iter_ctx_oof.npz", proba=proba, y=y, groups=groups)
    print("wrote iter_ctx_oof.npz")


if __name__ == "__main__":
    main()
