"""Round 3, and the two ideas combined.

Round 3 needs round-2 probabilities for the training part of each outer fold,
and those must again come from models that never saw the night in question. So
an inner GroupKFold runs the round-2 model inside each outer training set,
reusing the round-1 probabilities already cached by iter_03.

Also here: Viterbi and despeckling over the round-2 posteriors, to see whether
the two ideas are additive or whether the second pass already absorbed whatever
the sequence constraint was worth.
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
from iter_02_smooth import viterbi_pred, despeckle, smooth_proba
from iter_03_stack import build_from, fit_predict, metrics, show, OFFS1, THR

MAX_ITER = int(os.environ.get("MAX_ITER", 300))
R2_OFFS = list(range(-8, 9))


def main():
    d = C.data()
    y, groups = d.y, d.night_ids
    n = len(y)
    dummy = np.zeros((n, 1))
    outer = list(GroupKFold(n_splits=5).split(dummy, y, groups))
    A = np.load("iter_r1.npz")["A"]
    r2 = np.load("iter_r2_best.npz")
    proba2 = r2["proba"]
    print("round-2 variant reused:", str(r2["name"]))

    res = {}
    pred2 = np.where(proba2[:, 0] >= THR, 0, proba2.argmax(1))
    res["round 2"] = metrics(y, pred2, d)
    show("round 2 (from iter_03)", res["round 2"])

    # --- sequence constraints on the round-2 posteriors ---
    print("\n--- Viterbi / despeckle over ROUND-2 posteriors ---")
    for em_w in (1.0, 2.0):
        for wb in (0.0, 1.0):
            p = viterbi_pred(d, proba2, outer, em_w=em_w, wake_bonus=wb)
            r = metrics(y, p, d)
            res[f"R2 + viterbi w{em_w} wb{wb}"] = r
            show(f"R2 + viterbi em_w={em_w} wake+{wb}", r)
    for L in (2, 3):
        r = metrics(y, despeckle(d, pred2, L), d)
        res[f"R2 + despeckle L{L}"] = r
        show(f"R2 + despeckle {L}", r)
    for k in (1, 2):
        sp = smooth_proba(d, proba2, k)
        p = np.where(sp[:, 0] >= THR, 0, sp.argmax(1))
        r = metrics(y, p, d)
        res[f"R2 + smooth k{k}"] = r
        show(f"R2 + smooth +-{k}", r)

    # --- round 3 ---
    print("\n--- round 3 (nested again) ---")
    t0 = time.time()
    B = np.zeros((5, n, 4), dtype=np.float32)
    for f, (tr, te) in enumerate(outer):
        X2 = build_from(A[f], R2_OFFS, d)
        for itr, ite in GroupKFold(n_splits=4).split(dummy[tr], y[tr], groups[tr]):
            B[f, tr[ite]] = fit_predict(X2[tr[itr]], y[tr[itr]], X2[tr[ite]])
        B[f, te] = proba2[te]
        print(f"  fold {f}: round-2 inner done  {time.time()-t0:.0f}s")

    proba3 = np.zeros((n, 4))
    for f, (tr, te) in enumerate(outer):
        X3 = build_from(B[f], R2_OFFS, d)
        proba3[te] = fit_predict(X3[tr], y[tr], X3[te])
    pred3 = np.where(proba3[:, 0] >= THR, 0, proba3.argmax(1))
    res["round 3"] = metrics(y, pred3, d)
    show("round 3", res["round 3"])
    np.savez_compressed("iter_r3.npz", proba=proba3)

    for L in (2, 3):
        r = metrics(y, despeckle(d, pred3, L), d)
        res[f"R3 + despeckle L{L}"] = r
        show(f"R3 + despeckle {L}", r)
    p = viterbi_pred(d, proba3, outer, em_w=1.0, wake_bonus=0.0)
    res["R3 + viterbi"] = metrics(y, p, d)
    show("R3 + viterbi", res["R3 + viterbi"])

    best = max(res, key=lambda k: res[k]["kappa"])
    print(f"\nbest here by kappa: {best}")
    show("  -> " + best, res[best])
    json.dump(res, open("iter_04_results.json", "w"), indent=1, default=str)
    C.record("iter_04_round3_plus_seq",
             "a third pass, and sequence constraints on top of the stacked "
             "output, add further gains",
             res[best], {"variant": best, "max_iter": MAX_ITER},
             notes="round2=%.4f/%.4f  round3=%.4f/%.4f" % (
                 res["round 2"]["acc"], res["round 2"]["kappa"],
                 res["round 3"]["acc"], res["round 3"]["kappa"]))


if __name__ == "__main__":
    main()
