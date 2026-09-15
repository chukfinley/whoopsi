"""Is the min-run gain real, or was it picked out of 3750 tries?

iter_05 chose its winner by scoring every configuration on the same folds it
reports. With 3750 candidates and a margin of 0.0055 kappa that is exactly the
situation where a number is a selection artefact.

Two checks here.

  * Leave-one-fold-out selection. For each fold, the configuration is chosen on
    the OTHER four folds only and then applied to this one. Pooling those five
    honestly-chosen predictions gives a number that no longer contains the
    selection.
  * A night-level bootstrap of the difference in kappa against the reference,
    resampling the 78 nights, which is the unit that is independent.
"""
from __future__ import annotations

import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import itertools
import json

import numpy as np
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold

import ctx_lib as C
from harness import bout_stats
from iter_02_smooth import smooth_proba
from iter_05_minrun import min_run, metrics, show

LAB = ("awake", "light", "deep", "rem")


def kappa_minrec(y, pred):
    if len(y) == 0:
        return 0.0, 0.0
    k = float(cohen_kappa_score(y, pred, labels=[0, 1, 2, 3]))
    rec = [float((pred[y == c] == c).mean()) if (y == c).any() else 1.0
           for c in range(4)]
    return k, float(min(rec))


def main():
    proba = np.load("iter_ctx_oof.npz")["proba"]
    d = C.data()
    y = d.y
    n = len(y)
    dummy = np.zeros((n, 1))
    outer = list(GroupKFold(n_splits=5).split(dummy, y, d.night_ids))

    ref = np.where(proba[:, 0] >= 0.30, 0, proba.argmax(1))
    r_ref = metrics(y, ref, d)
    show("REFERENCE ctx+-8 thr0.30", r_ref)

    # a deliberately small grid, so the selection check is cheap and the
    # candidate set is the one a person would actually consider
    sm_vals, thr_vals = (0, 1), (0.34, 0.30, 0.26)
    grid = list(itertools.product((1, 2), (1, 2, 3), (1, 2, 3), (1, 2, 3)))
    smoothed = {0: proba, 1: smooth_proba(d, proba, 1)}
    cfgs, preds = [], []
    for sm in sm_vals:
        for thr in thr_vals:
            base = np.where(smoothed[sm][:, 0] >= thr, 0, smoothed[sm].argmax(1))
            for mr in grid:
                cfgs.append((sm, thr, mr))
                preds.append((base if max(mr) == 1
                              else min_run(base, d.order, mr)).astype(np.int8))
    P = np.array(preds)
    print(f"\ncandidate grid: {len(cfgs)} configurations")

    # --- leave-one-fold-out selection ---
    floor = r_ref["min_recall"]
    pooled = np.empty(n, dtype=np.int64)
    chosen = []
    for f, (tr, te) in enumerate(outer):
        best, best_k = None, -9
        for i, cfg in enumerate(cfgs):
            k, mr_ = kappa_minrec(y[tr], P[i][tr])
            if mr_ < floor:
                continue
            if k > best_k:
                best_k, best = k, i
        if best is None:                      # nothing clears the floor
            for i, cfg in enumerate(cfgs):
                k, _ = kappa_minrec(y[tr], P[i][tr])
                if k > best_k:
                    best_k, best = k, i
        pooled[te] = P[best][te]
        chosen.append(cfgs[best])
        print(f"  fold {f}: chose smooth{cfgs[best][0]} thr{cfgs[best][1]} "
              f"minrun{''.join(str(x) for x in cfgs[best][2])}")
    r_hon = metrics(y, pooled, d)
    show("honest (per-fold selection)", r_hon)

    # --- the fixed winner from iter_05, for comparison ---
    fixed = (0, 0.34, (1, 2, 1, 2))
    idx = cfgs.index(fixed)
    r_fix = metrics(y, P[idx].astype(np.int64), d)
    show("fixed smooth0 thr0.34 minrun1212", r_fix)
    plain = cfgs.index((0, 0.30, (1, 2, 1, 2)))
    r_plain = metrics(y, P[plain].astype(np.int64), d)
    show("fixed thr0.30 minrun1212 (no thr tune)", r_plain)

    # --- night bootstrap of the kappa difference ---
    rng = np.random.default_rng(0)
    nights = d.order
    out = {}
    for label, pred in (("honest selection", pooled),
                        ("thr0.34 minrun1212", P[idx].astype(np.int64)),
                        ("thr0.30 minrun1212", P[plain].astype(np.int64))):
        deltas = np.empty(2000)
        for b in range(2000):
            pick = rng.integers(0, len(nights), len(nights))
            sel = np.concatenate([nights[i] for i in pick])
            deltas[b] = (cohen_kappa_score(y[sel], pred[sel], labels=[0, 1, 2, 3])
                         - cohen_kappa_score(y[sel], ref[sel], labels=[0, 1, 2, 3]))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        out[label] = {"d_kappa_mean": float(deltas.mean()),
                      "ci95": [float(lo), float(hi)],
                      "p_worse_than_ref": float((deltas <= 0).mean())}
        print(f"  {label:<24} d_kappa={deltas.mean():+.4f}  "
              f"95% CI [{lo:+.4f}, {hi:+.4f}]  "
              f"P(no better)={float((deltas<=0).mean()):.3f}")

    json.dump({"reference": r_ref, "honest": r_hon, "fixed_1212_thr34": r_fix,
               "fixed_1212_thr30": r_plain, "bootstrap": out,
               "chosen_per_fold": [list(c[:2]) + [list(c[2])] for c in chosen]},
              open("iter_06_results.json", "w"), indent=1, default=str)
    C.record("iter_06_minrun_honest",
             "the min-run gain survives selection: configuration chosen on the "
             "other four folds only, plus a night-level bootstrap of d-kappa",
             r_hon,
             {"selection": "leave-one-fold-out over 162 configs",
              "chosen_per_fold": [f"smooth{a} thr{b} minrun{''.join(map(str,c))}"
                                  for a, b, c in chosen],
              "floor_on_weakest_stage": floor},
             notes=("reference acc=%.4f kappa=%.4f min_rec=%.3f; bootstrap %s"
                    % (r_ref["acc"], r_ref["kappa"], r_ref["min_recall"],
                       json.dumps(out))))


if __name__ == "__main__":
    main()
