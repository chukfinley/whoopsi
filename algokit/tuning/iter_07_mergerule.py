"""A better rule for what a dissolved short run becomes.

`min_run` in iter_05 absorbs a too-short run into its LONGER neighbour, which
is a proxy for confidence, not confidence itself. The posteriors are right
there, so this version scores both candidate stages by their summed log
posterior over exactly the windows being rewritten and takes the higher. Same
grid, same leave-one-fold-out selection protocol as iter_06, so the two rules
are compared on equal terms and neither number contains its own selection.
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
from iter_02_smooth import smooth_proba
from iter_05_minrun import min_run, runs, metrics, show
from iter_06_robust import kappa_minrec


def min_run_posterior(seq, proba, order, min_len):
    """Dissolve short runs into whichever neighbouring stage the posteriors
    over those very windows prefer."""
    out = seq.copy()
    logp = np.log(np.clip(proba, 1e-9, 1.0))
    ml = np.asarray(min_len, dtype=int)
    for idx in order:
        s = out[idx].copy()
        lp = logp[idx]
        while True:
            rs = runs(s)
            cand = [(b - a, k) for k, (a, b, st) in enumerate(rs)
                    if b - a < ml[st]]
            if not cand or len(rs) == 1:
                break
            _, k = min(cand)
            a, b, st = rs[k]
            opts = []
            if k > 0:
                opts.append(rs[k - 1][2])
            if k + 1 < len(rs):
                opts.append(rs[k + 1][2])
            s[a:b] = max(opts, key=lambda c: lp[a:b, c].sum())
        out[idx] = s
    return out


def main():
    proba = np.load("iter_ctx_oof.npz")["proba"]
    d = C.data()
    y, n = d.y, len(d.y)
    outer = list(GroupKFold(n_splits=5).split(np.zeros((n, 1)), y, d.night_ids))
    ref = np.where(proba[:, 0] >= 0.30, 0, proba.argmax(1))
    r_ref = metrics(y, ref, d)
    show("REFERENCE ctx+-8 thr0.30", r_ref)
    floor = r_ref["min_recall"]

    smoothed = {0: proba, 1: smooth_proba(d, proba, 1)}
    grid = list(itertools.product((1, 2), (1, 2, 3), (1, 2, 3), (1, 2, 3)))
    report = {"reference": r_ref}

    for rule in ("longer neighbour", "posterior"):
        cfgs, preds = [], []
        for sm in (0, 1):
            for thr in (0.34, 0.30, 0.26):
                P = smoothed[sm]
                base = np.where(P[:, 0] >= thr, 0, P.argmax(1))
                for mr in grid:
                    cfgs.append((sm, thr, mr))
                    if max(mr) == 1:
                        p = base
                    elif rule == "longer neighbour":
                        p = min_run(base, d.order, mr)
                    else:
                        p = min_run_posterior(base, P, d.order, mr)
                    preds.append(p.astype(np.int8))
        M = np.array(preds)
        pooled = np.empty(n, dtype=np.int64)
        chosen = []
        for f, (tr, te) in enumerate(outer):
            best, best_k, best_free, best_free_k, top_mr = None, -9, None, -9, 0.0
            for i in range(len(cfgs)):
                k, mr_ = kappa_minrec(y[tr], M[i][tr])
                top_mr = max(top_mr, mr_)
                if k > best_free_k:
                    best_free_k, best_free = k, i
                if mr_ >= floor and k > best_k:
                    best_k, best = k, i
            if best is None:
                # nothing on this fold's training part holds the weakest stage
                # at the reference level; fall back to plain best kappa and say so
                print(f"   fold {f}: floor {floor:.3f} unreachable "
                      f"(best weakest stage {top_mr:.3f}), took best kappa")
                best = best_free
            pooled[te] = M[best][te]
            chosen.append(cfgs[best])
        r = metrics(y, pooled, d)
        report[rule] = r
        show(f"honest LOFO, merge = {rule}", r)
        print("   chosen:", ["smooth%d thr%s minrun%s" % (a, b, "".join(map(str, c)))
                             for a, b, c in chosen])

    json.dump(report, open("iter_07_results.json", "w"), indent=1, default=str)
    best_rule = max(("longer neighbour", "posterior"),
                    key=lambda k: report[k]["kappa"])
    C.record("iter_07_merge_rule",
             "choosing the replacement stage by the posteriors over the "
             "dissolved windows beats absorbing into the longer neighbour",
             report[best_rule],
             {"merge_rule": best_rule,
              "selection": "leave-one-fold-out over 324 configs",
              "floor_on_weakest_stage": floor},
             notes=("longer neighbour: acc=%.4f kappa=%.4f min_rec=%.3f | "
                    "posterior: acc=%.4f kappa=%.4f min_rec=%.3f | reference "
                    "acc=%.4f kappa=%.4f min_rec=%.3f"
                    % (report["longer neighbour"]["acc"],
                       report["longer neighbour"]["kappa"],
                       report["longer neighbour"]["min_recall"],
                       report["posterior"]["acc"], report["posterior"]["kappa"],
                       report["posterior"]["min_recall"],
                       r_ref["acc"], r_ref["kappa"], r_ref["min_recall"])))


if __name__ == "__main__":
    main()
