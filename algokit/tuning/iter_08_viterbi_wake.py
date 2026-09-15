"""Viterbi's structure without Viterbi's wake collapse.

Viterbi over the context posteriors is the strongest thing found for kappa
(0.6989 at em_w=3) but it flattens wake recall from 72.1% to 59.9%, because a
transition matrix learned on a hypnogram makes the short wake bouts expensive
and the path simply routes around them. The wake threshold that the reference
uses is a post-hoc override, so it can be re-applied AFTER the path is decoded
and put those bouts back.

It also stretches REM to a median bout of 18 windows against a truth median of
10, so REM bout length is reported and used as a filter: a configuration that
lengthens bouts past the shipped decoder's failure is not an improvement even
if kappa rises.

Selection is leave-one-fold-out, as in iter_06.
"""
from __future__ import annotations

import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import json

import numpy as np
from sklearn.model_selection import GroupKFold

import ctx_lib as C
from harness import bout_stats
from iter_02_smooth import viterbi_pred
from iter_05_minrun import min_run, metrics, show
from iter_06_robust import kappa_minrec


def main():
    proba = np.load("iter_ctx_oof.npz")["proba"]
    d = C.data()
    y, n = d.y, len(d.y)
    outer = list(GroupKFold(n_splits=5).split(np.zeros((n, 1)), y, d.night_ids))
    ref = np.where(proba[:, 0] >= 0.30, 0, proba.argmax(1))
    r_ref = metrics(y, ref, d)
    show("REFERENCE ctx+-8 thr0.30", r_ref)
    floor = r_ref["min_recall"]
    truth_rem = bout_stats(y, d.night_ids, d.order)["median_bout_len"]["rem"]
    print(f"truth median REM bout = {truth_rem:.0f} windows; "
          f"reference {r_ref['median_bout_len']['rem']:.0f}\n")

    cfgs, preds = [], []
    for em_w in (1.0, 2.0, 3.0, 4.0):
        base = viterbi_pred(d, proba, outer, em_w=em_w, wake_bonus=0.0)
        for thr in (None, 0.50, 0.40, 0.35, 0.30, 0.25, 0.20):
            p0 = base if thr is None else np.where(proba[:, 0] >= thr, 0, base)
            for mr in ((1, 1, 1, 1), (1, 2, 1, 2), (2, 2, 2, 2)):
                p = p0 if max(mr) == 1 else min_run(p0, d.order, mr)
                cfgs.append((em_w, thr, mr))
                preds.append(p.astype(np.int8))
    M = np.array(preds)
    print(f"{len(cfgs)} configurations\n")

    scored = []
    for i, cfg in enumerate(cfgs):
        r = metrics(y, M[i].astype(np.int64), d)
        scored.append((cfg, r))
    ok = [(c, r) for c, r in scored if r["min_recall"] >= floor]
    print(f"{len(ok)} hold the weakest stage at or above {floor*100:.1f}%")
    for c, r in sorted(ok, key=lambda t: -t[1]["kappa"])[:8]:
        show(f"  em_w={c[0]} thr={c[1]} minrun{''.join(map(str, c[2]))}", r)

    ok2 = [(c, r) for c, r in ok
           if r["median_bout_len"]["rem"] <= truth_rem + 4]
    print(f"\n{len(ok2)} of those also keep the REM median bout within "
          f"{truth_rem+4:.0f} windows")
    for c, r in sorted(ok2, key=lambda t: -t[1]["kappa"])[:8]:
        show(f"  em_w={c[0]} thr={c[1]} minrun{''.join(map(str, c[2]))}", r)

    # honest leave-one-fold-out selection under both constraints
    rem_ok = np.array([r["median_bout_len"]["rem"] <= truth_rem + 4
                       for _, r in scored])
    pooled = np.empty(n, dtype=np.int64)
    chosen = []
    for f, (tr, te) in enumerate(outer):
        best, best_k = None, -9
        for i in range(len(cfgs)):
            if not rem_ok[i]:
                continue
            k, mr_ = kappa_minrec(y[tr], M[i][tr])
            if mr_ >= floor and k > best_k:
                best_k, best = k, i
        if best is None:
            for i in range(len(cfgs)):
                if not rem_ok[i]:
                    continue
                k, _ = kappa_minrec(y[tr], M[i][tr])
                if k > best_k:
                    best_k, best = k, i
        pooled[te] = M[best][te]
        chosen.append(cfgs[best])
    r_hon = metrics(y, pooled, d)
    print()
    show("honest LOFO (viterbi + wake override)", r_hon)
    print("   chosen:", [f"em_w={a} thr={b} minrun{''.join(map(str,c))}"
                         for a, b, c in chosen])

    json.dump({"reference": r_ref, "honest": r_hon,
               "all": [{"cfg": [c[0], c[1], list(c[2])], **r} for c, r in scored]},
              open("iter_08_results.json", "w"), indent=1, default=str)
    C.record("iter_08_viterbi_plus_wake_override",
             "re-applying the wake threshold after Viterbi keeps Viterbi's "
             "kappa without its wake collapse",
             r_hon,
             {"selection": "leave-one-fold-out, weakest stage >= reference and "
                           "REM median bout <= truth+4",
              "chosen_per_fold": [f"em_w={a} thr={b} minrun{''.join(map(str,c))}"
                                  for a, b, c in chosen]},
             notes=("reference acc=%.4f kappa=%.4f min_rec=%.3f rem_bout=%.0f"
                    % (r_ref["acc"], r_ref["kappa"], r_ref["min_recall"],
                       r_ref["median_bout_len"]["rem"])))


if __name__ == "__main__":
    main()
