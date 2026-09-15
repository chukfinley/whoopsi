"""Sequence post-processing on top of the context model's probabilities.

The context model sees its neighbours in its *inputs* but nothing constrains
its *outputs*, so it is free to emit one-window flicker that no hypnogram
contains. Three families are tried here, all on the cached out-of-fold
probabilities from iter_01:

  * Viterbi / HMM over the context posteriors, transition matrix fitted on the
    training nights of the same fold (16 numbers, but fitted in-fold anyway)
  * probability smoothing (a moving average over the posterior sequence)
  * despeckling: any run shorter than L windows is dissolved into its
    neighbours

Bout structure is reported for everything, because the shipped Viterbi already
over-lengthens REM (median 24 min against a truth median of 9) and a smoother
that lengthens bouts further is a regression even if accuracy rises.
"""
from __future__ import annotations

import os as _os
# This machine runs many agents at once. With the default thread count the
# BLAS/OpenMP pools of every process fight for the same 16 cores and one fit
# took 244s; pinned to one thread the same fit takes 5s. Set before numpy.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")


import numpy as np
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold

import ctx_lib as C
import decode_v3 as H
from fast import pack, viterbi_batch
from harness import bout_stats

LAB = ("awake", "light", "deep", "rem")
TRUTH_BOUT = None


def metrics(y, pred, order, night_ids, n_features=104):
    acc = float((pred == y).mean())
    kap = float(cohen_kappa_score(y, pred))
    rec = {LAB[k]: float((pred[y == k] == k).mean()) for k in range(4)}
    b = bout_stats(pred, night_ids, order)
    return {"acc": acc, "kappa": kap, "recall": rec,
            "min_recall": float(min(rec.values())),
            "n_features": n_features,
            "median_bout_len": b["median_bout_len"],
            "bouts_per_night": b["bouts_per_night"],
            "beats_context_ref": bool(acc > C.CONTEXT_REF["acc"]),
            "beats_shipped": bool(acc > C.BASELINE["acc"])}


def show(label, r):
    bl = r["median_bout_len"]
    print(f"{label:<34} acc={r['acc']*100:6.2f}%  kap={r['kappa']:.4f}  "
          f"min_rec={r['min_recall']*100:5.1f}%  | "
          + " ".join(f"{k[:1]}={v*100:.1f}" for k, v in r["recall"].items())
          + "  | bout " + " ".join(f"{k[:1]}={bl[k]:.0f}" for k in LAB))


def folds(y, groups):
    dummy = np.zeros((len(y), 1))
    return list(GroupKFold(n_splits=5).split(dummy, y, groups))


def night_index_map(order, night_ids):
    """night array position -> the index array for that night."""
    return {i: idx for i, idx in enumerate(order)}


def viterbi_pred(d, proba, fold_list, em_w=1.0, wake_bonus=0.0,
                 diag_scale=(1.0, 1.0, 1.0, 1.0)):
    """Viterbi over the CONTEXT posteriors, per-fold transition matrix."""
    out = np.empty(len(d.y), dtype=np.int64)
    log_p = np.log(np.clip(proba, 1e-9, 1.0))
    bonus = np.zeros(4)
    bonus[0] = wake_bonus
    for tr, te in fold_list:
        tr_set = set(np.unique(d.night_ids[tr]).tolist())
        te_set = set(np.unique(d.night_ids[te]).tolist())
        tr_order = [idx for idx in d.order if int(d.night_ids[idx[0]]) in tr_set]
        te_order = [idx for idx in d.order if int(d.night_ids[idx[0]]) in te_set]
        counts = H.fit_transition(d.y, tr_order)
        lt = H.trans_full(counts)
        ds = np.asarray(diag_scale, dtype=float)
        if not np.allclose(ds, 1.0):
            t = np.exp(lt)
            for s in range(4):
                t[s, s] *= ds[s]
            t = t / t.sum(axis=1, keepdims=True)
            lt = np.log(np.clip(t, 1e-12, None))
        li = H.fit_init(d.y, tr_order)
        ems = [em_w * log_p[idx] + bonus[None, :] for idx in te_order]
        packed, mask = pack(ems)
        for idx, path in zip(te_order, viterbi_batch(packed, mask, lt, li)):
            out[idx] = path
    return out


def smooth_proba(d, proba, k):
    """Moving average of the posterior sequence inside each night."""
    if k <= 0:
        return proba
    out = np.empty_like(proba)
    w = np.ones(2 * k + 1) / (2 * k + 1)
    for idx in d.order:
        P = proba[idx]
        m = len(idx)
        acc = np.zeros_like(P)
        for j, off in enumerate(range(-k, k + 1)):
            src = np.clip(np.arange(m) + off, 0, m - 1)
            acc += w[j] * P[src]
        out[idx] = acc
    return out


def despeckle(d, pred, min_len):
    """Dissolve any run shorter than min_len into the surrounding stage."""
    out = pred.copy()
    for idx in d.order:
        s = out[idx].copy()
        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(s):
                j = i
                while j + 1 < len(s) and s[j + 1] == s[i]:
                    j += 1
                run = j - i + 1
                if run < min_len:
                    left = s[i - 1] if i > 0 else None
                    right = s[j + 1] if j + 1 < len(s) else None
                    if left is None and right is None:
                        pass
                    elif left is None:
                        s[i:j + 1] = right; changed = True
                    elif right is None:
                        s[i:j + 1] = left; changed = True
                    else:
                        s[i:j + 1] = left if left == right else (
                            left if i > 0 else right)
                        changed = True
                i = j + 1
        out[idx] = s
    return out


def main():
    z = np.load("iter_ctx_oof.npz")
    proba = z["proba"]
    d = C.data()
    y = d.y
    fl = folds(y, d.night_ids)

    tb = bout_stats(y, d.night_ids, d.order)
    print("truth median bout (windows):",
          {k: round(v, 1) for k, v in tb["median_bout_len"].items()})
    print("truth bouts/night:",
          {k: round(v, 1) for k, v in tb["bouts_per_night"].items()})
    print()

    ref = np.where(proba[:, 0] >= 0.30, 0, proba.argmax(1))
    r_ref = metrics(y, ref, d.order, d.night_ids)
    show("REFERENCE ctx+-8 thr0.30", r_ref)
    r_arg = metrics(y, proba.argmax(1), d.order, d.night_ids)
    show("ctx argmax (no threshold)", r_arg)
    print()

    results = {}

    print("--- A. Viterbi over the CONTEXT posteriors ---")
    for em_w in (0.5, 1.0, 2.0, 3.0):
        for wb in (0.0, 0.5, 1.0):
            p = viterbi_pred(d, proba, fl, em_w=em_w, wake_bonus=wb)
            r = metrics(y, p, d.order, d.night_ids)
            results[f"viterbi w{em_w} wb{wb}"] = r
            show(f"viterbi em_w={em_w} wake+{wb}", r)
    print()

    print("--- B. smoothing the posterior sequence, then threshold ---")
    for k in (1, 2, 3, 5):
        sp = smooth_proba(d, proba, k)
        for thr in (0.30, 0.25):
            p = np.where(sp[:, 0] >= thr, 0, sp.argmax(1))
            r = metrics(y, p, d.order, d.night_ids)
            results[f"smooth k{k} thr{thr}"] = r
            show(f"smooth +-{k} thr{thr}", r)
    print()

    print("--- C. despeckle the reference prediction ---")
    for L in (2, 3, 4, 5):
        p = despeckle(d, ref, L)
        r = metrics(y, p, d.order, d.night_ids)
        results[f"despeckle L{L}"] = r
        show(f"despeckle min run {L}", r)
    print()

    print("--- D. best Viterbi, then despeckle ---")
    best_v = max((k for k in results if k.startswith("viterbi")),
                 key=lambda k: results[k]["kappa"])
    print("best viterbi by kappa:", best_v)
    em_w, wb = best_v.split()[1][1:], best_v.split()[2][2:]
    pv = viterbi_pred(d, proba, fl, em_w=float(em_w), wake_bonus=float(wb))
    for L in (2, 3):
        p = despeckle(d, pv, L)
        r = metrics(y, p, d.order, d.night_ids)
        results[f"{best_v} + despeckle L{L}"] = r
        show(f"{best_v} +despeckle{L}", r)

    best = max(results, key=lambda k: results[k]["kappa"])
    print(f"\nbest overall by kappa: {best}")
    show("  -> " + best, results[best])
    C.record("iter_02_seq_postproc",
             "constraining the context model's OUTPUT sequence (Viterbi, "
             "smoothing, despeckle) recovers what per-window classification loses",
             results[best], {"variant": best},
             notes=("reference in the same script: acc=%.4f kappa=%.4f min_rec=%.3f"
                    % (r_ref["acc"], r_ref["kappa"], r_ref["min_recall"])))
    import json
    json.dump({k: v for k, v in results.items()}, open("iter_02_results.json", "w"),
              indent=1, default=str)


if __name__ == "__main__":
    main()
