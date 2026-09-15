"""Per-stage minimum run length, with the wake threshold re-tuned around it.

iter_02 showed two things. Viterbi over the context posteriors buys kappa but
pays for it with wake recall (72.1% -> 59.9%) and stretches REM bouts from a
median of 4 windows to 18 against a truth median of 10, so it is the same
failure the shipped decoder has. Plain despeckling is milder and moves bout
length TOWARDS the truth - the context model's bouts are too SHORT, not too
long, which is the opposite of the shipped Viterbi's problem.

Both smoothing and despeckling cost wake recall, because true wake bouts really
are short (truth median 3 windows) and a blanket minimum run erases them. So the
minimum run length is per stage here, and the wake threshold is re-tuned jointly
instead of being frozen at 0.30.

Nothing in this script fits a model; it works on the cached out-of-fold
probabilities, so the grid is free.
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

import ctx_lib as C
from harness import bout_stats
from iter_02_smooth import smooth_proba

LAB = ("awake", "light", "deep", "rem")


def runs(s):
    """[(start, stop_exclusive, stage), ...] for one night."""
    out = []
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        out.append((i, j + 1, int(s[i])))
        i = j + 1
    return out


def min_run(seq, order, min_len):
    """Dissolve every run shorter than its stage's minimum, shortest first.

    Shortest-first matters: dissolving a 1-window run can merge two runs of the
    same stage on either side, which may lift a neighbour above its own minimum
    and save it from being dissolved in turn.
    """
    out = seq.copy()
    ml = np.asarray(min_len, dtype=int)
    for idx in order:
        s = out[idx].copy()
        while True:
            rs = runs(s)
            cand = [(b - a, k) for k, (a, b, st) in enumerate(rs)
                    if b - a < ml[st]]
            if not cand or len(rs) == 1:
                break
            _, k = min(cand)
            a, b, st = rs[k]
            left = rs[k - 1] if k > 0 else None
            right = rs[k + 1] if k + 1 < len(rs) else None
            if left is None:
                s[a:b] = right[2]
            elif right is None:
                s[a:b] = left[2]
            else:
                # merge into the longer neighbour: it is the more confident one
                s[a:b] = left[2] if (left[1] - left[0]) >= (right[1] - right[0]) \
                    else right[2]
        out[idx] = s
    return out


def metrics(y, pred, d):
    acc = float((pred == y).mean())
    kap = float(cohen_kappa_score(y, pred))
    rec = {LAB[k]: float((pred[y == k] == k).mean()) for k in range(4)}
    b = bout_stats(pred, d.night_ids, d.order)
    return {"acc": acc, "kappa": kap, "recall": rec,
            "min_recall": float(min(rec.values())),
            "n_features": 104,
            "median_bout_len": b["median_bout_len"],
            "bouts_per_night": b["bouts_per_night"],
            "beats_context_ref": bool(acc > C.CONTEXT_REF["acc"]),
            "beats_shipped": bool(acc > C.BASELINE["acc"])}


def show(label, r):
    bl = r["median_bout_len"]
    print(f"{label:<40} acc={r['acc']*100:6.2f}%  kap={r['kappa']:.4f}  "
          f"min_rec={r['min_recall']*100:5.1f}%  | "
          + " ".join(f"{k[:1]}={v*100:.1f}" for k, v in r["recall"].items())
          + "  | bout " + " ".join(f"{k[:1]}={bl[k]:.0f}" for k in LAB))


def main():
    proba = np.load("iter_ctx_oof.npz")["proba"]
    d = C.data()
    y = d.y

    tb = bout_stats(y, d.night_ids, d.order)["median_bout_len"]
    print("truth median bout (windows):", {k: round(v) for k, v in tb.items()})
    ref = np.where(proba[:, 0] >= 0.30, 0, proba.argmax(1))
    r_ref = metrics(y, ref, d)
    show("REFERENCE ctx+-8 thr0.30", r_ref)
    print()

    rows = []
    smoothed = {0: proba, 1: smooth_proba(d, proba, 1)}
    grid_a = (1, 2, 3)
    grid_rest = (1, 2, 3, 4, 5)
    for k in (0, 1):
        P = smoothed[k]
        for thr in (0.34, 0.30, 0.26, 0.22, 0.18):
            base = np.where(P[:, 0] >= thr, 0, P.argmax(1))
            for ma, ml_, md, mr in itertools.product(grid_a, grid_rest,
                                                     grid_rest, grid_rest):
                if (ma, ml_, md, mr) == (1, 1, 1, 1) and k == 0 and thr == 0.30:
                    pass
                p = base if max(ma, ml_, md, mr) == 1 else \
                    min_run(base, d.order, (ma, ml_, md, mr))
                r = metrics(y, p, d)
                rows.append({"smooth": k, "thr": thr,
                             "min_run": (ma, ml_, md, mr), **r})
    print(f"{len(rows)} configurations scored\n")

    def name(r):
        return (f"smooth{r['smooth']} thr{r['thr']} "
                f"minrun{''.join(str(x) for x in r['min_run'])}")

    best_k = max(rows, key=lambda r: r["kappa"])
    print("best kappa, unconstrained:")
    show("  " + name(best_k), best_k)

    ok = [r for r in rows if r["min_recall"] >= r_ref["min_recall"]]
    print(f"\n{len(ok)} configurations hold the weakest stage at or above "
          f"the reference's {r_ref['min_recall']*100:.1f}%")
    best_c = max(ok, key=lambda r: r["kappa"]) if ok else None
    if best_c:
        print("best kappa among those:")
        show("  " + name(best_c), best_c)

    ok2 = [r for r in rows if r["min_recall"] >= 0.74]
    if ok2:
        b2 = max(ok2, key=lambda r: r["kappa"])
        print("\nbest kappa with the weakest stage at or above the shipped "
              "decoder's 74.0%:")
        show("  " + name(b2), b2)

    print("\ntop 12 by kappa:")
    for r in sorted(rows, key=lambda r: -r["kappa"])[:12]:
        show("  " + name(r), r)

    print("\ntop 12 by weakest stage, then kappa:")
    for r in sorted(rows, key=lambda r: (-r["min_recall"], -r["kappa"]))[:12]:
        show("  " + name(r), r)

    json.dump(rows, open("iter_05_results.json", "w"), indent=1, default=str)
    target = best_c or best_k
    C.record("iter_05_perstage_minrun",
             "a per-stage minimum run length plus a re-tuned wake threshold "
             "beats the context reference without shortening the weakest stage",
             {k: v for k, v in target.items()
              if k not in ("smooth", "thr", "min_run")},
             {"smooth": target["smooth"], "wake_threshold": target["thr"],
              "min_run_awake_light_deep_rem": list(target["min_run"]),
              "offsets": "range(-8,9)", "wake_weight": 3.0},
             notes=("reference in the same script: acc=%.4f kappa=%.4f "
                    "min_rec=%.3f; truth median bout %s"
                    % (r_ref["acc"], r_ref["kappa"], r_ref["min_recall"],
                       {k: round(v) for k, v in tb.items()})))


if __name__ == "__main__":
    main()
