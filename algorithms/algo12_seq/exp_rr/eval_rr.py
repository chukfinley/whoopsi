"""Reproducible baseline vs +true-RR-HRV variant, identical 5-fold GroupKFold.

Eval = HistGradientBoostingClassifier(class_weight='balanced') + argmax.
Same folds, seed, and model for BOTH baseline and variant. The ONLY difference
is the variant concatenates the cached true-RR HRV features (raw + per-night
z-scored) to X.

Reports per-class recall (A/L/D/R), overall acc, min-recall, and DELTA.
Also reports univariate rem-vs-light and awake-vs-light AUC for each new RR feat.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DS = HERE.parent / "dataset.npz"
RR = HERE / "rr_feats.npz"

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix, roc_auc_score

INT2P = {0: "Awake", 1: "Light", 2: "Deep", 3: "REM"}
SEED = 42
FOLDS = 5


def recalls(yt, yp):
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    r = np.array([cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0 for i in range(4)])
    return r, cm


def run_cv(X, y, groups, sample_weight=None):
    yp = np.zeros(len(y), int)
    gkf = GroupKFold(n_splits=FOLDS)
    for tr, te in gkf.split(X, y, groups):
        clf = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=48,
            min_samples_leaf=20, l2_regularization=0.2,
            class_weight="balanced", random_state=SEED)
        clf.fit(X[tr], y[tr])
        yp[te] = clf.predict(X[te])
    return yp


def report(tag, y, yp, ref=None):
    r, cm = recalls(y, yp)
    acc = (y == yp).mean()
    print(f"\n=== {tag} ===")
    print(f"  overall acc {acc*100:.2f}%   MIN-recall {r.min()*100:.1f}%")
    line = "  recall:  " + "  ".join(f"{INT2P[i]} {r[i]*100:.1f}%" for i in range(4))
    print(line)
    if ref is not None:
        dr = (r - ref) * 100
        print("  DELTA :  " + "  ".join(
            f"{INT2P[i]} {dr[i]:+.1f}pp" for i in range(4)))
    return r, acc


def main():
    t0 = time.time()
    d = np.load(DS, allow_pickle=True)
    X = np.nan_to_num(d["X"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    y = d["y"].astype(int)
    nid = d["night_ids"].astype(int)
    ts = d["timestamps"].astype(np.int64)
    fn = list(d["feature_names"])

    z = np.load(RR, allow_pickle=True)
    R = z["R"].astype(float)
    R_z = z["R_z"].astype(float)
    rfn = list(z["feat_names"])
    # alignment sanity check
    assert np.array_equal(z["ts"].astype(np.int64), ts), "ts misaligned"
    assert np.array_equal(z["night_ids"].astype(int), nid), "night misaligned"
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    R_z = np.nan_to_num(R_z, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"X={X.shape} R={R.shape} nights={len(set(nid.tolist()))}", flush=True)

    # ── BASELINE ──
    print("\nrunning baseline CV ...", flush=True)
    yp0 = run_cv(X, y, nid)
    r0, acc0 = report("BASELINE (115 base feats)", y, yp0)

    # ── VARIANT: base + raw RR + z-scored RR ──
    Xv = np.hstack([X, R, R_z])
    print(f"\nrunning variant CV ... X={Xv.shape}", flush=True)
    yp1 = run_cv(Xv, y, nid)
    report("VARIANT (+15 RR raw +15 RR z-night)", y, yp1, ref=r0)

    # ── univariate AUCs of new RR features ──
    print("\n=== univariate AUC of new RR features ===")
    # build a combined feature dict: raw and z versions
    feats = {}
    for j, nm in enumerate(rfn):
        feats[nm] = R[:, j]
        feats[nm + "_znight"] = R_z[:, j]

    def auc_pair(pos_label, neg_label):
        m = (y == pos_label) | (y == neg_label)
        yy = (y[m] == pos_label).astype(int)
        res = []
        for nm, col in feats.items():
            c = col[m]
            if np.nanstd(c) < 1e-9:
                continue
            try:
                a = roc_auc_score(yy, c)
            except ValueError:
                continue
            res.append((nm, max(a, 1 - a)))  # direction-agnostic
        res.sort(key=lambda x: -x[1])
        return res

    rem_v_light = auc_pair(3, 1)
    awake_v_light = auc_pair(0, 1)
    print("\n  REM-vs-Light (top 12):")
    for nm, a in rem_v_light[:12]:
        print(f"    {nm:24s} {a:.3f}")
    print("\n  Awake-vs-Light (top 12):")
    for nm, a in awake_v_light[:12]:
        print(f"    {nm:24s} {a:.3f}")

    print(f"\n[total {time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
