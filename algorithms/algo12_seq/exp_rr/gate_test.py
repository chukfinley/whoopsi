"""Does true-RR HRV lift the DEDICATED binary gates (the operating point
algo12_seq actually uses)? OOF AUC of awake-gate and rem-gate, baseline vs
+RR, identical GroupKFold. Uses LightGBM like algo12_seq best.py gates.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DS = HERE.parent / "dataset.npz"
RR = HERE / "rr_feats.npz"
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

SEED = 42; FOLDS = 5


def oof_gate(X, y, groups, target, pos_w):
    p = np.zeros(len(y))
    yb = (y == target).astype(int)
    for tr, te in GroupKFold(n_splits=FOLDS).split(X, y, groups):
        sw = np.where(yb[tr] == 1, pos_w, 1.0)
        m = lgb.LGBMClassifier(n_estimators=400, num_leaves=32, max_depth=5,
            learning_rate=0.03, min_child_samples=20, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, reg_lambda=0.3,
            random_state=SEED, n_jobs=4, verbose=-1)
        m.fit(X[tr], yb[tr], sample_weight=sw)
        p[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(yb, p)


def main():
    t0 = time.time()
    d = np.load(DS, allow_pickle=True)
    X = np.nan_to_num(d["X"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    y = d["y"].astype(int); nid = d["night_ids"].astype(int)
    z = np.load(RR, allow_pickle=True)
    R = np.nan_to_num(z["R"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    Rz = np.nan_to_num(z["R_z"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    Xv = np.hstack([X, R, Rz])
    print(f"X={X.shape} Xv={Xv.shape}", flush=True)

    for tgt, name, w in [(0, "AWAKE gate", 12.0), (3, "REM gate", 3.0)]:
        a0 = oof_gate(X, y, nid, tgt, w)
        a1 = oof_gate(Xv, y, nid, tgt, w)
        print(f"{name}: baseline AUC {a0:.4f} -> +RR {a1:.4f}  ({(a1-a0)*100:+.2f}pp)", flush=True)
    print(f"[{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
