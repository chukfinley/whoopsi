"""Shared utilities for the stronger-learner sweep (exp_base).

Loads dataset_aug.npz, adds per-night z-scored features (same ZCOLS as
regen_gates.py so we keep the proven lever), and provides honest GroupKFold-by-
night OOF generators for base4 / awake-gate / rem-gate using arbitrary learners.

NO leakage: per-night z-scoring uses only within-night stats (per-window
normalization, no cross-night info), and all model fitting is fold-restricted.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

ZCOLS = ["hr_std", "rr_std", "sdnn", "rmssd", "hr_range", "hr_delta", "gyro_std",
         "gyro_mean", "hr_max", "hr_mean", "rr_cv", "hr_masd_std", "breath_irreg",
         "hr_accel_var", "atonia_score"]


def load():
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    X = np.nan_to_num(d["X"].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X, d["y"], d["night_ids"], d["timestamps"], list(d["feature_names"])


def add_znight(X, night_ids, fn):
    cols = [c for c in ZCOLS if c in fn]
    extra = np.zeros((len(X), len(cols)))
    for j, c in enumerate(cols):
        v = X[:, fn.index(c)].astype(float)
        for nid in set(night_ids):
            m = night_ids == nid
            extra[m, j] = (v[m] - v[m].mean()) / (v[m].std() + 1e-6)
    return np.hstack([X, extra]), fn + [c + "_zn" for c in cols]


def make_folds(y, nid, n=5):
    return list(GroupKFold(n).split(y, y, nid))


def oof_base4(X, y, nid, folds, fit_fn):
    """fit_fn(Xtr, ytr) -> fitted model with predict_proba -> (N,4) OOF."""
    p4 = np.zeros((len(y), 4))
    for tr, te in folds:
        m = fit_fn(X[tr], y[tr])
        p4[te] = m.predict_proba(X[te])
    return p4


def oof_gate(X, y, nid, folds, tgt, fit_fn):
    """Binary one-vs-rest gate. fit_fn(Xtr, yb_tr) -> model. Returns P(tgt) OOF."""
    pa = np.zeros(len(y))
    for tr, te in folds:
        yb = (y[tr] == tgt).astype(int)
        m = fit_fn(X[tr], yb)
        pa[te] = m.predict_proba(X[te])[:, 1]
    return pa


def gate_aucs(y, p, tgt):
    """Return (one-vs-rest AUC, vs-light AUC) for a gate scoring P(tgt)."""
    ovr = roc_auc_score((y == tgt).astype(int), p)
    mL = (y == tgt) | (y == 1)
    vl = roc_auc_score((y[mL] == tgt).astype(int), p[mL])
    return ovr, vl
