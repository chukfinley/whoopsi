"""Shared data loading, per-night z-scoring, splits, and scoring for the
sequence-model experiments. Honest GroupKFold(5) by night_id, no leakage:
all feature scaling and per-night z-scoring is fit on train (or computed
strictly within a night, which never crosses nights).
"""
import sys
from pathlib import Path
import numpy as np
from collections import Counter
from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # algo12_seq
INT_TO_PHASE = {0: "awake", 1: "light", 2: "deep", 3: "rem"}

# same per-night z-score columns the production gates use (regen_gates.ZCOLS)
ZCOLS = ["hr_std", "rr_std", "sdnn", "rmssd", "hr_range", "hr_delta", "gyro_std",
         "gyro_mean", "hr_max", "hr_mean", "rr_cv", "hr_masd_std", "breath_irreg",
         "hr_accel_var", "atonia_score"]


def load_raw():
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    X = np.nan_to_num(d["X"].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = d["y"].astype(np.int64)
    nid = d["night_ids"].astype(np.int64)
    ts = d["timestamps"].astype(np.int64)
    fn = list(d["feature_names"])
    return X, y, nid, ts, fn


def add_znight(X, nid, fn):
    """Append per-night z-scored ZCOLS. Per-night statistic = within one night,
    so it never leaks across the train/test split (groups are whole nights)."""
    cols = [c for c in ZCOLS if c in fn]
    extra = np.zeros((len(X), len(cols)))
    for j, c in enumerate(cols):
        v = X[:, fn.index(c)].astype(float)
        for n in np.unique(nid):
            m = nid == n
            extra[m, j] = (v[m] - v[m].mean()) / (v[m].std() + 1e-6)
    return np.hstack([X, extra]), fn + [c + "_zn" for c in cols]


def night_order(nid, ts):
    """ts-sorted global index arrays per night, ordered by sorted night id."""
    order = {}
    for n in sorted(np.unique(nid).tolist()):
        idx = np.where(nid == n)[0]
        idx = idx[np.argsort(ts[idx])]
        order[n] = idx
    return order


def splits(X, y, nid, n_splits=5):
    return list(GroupKFold(n_splits=n_splits).split(X, y, nid))


def recalls(yt, yp):
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    r = np.array([cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0 for i in range(4)])
    return r, cm


def report(name, yt, yp):
    yt = np.asarray(yt); yp = np.asarray(yp)
    r, cm = recalls(yt, yp)
    acc = (yt == yp).mean()
    print(f"\n=== {name} ===")
    print(f"  overall acc {acc*100:.2f}%   min-recall {r.min()*100:.1f}%")
    print("  " + "  ".join(f"{INT_TO_PHASE[i]} {r[i]*100:.1f}%" for i in range(4)))
    for i in range(4):
        print("   ", "  ".join(f"{cm[i, j]:5d}" for j in range(4)))
    return dict(name=name, acc=float(acc), min_recall=float(r.min()),
                awake=float(r[0]), light=float(r[1]), deep=float(r[2]), rem=float(r[3]))


V2_BASELINE = dict(name="v2 cascade (nested-CV champion)", acc=0.755, min_recall=0.730,
                   awake=0.730, light=0.732, deep=0.840, rem=0.730)


def print_dist(y, nid):
    print(f"data: n={len(y)} nights={len(np.unique(nid))} dist={dict(Counter(y.tolist()))}")
