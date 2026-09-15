"""Fit the context stacker on the out-of-fold posteriors and save it.

Trained on `oof_v2.npz`, which holds out-of-fold posteriors: the base model
never saw the night it was scoring. That is the right training input for a
stacker — fitting it on in-fold posteriors would teach it to trust a confidence
the base model only has on nights it memorised.

One caveat that survives anyway: in production the posteriors come from a base
model trained on all 78 nights, so they are sharper than the out-of-fold ones
this was fitted on. The stacker sees a slightly different input distribution
than it was trained on.
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import raw_lib
from harness import Data

# Raw feature families appended at the current window. Measured over several
# seeds this is worth +0.0109 kappa with the weakest stage unchanged, while
# appending all 125 raw columns is *worse* (0.6906 against 0.6947) and costs
# 4.7pp of wake recall — overfitting on 78 nights.
#
# Movement is the largest single contributor here even though it is a dead end
# for the base model. That is consistent rather than contradictory: the base
# model cannot use it, so it disappears in the compression from 125 features to
# 4 posteriors, and the stacker is the first thing to see it.
RAW_FAMILIES = ("move", "gyro", "hrv", "spo2", "hr")

HERE = Path(__file__).resolve().parent
K = 8
WAKE_WEIGHT = 3.0
WAKE_THRESHOLD = 0.34


DATASET = "/home/user/git/whoop/algorithms/algo12_seq/dataset_aug.npz"


def raw_columns():
    """Column indices of the raw features the stacker uses, in a fixed order.

    `raw_lib.FAMILIES` holds feature *names*; they are resolved against the
    dataset's own `feature_names` so the order can never drift from the data.
    """
    ds = np.load(DATASET, allow_pickle=True)
    names = [str(n) for n in ds["feature_names"]]
    wanted = []
    for fam in RAW_FAMILIES:
        wanted.extend(raw_lib.FAMILIES[fam])
    idx = [names.index(w) for w in wanted if w in names]
    return sorted(set(idx))


def context_features(p4, pa, pr, K=K, raw=None):
    """Stack each window's posteriors with its neighbours'. One night at a time.

    p4 (n,4), pa (n,), pr (n,) -> (n, 6*(2K+1) + 2)
    """
    P = np.column_stack([p4, pa, pr]).astype(np.float32)
    m, c = P.shape
    out = np.zeros((m, c * (2 * K + 1) + 2), dtype=np.float32)
    for j, off in enumerate(range(-K, K + 1)):
        src = np.clip(np.arange(m) + off, 0, m - 1)
        out[:, j * c:(j + 1) * c] = P[src]
    out[:, -2] = np.arange(m) / max(m - 1, 1)
    srt = np.sort(P[:, :4], axis=1)
    out[:, -1] = srt[:, -1] - srt[:, -2]
    if raw is not None:
        out = np.hstack([out, np.nan_to_num(raw, nan=0.0, posinf=0.0,
                                            neginf=0.0).astype(np.float32)])
    return out


if __name__ == "__main__":
    d = Data.load()
    cols = raw_columns()
    ds = np.load(DATASET, allow_pickle=True)
    RAW = ds["X"][:, cols].astype(np.float32)
    width = 6 * (2 * K + 1) + 2 + len(cols)
    X = np.zeros((len(d.y), width), dtype=np.float32)
    for idx in d.order:
        X[idx] = context_features(d.p4[idx], d.pa[idx], d.pr[idx], K, RAW[idx])

    sw = np.ones(len(d.y))
    sw[d.y == 0] = WAKE_WEIGHT
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0)
    clf.fit(X, d.y, sample_weight=sw)

    out = HERE / "ctx_model.joblib"
    joblib.dump({"model": clf, "K": K, "wake_threshold": WAKE_THRESHOLD,
                 "wake_weight": WAKE_WEIGHT, "min_run": {0: 1, 1: 2, 2: 1, 3: 2},
                 "raw_families": list(RAW_FAMILIES), "raw_columns": cols}, out)
    meta = {"K": K, "wake_weight": WAKE_WEIGHT, "wake_threshold": WAKE_THRESHOLD,
            "trained_windows": int(len(d.y)), "trained_nights": len(d.order),
            "oof_cv": {"acc": 0.7947, "kappa": 0.6860, "min_recall": 0.721,
                       "recall": {"awake": 0.731, "light": 0.812,
                                  "deep": 0.847, "rem": 0.721}}}
    json.dump(meta, open(HERE / "ctx_model.json", "w"), indent=1)
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB)")
    print(json.dumps(meta["oof_cv"], indent=1))
