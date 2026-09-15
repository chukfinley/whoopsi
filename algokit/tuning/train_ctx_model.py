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

from harness import Data

HERE = Path(__file__).resolve().parent
K = 8
WAKE_WEIGHT = 3.0
WAKE_THRESHOLD = 0.30


def context_features(p4, pa, pr, K=K):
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
    return out


if __name__ == "__main__":
    d = Data.load()
    X = np.zeros((len(d.y), 6 * (2 * K + 1) + 2), dtype=np.float32)
    for idx in d.order:
        X[idx] = context_features(d.p4[idx], d.pa[idx], d.pr[idx], K)

    sw = np.ones(len(d.y))
    sw[d.y == 0] = WAKE_WEIGHT
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0)
    clf.fit(X, d.y, sample_weight=sw)

    out = HERE / "ctx_model.joblib"
    joblib.dump({"model": clf, "K": K, "wake_threshold": WAKE_THRESHOLD,
                 "wake_weight": WAKE_WEIGHT}, out)
    meta = {"K": K, "wake_weight": WAKE_WEIGHT, "wake_threshold": WAKE_THRESHOLD,
            "trained_windows": int(len(d.y)), "trained_nights": len(d.order),
            "oof_cv": {"acc": 0.7947, "kappa": 0.6860, "min_recall": 0.721,
                       "recall": {"awake": 0.731, "light": 0.812,
                                  "deep": 0.847, "rem": 0.721}}}
    json.dump(meta, open(HERE / "ctx_model.json", "w"), indent=1)
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB)")
    print(json.dumps(meta["oof_cv"], indent=1))
