"""Can training on jittered sharpness make the stacker robust to the skew?

Serving the stacker posteriors sharper than it was trained on costs it up to
2.25pp. If it is trained on posteriors at randomly varying sharpness, it should
stop relying on the absolute confidence level and read only the shape.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold

import ctx_lib as C

d = C.data()
y, groups = d.y, d.night_ids
OFF = list(range(-8, 9))


def sharpen(P, T):
    Q = P.copy()
    p = np.clip(Q[:, :4], 1e-9, 1)
    lp = np.log(p) / T
    lp -= lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    Q[:, :4] = e / e.sum(axis=1, keepdims=True)
    for c in (4, 5):
        g = np.clip(Q[:, c], 1e-6, 1 - 1e-6)
        Q[:, c] = 1 / (1 + np.exp(-np.log(g / (1 - g)) / T))
    return Q


def design(P):
    X = None
    for idx in d.order:
        f = C.context_features(P[idx], OFF)
        if X is None:
            X = np.zeros((len(y), f.shape[1]), dtype=np.float32)
        X[idx] = f
    return X


P = C.posteriors()
# pre-build a few sharpness levels once; rebuilding per fold was the bottleneck
LEVELS = [0.4, 0.6, 0.8, 1.0, 1.2]
DESIGNS = {T: design(sharpen(P, T)) for T in LEVELS}
print("pre-built designs at T =", LEVELS)


def cv(augment: bool, serve_T: float, seed=0):
    Xte = DESIGNS[serve_T]
    rng = np.random.default_rng(seed)
    proba = np.zeros((len(y), 4))
    for f, (tr, te) in enumerate(GroupKFold(n_splits=5).split(Xte, y, groups)):
        if augment:
            # each training row is drawn at one of the sharpness levels
            pick = rng.choice(LEVELS, size=len(tr))
            Xtr = np.zeros((len(tr), Xte.shape[1]), dtype=np.float32)
            for T in LEVELS:
                m = pick == T
                if m.any():
                    Xtr[m] = DESIGNS[T][tr[m]]
        else:
            Xtr = DESIGNS[1.0][tr]
        sw = np.ones(len(tr))
        sw[y[tr] == 0] = 3.0
        clf = HistGradientBoostingClassifier(max_iter=300, random_state=0)
        clf.fit(Xtr, y[tr], sample_weight=sw)
        proba[te] = clf.predict_proba(Xte[te])
    pred = np.where(proba[:, 0] >= 0.30, 0, proba.argmax(1))
    rec = {C.LAB[k]: float((pred[y == k] == k).mean()) for k in range(4)}
    return {"acc": float((pred == y).mean()), "kappa": float(cohen_kappa_score(y, pred)),
            "recall": rec, "min_recall": min(rec.values()), "n_features": Xte.shape[1]}


print(f"\n{'training':<26}{'served at':<12}{'acc':>9}{'kappa':>9}{'min_rec':>9}")
print("-" * 65)
for serve in (1.0, 0.6, 0.4):
    r0 = cv(False, serve)
    r1 = cv(True, serve)
    print(f"{'plain (T=1 only)':<26}T={serve:<10}{r0['acc']*100:>8.2f}%{r0['kappa']:>9.4f}{r0['min_recall']*100:>8.1f}%")
    print(f"{'sharpness-augmented':<26}T={serve:<10}{r1['acc']*100:>8.2f}%{r1['kappa']:>9.4f}{r1['min_recall']*100:>8.1f}%")
    if serve == 0.6:
        C.record("calibration_jitter",
                 "Train the stacker on posteriors at randomly varying sharpness so "
                 "it reads the shape rather than the confidence level",
                 r1, {"offsets": "range(-8,9)", "train_levels": LEVELS,
                      "served_temperature": serve},
                 f"Plain training served at the same sharpness scores "
                 f"{r0['acc']*100:.2f}%.")
