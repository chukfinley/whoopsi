"""Does the train/serve skew in the stacker's inputs actually hurt?

The stacker is fitted on out-of-fold posteriors — correct, because in-fold ones
would teach it to trust a confidence the base model only has on nights it
memorised. But in production the posteriors come from a base model trained on
all 78 nights, so they are sharper than anything it saw while training.

Sharpness is simulated with a temperature applied to the posteriors: T below 1
sharpens, above 1 softens. If the stacker degrades when tested on sharper
inputs than it was trained on, the skew is real, and training with jittered
temperature should make it robust.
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
    """Temperature on the 4-class block; gates get a matching logit scaling."""
    Q = P.copy()
    p = np.clip(Q[:, :4], 1e-9, 1)
    lp = np.log(p) / T
    lp -= lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    Q[:, :4] = e / e.sum(axis=1, keepdims=True)
    for c in (4, 5):
        g = np.clip(Q[:, c], 1e-6, 1 - 1e-6)
        lo = np.log(g / (1 - g)) / T
        Q[:, c] = 1 / (1 + np.exp(-lo))
    return Q


def design(P):
    X = None
    for idx in d.order:
        f = C.context_features(P[idx], OFF)
        if X is None:
            X = np.zeros((len(y), f.shape[1]), dtype=np.float32)
        X[idx] = f
    return X


def cv(train_P, test_P, jitter=None, seed=0):
    """Fit on train_P's design, predict on test_P's, folds grouped by night."""
    Xtr_base, Xte = design(train_P), design(test_P)
    rng = np.random.default_rng(seed)
    proba = np.zeros((len(y), 4))
    for tr, te in GroupKFold(n_splits=5).split(Xtr_base, y, groups):
        if jitter:
            # each fold sees the training nights at a random sharpness
            T = rng.uniform(*jitter)
            Xtr = design(sharpen(train_P, T))
        else:
            Xtr = Xtr_base
        sw = np.ones(len(tr))
        sw[y[tr] == 0] = 3.0
        clf = HistGradientBoostingClassifier(max_iter=300, random_state=0)
        clf.fit(Xtr[tr], y[tr], sample_weight=sw)
        proba[te] = clf.predict_proba(Xte[te])
    pred = np.where(proba[:, 0] >= 0.30, 0, proba.argmax(1))
    acc = float((pred == y).mean())
    kap = float(cohen_kappa_score(y, pred))
    rec = {C.LAB[k]: float((pred[y == k] == k).mean()) for k in range(4)}
    return {"acc": acc, "kappa": kap, "recall": rec,
            "min_recall": min(rec.values()), "n_features": Xte.shape[1]}


P = C.posteriors()
print("How much does the stacker suffer when served sharper posteriors?\n")
print(f"{'served at':<22}{'acc':>9}{'kappa':>9}{'min_rec':>9}")
print("-" * 49)
for T in (1.0, 0.8, 0.6, 0.45, 0.3):
    r = cv(P, sharpen(P, T))
    tag = "as trained (T=1.0)" if T == 1.0 else f"sharper, T={T}"
    print(f"{tag:<22}{r['acc']*100:>8.2f}%{r['kappa']:>9.4f}{r['min_recall']*100:>8.1f}%")

print("\nTraining with random sharpness, then serving sharp:")
for jit in [(0.4, 1.0), (0.3, 1.2)]:
    r = cv(P, sharpen(P, 0.45), jitter=jit)
    print(f"  jitter T in {jit}, served T=0.45: acc={r['acc']*100:.2f}%  "
          f"kappa={r['kappa']:.4f}  min_rec={r['min_recall']*100:.1f}%")
    C.record("calibration_skew",
             "The stacker trains on out-of-fold posteriors but is served sharper "
             "in-fold ones; does temperature jitter during training make it robust?",
             r, {"offsets": "range(-8,9)", "train_jitter": list(jit),
                 "served_temperature": 0.45},
             "Sharpness simulated with a temperature on the posteriors.")
