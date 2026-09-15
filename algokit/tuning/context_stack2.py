"""Context model, with wake given the weight the class imbalance denies it.

The plain context model gains 3.36pp of accuracy but drops wake recall from
74.3% to 50.7%: wake is 6.9% of the data, so a model optimising average loss
has little reason to chase it. The shipped decoder avoided that with an
explicit awake gate and an `aw_boost` term.

Two remedies tried here, both inside the same night-grouped folds:
  * sample weights that lift the wake class
  * a post-hoc threshold on the model's own wake probability, which trades
    precision for recall without retraining
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold

from harness import Data
import research as R

LAB = {0: "awake", 1: "light", 2: "deep", 3: "rem"}
d = Data.load()
y, groups = d.y, d.night_ids
base_probs = np.column_stack([d.p4, d.pa, d.pr])
K = 8


def build(K):
    n, c = base_probs.shape
    out = np.zeros((n, c * (2 * K + 1) + 2), dtype=np.float32)
    for idx in d.order:
        P = base_probs[idx]
        m = len(idx)
        for j, off in enumerate(range(-K, K + 1)):
            src = np.clip(np.arange(m) + off, 0, m - 1)
            out[idx, j * c:(j + 1) * c] = P[src]
        out[idx, -2] = np.arange(m) / max(m - 1, 1)
        srt = np.sort(P[:, :4], axis=1)
        out[idx, -1] = srt[:, -1] - srt[:, -2]
    return out


X = build(K)
base = R.baseline_config(); r0 = R.evaluate(base)
print(f"shipped decoder:  acc={r0['acc']*100:6.2f}%  kappa={r0['kappa']:.4f}  "
      f"min_recall={r0['min_recall']*100:5.1f}%   awake={r0['recall']['awake']*100:.1f}%\n")


def report(label, oof):
    acc = float((oof == y).mean())
    kap = float(cohen_kappa_score(y, oof))
    rec = {LAB[k]: float((oof[y == k] == k).mean()) for k in range(4)}
    print(f"{label:<34} acc={acc*100:6.2f}%  kappa={kap:.4f}  min_recall={min(rec.values())*100:5.1f}%")
    print(f"{'':34} " + "  ".join(f"{k}={v*100:.1f}%" for k, v in rec.items()))
    return acc, kap, rec


def run(w_wake, thr=None):
    oof = np.full(len(y), -1)
    proba = np.zeros((len(y), 4))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        sw = np.ones(len(tr))
        sw[y[tr] == 0] = w_wake
        clf = HistGradientBoostingClassifier(max_iter=300, random_state=0)
        clf.fit(X[tr], y[tr], sample_weight=sw)
        proba[te] = clf.predict_proba(X[te])
        oof[te] = proba[te].argmax(1)
    if thr is not None:
        forced = proba[:, 0] >= thr
        oof = np.where(forced, 0, oof)
    return oof, proba


for w in (1, 2, 3, 5, 8):
    oof, proba = run(w)
    report(f"wake weight x{w}", oof)

print("\nbest weight plus a wake threshold on top:")
oof, proba = run(3)
for thr in (0.5, 0.4, 0.3, 0.25, 0.2):
    o = np.where(proba[:, 0] >= thr, 0, proba.argmax(1))
    report(f"weight x3 + wake thr {thr}", o)
