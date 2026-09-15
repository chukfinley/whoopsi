"""Can context pick between the top-1 and top-2 posterior?

The 4-class posterior already contains the true label in its top two for 95.7%
of windows, and 82% of argmax errors have the truth ranked second. A Viterbi
with a fixed transition matrix cannot exploit that: it knows which stage tends
to follow which, but not what the surrounding *evidence* looks like.

This trains a second-stage model on the posterior sequence itself — each
window sees its own p4/pa/pr plus those of its neighbours within +-K windows,
and learns to output the final label. Grouped by night so no night is ever in
both train and test.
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
base_probs = np.column_stack([d.p4, d.pa, d.pr])          # 6 columns per window

K = 8   # context half-width, in windows of 60s stride -> +-8 minutes


def build(K: int) -> np.ndarray:
    """Stack each window's own probabilities with its neighbours', per night."""
    n, c = base_probs.shape
    out = np.zeros((n, c * (2 * K + 1) + 2), dtype=np.float32)
    for idx in d.order:                     # index arrays, already time-sorted
        P = base_probs[idx]
        m = len(idx)
        for j, off in enumerate(range(-K, K + 1)):
            src = np.clip(np.arange(m) + off, 0, m - 1)
            out[idx, j * c:(j + 1) * c] = P[src]
        # position in the night, and how far the top two are apart
        out[idx, -2] = np.arange(m) / max(m - 1, 1)
        srt = np.sort(P[:, :4], axis=1)
        out[idx, -1] = srt[:, -1] - srt[:, -2]
    return out


print(f"{len(y)} windows, {len(d.order)} nights")
base = R.baseline_config()
r0 = R.evaluate(base)
print(f"shipped decoder: acc={r0['acc']*100:.2f}%  kappa={r0['kappa']:.4f}  "
      f"min_recall={r0['min_recall']*100:.1f}%\n")

for K in (4, 8, 12):
    X = build(K)
    oof = np.full(len(y), -1)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf = HistGradientBoostingClassifier(max_iter=300, random_state=0)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict(X[te])
    acc = float((oof == y).mean())
    kap = float(cohen_kappa_score(y, oof))
    rec = {LAB[k]: float((oof[y == k] == k).mean()) for k in range(4)}
    print(f"context +-{K:>2} windows ({X.shape[1]:>3} feats): acc={acc*100:6.2f}%  "
          f"kappa={kap:.4f}  min_recall={min(rec.values())*100:5.1f}%")
    print(f"{'':34} " + "  ".join(f"{k}={v*100:.1f}%" for k, v in rec.items()))
