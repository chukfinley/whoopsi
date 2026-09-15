"""Learning curve, done properly.

The first attempt had two real flaws: it trained only the 4-class base and
skipped the gates and the Viterbi decoder, and it extrapolated a 1/n fit from
six noisy points where the last point contradicted the fit.

This one:
  * repeats each size 12 times instead of 5, so the noise band is honest
  * reports the spread, not just the mean
  * asks the separate question the first run never asked — whether the limit is
    data or capacity. If tripling model capacity on the SAME data changes
    nothing, more nights will not help either; if it does help, the model is
    too small and the data is not the binding constraint.
"""
import sys
from pathlib import Path

import numpy as np

A12 = Path("/home/user/git/whoop/algorithms/algo12_seq")
sys.path.insert(0, str(A12))
sys.path.insert(0, str(A12.parent))

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score

ds = np.load(A12 / "dataset_aug.npz", allow_pickle=True)
X = np.nan_to_num(ds["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
y = ds["y"].astype(int)
nid = ds["night_ids"].astype(int)
nights = np.array(sorted(set(nid.tolist())))
print(f"{X.shape[0]} windows, {X.shape[1]} features, {len(nights)} nights")
print("NOTE: this trains the 4-class base only — no gates, no Viterbi. The full\n"
      "algo12 pipeline scores ~1.3pp above this. The SHAPE of the curve is the\n"
      "point, not its absolute level.\n")

rng = np.random.default_rng(7)
SIZES = [10, 20, 30, 40, 50, 60]
REPEATS = 12
HOLDOUT = 18

print(f"{'train nights':>13}{'accuracy':>11}{'std':>8}{'min':>8}{'max':>8}{'kappa':>8}")
print("-" * 55)
curve = []
for size in SIZES:
    accs, kaps = [], []
    for rep in range(REPEATS):
        perm = rng.permutation(nights)
        test_n, pool = perm[:HOLDOUT], perm[HOLDOUT:]
        train_n = pool[:size]
        tr, te = np.isin(nid, train_n), np.isin(nid, test_n)
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=rep)
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[te])
        accs.append(float((p == y[te]).mean()))
        kaps.append(float(cohen_kappa_score(y[te], p)))
    curve.append((size, np.mean(accs), np.std(accs), np.mean(kaps)))
    print(f"{size:>13}{np.mean(accs)*100:>10.2f}%{np.std(accs)*100:>7.2f}%"
          f"{np.min(accs)*100:>7.2f}%{np.max(accs)*100:>7.2f}%{np.mean(kaps):>8.3f}")

print("\nIs the difference between 30 and 60 nights bigger than the noise?")
lo = [c for c in curve if c[0] == 30][0]
hi = [c for c in curve if c[0] == 60][0]
sep = (hi[1] - lo[1]) / np.sqrt(lo[2] ** 2 + hi[2] ** 2)
print(f"  30 nights {lo[1]*100:.2f}% +/- {lo[2]*100:.2f}   "
      f"60 nights {hi[1]*100:.2f}% +/- {hi[2]*100:.2f}   separation {sep:.1f} sigma")

print("\nCAPACITY TEST — same 60 nights, three model sizes:")
print("  if a bigger model keeps gaining, the limit is capacity, not data")
perm = rng.permutation(nights)
test_n, train_n = perm[:HOLDOUT], perm[HOLDOUT:HOLDOUT + 60]
tr, te = np.isin(nid, train_n), np.isin(nid, test_n)
for label, kw in (("small  (100 iter, depth 4)", dict(max_iter=100, max_depth=4)),
                  ("shipped(200 iter, default)", dict(max_iter=200)),
                  ("large  (800 iter, 63 leaf)", dict(max_iter=800, max_leaf_nodes=63)),
                  ("huge   (2000 iter, 127 lf)", dict(max_iter=2000, max_leaf_nodes=127,
                                                      learning_rate=0.05))):
    clf = HistGradientBoostingClassifier(random_state=0, **kw)
    clf.fit(X[tr], y[tr])
    p = clf.predict(X[te])
    tr_p = clf.predict(X[tr])
    print(f"  {label}: test {float((p==y[te]).mean())*100:6.2f}%   "
          f"train {float((tr_p==y[tr]).mean())*100:6.2f}%   "
          f"kappa {cohen_kappa_score(y[te], p):.3f}")
