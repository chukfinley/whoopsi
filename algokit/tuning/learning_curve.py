"""Would more nights actually help?

The question is whether the model is data-limited or capacity-limited. If
accuracy is still climbing at 78 nights, another year of wear is worth
collecting; if the curve has flattened, it is not.

Trains the 4-class base on subsets of nights and evaluates on held-out nights,
repeating with different random subsets so the answer is not one lucky split.
Nights are the unit, never windows — windows from the same night are highly
correlated, and splitting on them would leak and flatter the result.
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
print(f"{X.shape[0]} windows, {X.shape[1]} features, {len(nights)} nights\n")

rng = np.random.default_rng(0)
SIZES = [10, 20, 30, 40, 50, 60]
REPEATS = 5
HOLDOUT = 18

print(f"{'train nights':>13}{'accuracy':>11}{'kappa':>9}{'+/- acc':>9}")
print("-" * 43)
curve = []
for size in SIZES:
    accs, kaps = [], []
    for rep in range(REPEATS):
        perm = rng.permutation(nights)
        test_n, pool = perm[:HOLDOUT], perm[HOLDOUT:]
        train_n = pool[:size]
        tr = np.isin(nid, train_n)
        te = np.isin(nid, test_n)
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=rep)
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[te])
        accs.append(float((p == y[te]).mean()))
        kaps.append(float(cohen_kappa_score(y[te], p)))
    curve.append((size, np.mean(accs), np.mean(kaps), np.std(accs)))
    print(f"{size:>13}{np.mean(accs)*100:>10.2f}%{np.mean(kaps):>9.3f}{np.std(accs)*100:>8.2f}%")

print("\nmarginal gain per +10 nights:")
for i in range(1, len(curve)):
    d = (curve[i][1] - curve[i - 1][1]) * 100
    print(f"  {curve[i-1][0]:>2} -> {curve[i][0]:>2} nights: {d:+.2f}pp accuracy")

# extrapolate: fit acc = a - b / n, the usual shape for this kind of curve
n = np.array([c[0] for c in curve], dtype=float)
a = np.array([c[1] for c in curve])
A = np.vstack([np.ones_like(n), -1.0 / n]).T
coef, *_ = np.linalg.lstsq(A, a, rcond=None)
ceiling, b = coef
print(f"\nfit acc = {ceiling*100:.2f}% - {b*100:.1f}/n")
for target in (78, 150, 300, 443):
    print(f"  predicted at {target:>3} nights: {(ceiling - b/target)*100:.2f}%")
print(f"  asymptotic ceiling: {ceiling*100:.2f}%")
