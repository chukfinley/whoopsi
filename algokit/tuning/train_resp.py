"""Does respiration actually buy anything, measured honestly?

Same model, same folds, same nights — the only difference is five extra
columns. Grouped by night so no night ever appears in both train and test,
because windows inside one night are far too correlated to split.

Reports REM recall separately: that is the stage the features were built for,
and the one whose errors are visible in the hypnogram.
"""
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ds = np.load(HERE / "dataset_resp.npz", allow_pickle=True)
X = np.nan_to_num(ds["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
y = ds["y"].astype(int)
groups = ds["night_ids"].astype(int)
names = [str(n) for n in ds["feature_names"]]
n_new = 5
LAB = {0: "awake", 1: "light", 2: "deep", 3: "rem"}

print(f"{X.shape[0]} windows, {X.shape[1]} features "
      f"({X.shape[1]-n_new} original + {n_new} respiration), "
      f"{len(set(groups.tolist()))} nights")
print(f"respiration coverage: {ds['resp_valid'].mean()*100:.1f}% of windows\n")


def run(cols, label):
    oof = np.full(len(y), -1)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf = HistGradientBoostingClassifier(max_iter=300, random_state=0)
        clf.fit(X[np.ix_(tr, cols)], y[tr])
        oof[te] = clf.predict(X[np.ix_(te, cols)])
    acc = float((oof == y).mean())
    kap = float(cohen_kappa_score(y, oof))
    rec = {LAB[k]: float((oof[y == k] == k).mean()) for k in range(4)}
    print(f"{label:<28} acc={acc*100:6.2f}%  kappa={kap:.4f}  min_recall={min(rec.values())*100:5.1f}%")
    print(f"{'':28} " + "  ".join(f"{k}={v*100:.1f}%" for k, v in rec.items()))
    return acc, kap, rec


old = list(range(X.shape[1] - n_new))
allc = list(range(X.shape[1]))
a0 = run(old, "original features")
a1 = run(allc, "+ respiration")

print(f"\ndelta: accuracy {(a1[0]-a0[0])*100:+.2f}pp   kappa {a1[1]-a0[1]:+.4f}")
for k in ("awake", "light", "deep", "rem"):
    print(f"   {k:<6} {(a1[2][k]-a0[2][k])*100:+.2f}pp")

# which of the five actually carries the signal
print("\nleave-one-out over the five new features (drop one, see what is lost):")
for i, nm in enumerate(names[-n_new:]):
    cols = old + [X.shape[1] - n_new + j for j in range(n_new) if j != i]
    oof = np.full(len(y), -1)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf = HistGradientBoostingClassifier(max_iter=300, random_state=0)
        clf.fit(X[np.ix_(tr, cols)], y[tr])
        oof[te] = clf.predict(X[np.ix_(te, cols)])
    acc = float((oof == y).mean())
    print(f"  without {nm:<20} acc={acc*100:6.2f}%  ({(acc-a1[0])*100:+.2f}pp vs all)")
