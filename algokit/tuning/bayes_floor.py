"""How much of the remaining error is even decidable?

The claim "we should be able to score much higher on the nights we already
have" has a testable form: if two windows look nearly identical in feature
space but Whoop labelled them differently, then no model — however large, and
however much data it is given — can get both right. That disagreement rate is
a floor on the error.

Estimated with nearest neighbours: for each window, find its closest neighbours
among windows from OTHER nights, and check how often they carry a different
label. Neighbours from the same night are excluded, otherwise temporal
correlation inside a night flatters the result.
"""
import sys
from pathlib import Path

import numpy as np

A12 = Path("/home/user/git/whoop/algorithms/algo12_seq")
sys.path.insert(0, str(A12))

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ds = np.load(A12 / "dataset_aug.npz", allow_pickle=True)
X = np.nan_to_num(ds["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
y = ds["y"].astype(int)
nid = ds["night_ids"].astype(int)
LAB = {0: "awake", 1: "light", 2: "deep", 3: "rem"}

Xs = StandardScaler().fit_transform(X)
rng = np.random.default_rng(0)
sample = rng.choice(len(y), size=6000, replace=False)

K = 25
nn = NearestNeighbors(n_neighbors=200).fit(Xs)
dist, idx = nn.kneighbors(Xs[sample])

agree = []
maj_correct = []
for row, i in enumerate(sample):
    cand = idx[row]
    cand = cand[nid[cand] != nid[i]][:K]      # neighbours from other nights only
    if len(cand) < 5:
        continue
    labs = y[cand]
    agree.append(float((labs == y[i]).mean()))
    counts = np.bincount(labs, minlength=4)
    maj_correct.append(int(np.argmax(counts) == y[i]))

agree = np.array(agree)
print(f"sampled {len(agree)} windows, {K} nearest neighbours from other nights\n")
print(f"  neighbours sharing the window's own label: {agree.mean()*100:.1f}%")
print(f"  majority vote of neighbours is correct:    {np.mean(maj_correct)*100:.1f}%")
print(f"  -> an oracle that could only see these features and answered with the")
print(f"     neighbourhood majority would score about {np.mean(maj_correct)*100:.0f}%")

print("\nper true stage — how distinctive is each one in feature space?")
for k in range(4):
    m = y[sample[:len(agree)]] == k
    if m.sum() > 20:
        print(f"  {LAB[k]:<6} n={m.sum():<5} neighbour agreement {agree[m].mean()*100:5.1f}%  "
              f"majority correct {np.mean(np.array(maj_correct)[m])*100:5.1f}%")

print("\nWhere do REM windows' neighbours actually live?")
mrem = y[sample[:len(agree)]] == 3
conf = np.zeros(4)
n = 0
for row, i in enumerate(sample[:len(agree)]):
    if y[i] != 3:
        continue
    cand = idx[row]
    cand = cand[nid[cand] != nid[i]][:K]
    if len(cand) < 5:
        continue
    conf += np.bincount(y[cand], minlength=4)
    n += len(cand)
print("  " + "  ".join(f"{LAB[k]}={conf[k]/n*100:.1f}%" for k in range(4)))
