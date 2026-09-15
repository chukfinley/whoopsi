"""Add the respiration features to the training set and retrain.

breath_cv separates REM from light at d=0.42 where the best existing feature
manages 0.06. This computes the five respiration descriptors for every window
already in `dataset_aug.npz` — same window starts, same nights, so the new
columns line up with the existing labels — and writes an extended dataset.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/git/whoop/algokit/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from algokit.core import io
from rsa_features import respiration_features, rr_series

A12 = Path("/home/user/git/whoop/algorithms/algo12_seq")
WINDOW_S = 120
NEW = ["resp_rate_hz", "resp_power_frac", "resp_entropy",
       "resp_concentration", "breath_cv"]

ds = np.load(A12 / "dataset_aug.npz", allow_pickle=True)
X = ds["X"].astype(np.float64)
y = ds["y"].astype(int)
nid = ds["night_ids"].astype(int)
tss = ds["timestamps"].astype(np.int64)
names = [str(n) for n in ds["feature_names"]]
print(f"existing: {X.shape[0]} windows x {X.shape[1]} features, {len(set(nid.tolist()))} nights")

extra = np.full((len(y), len(NEW)), np.nan)
for n in sorted(set(nid.tolist())):
    m = np.where(nid == n)[0]
    lo, hi = int(tss[m].min()), int(tss[m].max()) + WINDOW_S
    ts, rr = rr_series(io.DEFAULT_DB, lo, hi)
    if len(rr) < 300:
        continue
    for i in m:
        w0 = int(tss[i])
        sel = (ts >= w0) & (ts < w0 + WINDOW_S)
        if sel.sum() < 30:
            continue
        f = respiration_features(rr[sel])
        if f:
            extra[i] = [f.get(k, np.nan) for k in NEW]
    done = np.isfinite(extra[m, 0]).sum()
    print(f"  night {n:>3}: {done}/{len(m)} windows got respiration features", flush=True)

cov = np.isfinite(extra[:, 0]).mean()
print(f"\ncoverage: {cov*100:.1f}% of windows")
Xn = np.hstack([X, np.nan_to_num(extra, nan=0.0)])
np.savez_compressed(Path(__file__).resolve().parent / "dataset_resp.npz",
                    X=Xn.astype(np.float32), y=y, night_ids=nid, timestamps=tss,
                    feature_names=np.array(names + NEW),
                    resp_valid=np.isfinite(extra[:, 0]))
print(f"wrote dataset_resp.npz: {Xn.shape[0]} x {Xn.shape[1]}")
