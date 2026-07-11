"""Rebuild the full algo12_seq training dataset from scratch, including every
night that now has BOTH sensor coverage and deep_dive ground truth.

Same recipe as algo12_seq/build_dataset.py:
  load_from_db -> build_training_data(df, overlap=True) -> save X,y,night_ids,...

Writes algo12_seq/exp_data/dataset_full.npz.
"""
import sys, time, collections
from pathlib import Path
import numpy as np

ALGO = Path(__file__).resolve().parent.parent          # algo12_seq/
ROOT = ALGO.parent                                      # algorithms/
sys.path.insert(0, str(ROOT))

from data.db_loader import load_from_db as load_sensor_db
from algo5_ml.features import build_training_data, FEATURE_NAMES

t0 = time.time()
print("loading sensor DB...", flush=True)
df = load_sensor_db()
print(f"  rows={len(df)}  [{time.time()-t0:.0f}s]", flush=True)

print("building windows (overlap=True)...", flush=True)
X, y, nid, dates, ts = build_training_data(df, overlap=True)
print(f"  X={X.shape}  nights={len(dates)}  [{time.time()-t0:.0f}s]", flush=True)
print("class dist:", collections.Counter(y.tolist()))
print("night date range:", min(dates), "->", max(dates))

out = ALGO / "exp_data" / "dataset_full.npz"
np.savez_compressed(
    out, X=X, y=y, night_ids=nid, timestamps=ts,
    dates=np.array(dates), feature_names=np.array(FEATURE_NAMES),
)
print("saved", out, f"[{time.time()-t0:.0f}s]")
