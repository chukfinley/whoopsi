"""Per-iteration cost of the real model, and how it scales with threads.

Random labels stop the booster almost immediately through early stopping, so
the fit is forced to run a fixed number of iterations to measure anything real.
"""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = sys.argv[1]
os.environ["OMP_WAIT_POLICY"] = sys.argv[2]
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
rng = np.random.default_rng(0)
X = rng.normal(size=(30000, 104)).astype(np.float32)
y = rng.integers(0, 4, 30000)
t0, c0 = time.time(), time.process_time()
HistGradientBoostingClassifier(max_iter=30, early_stopping=False,
                               random_state=0).fit(X, y)
w, c = time.time() - t0, time.process_time() - c0
print(f"threads={sys.argv[1]} wait={sys.argv[2]}  30 iters: wall={w:6.1f}s "
      f"cpu={c:7.1f}s  -> 300 iters x 5 folds ~ {w*10*5/60:.1f} min wall")
