import time, os
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import ctx_lib as C
d = C.data(); X = C.build(range(-8,9)); y = d.y
t0=time.time()
clf = HistGradientBoostingClassifier(max_iter=50, random_state=0)
clf.fit(X[:30000], y[:30000])
print(f"THREADS={os.environ.get('OMP_NUM_THREADS')} max_iter=50: {time.time()-t0:.1f}s", flush=True)
