"""Timing probe: how long does ONE fold of the reference actually take?"""
import time, numpy as np
t0=time.time(); import ctx_lib as C; print(f"import {time.time()-t0:.1f}s", flush=True)
t0=time.time(); d=C.data(); print(f"data {time.time()-t0:.1f}s  n={len(d.y)}", flush=True)
t0=time.time(); X=C.build(range(-8,9)); print(f"build {time.time()-t0:.1f}s  shape={X.shape}", flush=True)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
tr,te=next(iter(GroupKFold(n_splits=5).split(X,d.y,d.night_ids)))
sw=np.ones(len(tr)); sw[d.y[tr]==0]=3.0
t0=time.time()
clf=HistGradientBoostingClassifier(max_iter=300,random_state=0)
clf.fit(X[tr],d.y[tr],sample_weight=sw)
print(f"ONE FOLD fit {time.time()-t0:.1f}s  n_iter={clf.n_iter_}", flush=True)
