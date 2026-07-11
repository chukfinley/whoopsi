"""Consolidated lean sweep for base4 + awake gate + rem gate, in ONE process.
Machine is heavily oversubscribed (load avg ~56 on 12 cores from sibling agents),
so we use modest tree counts, n_jobs=2, max_bin=63, and a small focused candidate
set. All honest 5-fold GroupKFold-by-night OOF. Caches every candidate's OOF.

Run: OMP_NUM_THREADS=2 python3 sweep_all.py
"""
import time, json
import numpy as np
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import common as C

HERE = C.HERE
NJ = 2
W = {0: 6.0, 1: 1.0, 2: 3.0, 3: 2.0}


# ---------- gate learners ----------
def lgbm_gate(pw, **kw):
    p = dict(n_estimators=500, num_leaves=40, max_depth=6, learning_rate=0.03,
             min_child_samples=20, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, reg_lambda=0.3, random_state=42, n_jobs=NJ,
             verbose=-1, max_bin=63, force_row_wise=True)
    p.update(kw)
    def fit(X, yb):
        m = lgb.LGBMClassifier(**p)
        m.fit(X, yb, sample_weight=np.where(yb == 1, pw, 1.0))
        return m
    return fit


def hgbt_gate(pw, **kw):
    p = dict(max_iter=400, learning_rate=0.04, max_leaf_nodes=40,
             min_samples_leaf=20, l2_regularization=0.3, max_bins=128,
             early_stopping=False, random_state=42)
    p.update(kw)
    def fit(X, yb):
        m = HistGradientBoostingClassifier(**p)
        m.fit(X, yb, sample_weight=np.where(yb == 1, pw, 1.0))
        return m
    return fit


def gate_candidates(tgt):
    pw = 12.0 if tgt == 0 else 4.0
    return {
        "lgbm_base": lgbm_gate(pw),                                   # ~ v2 gate
        "lgbm_wide": lgbm_gate(pw, num_leaves=63, min_child_samples=30,
                               reg_lambda=0.6, colsample_bytree=0.7),
        "lgbm_lowlr": lgbm_gate(pw, n_estimators=700, learning_rate=0.02,
                                num_leaves=48),
        "lgbm_deep": lgbm_gate(pw, num_leaves=31, max_depth=8,
                               min_child_samples=15, reg_lambda=0.5),
        "hgbt": hgbt_gate(pw),
        "hgbt_deep": hgbt_gate(pw, max_leaf_nodes=63, min_samples_leaf=30,
                               l2_regularization=0.6),
    }


# ---------- base4 learners ----------
def lgbm4(**kw):
    p = dict(n_estimators=500, num_leaves=48, max_depth=6, learning_rate=0.03,
             min_child_samples=15, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, reg_lambda=0.2, random_state=42, n_jobs=NJ,
             verbose=-1, max_bin=63, force_row_wise=True)
    p.update(kw)
    def fit(X, y):
        m = lgb.LGBMClassifier(**p)
        m.fit(X, y, sample_weight=np.array([W[l] for l in y]))
        return m
    return fit


def hgbt4(**kw):
    p = dict(max_iter=400, learning_rate=0.04, max_leaf_nodes=48,
             min_samples_leaf=15, l2_regularization=0.2, max_bins=128,
             early_stopping=False, random_state=42)
    p.update(kw)
    def fit(X, y):
        m = HistGradientBoostingClassifier(**p)
        m.fit(X, y, sample_weight=np.array([W[l] for l in y]))
        return m
    return fit


def base4_candidates():
    return {
        "lgbm_base": lgbm4(),
        "lgbm_wide": lgbm4(num_leaves=63, min_child_samples=30, reg_lambda=0.5),
        "lgbm_lowlr": lgbm4(n_estimators=700, learning_rate=0.02),
        "hgbt": hgbt4(),
        "hgbt_deep": hgbt4(max_leaf_nodes=63, min_samples_leaf=30,
                           l2_regularization=0.5),
    }


def gate_aucs(y, p, tgt):
    ovr = roc_auc_score((y == tgt).astype(int), p)
    mL = (y == tgt) | (y == 1)
    vl = roc_auc_score((y[mL] == tgt).astype(int), p[mL])
    return float(ovr), float(vl)


def macro_auc(y, p4):
    aucs = [roc_auc_score((y == k).astype(int), p4[:, k]) for k in range(4)]
    mLD = (y == 1) | (y == 2)
    sub = p4[mLD][:, 1:3]
    sub = sub / np.maximum(sub.sum(1, keepdims=True), 1e-10)
    ld = roc_auc_score((y[mLD] == 2).astype(int), sub[:, 1])
    return [float(a) for a in aucs], float(np.mean(aucs)), float(ld)


def run_gate(Xz, y, nid, folds, tgt, name_tag):
    cands = gate_candidates(tgt)
    res, oof = {}, {}
    t0 = time.time()
    for name, fit in cands.items():
        p = np.zeros(len(y))
        for tr, te in folds:
            yb = (y[tr] == tgt).astype(int)
            m = fit(Xz[tr], yb)
            p[te] = m.predict_proba(Xz[te])[:, 1]
        ovr, vl = gate_aucs(y, p, tgt)
        res[name] = dict(ovr=ovr, vslight=vl)
        oof[name] = p
        print(f"  [{name_tag}] {name:12s} ovr={ovr:.4f} vsLight={vl:.4f} "
              f"[{time.time()-t0:.0f}s]", flush=True)
    np.savez_compressed(HERE / f"gate_{name_tag}_oof.npz",
                        **{k: v.astype(np.float32) for k, v in oof.items()})
    json.dump(res, open(HERE / f"gate_{name_tag}_results.json", "w"), indent=2)
    return res


def run_base4(Xz, y, nid, folds):
    cands = base4_candidates()
    res, oof = {}, {}
    t0 = time.time()
    for name, fit in cands.items():
        p4 = np.zeros((len(y), 4))
        for tr, te in folds:
            m = fit(Xz[tr], y[tr])
            p4[te] = m.predict_proba(Xz[te])
        aucs, mac, ld = macro_auc(y, p4)
        res[name] = dict(macro=mac, ld=ld, per=aucs)
        oof[name] = p4
        print(f"  [base4] {name:12s} macro={mac:.4f} LD={ld:.4f} "
              f"[A{aucs[0]:.3f} L{aucs[1]:.3f} D{aucs[2]:.3f} R{aucs[3]:.3f}] "
              f"[{time.time()-t0:.0f}s]", flush=True)
    np.savez_compressed(HERE / "base4_oof.npz",
                        **{k: v.astype(np.float32) for k, v in oof.items()})
    json.dump(res, open(HERE / "base4_results.json", "w"), indent=2)
    return res


def main():
    t0 = time.time()
    X, y, nid, ts, fn = C.load()
    Xz, fnz = C.add_znight(X, nid, fn)
    Xz = np.ascontiguousarray(Xz, dtype=np.float32)
    folds = C.make_folds(y, nid, 5)
    print(f"loaded X={Xz.shape} [{time.time()-t0:.0f}s]", flush=True)

    print("--- AWAKE GATE ---", flush=True)
    run_gate(Xz, y, nid, folds, 0, "awake")
    print("--- REM GATE ---", flush=True)
    run_gate(Xz, y, nid, folds, 3, "rem")
    print("--- BASE4 ---", flush=True)
    run_base4(Xz, y, nid, folds)
    print(f"DONE [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
