"""Sweep learners for the 4-class base model. Honest GroupKFold OOF.
Metric: macro-AUC (one-vs-rest mean) + per-class AUC, since the cascade consumes
the light/deep posterior columns (p4[:,1:3]) mainly. We track macro-AUC and the
light-vs-deep separation AUC (the column pair the decode actually uses).

Run: OMP_NUM_THREADS=4 python3 sweep_base4.py
"""
import time, json
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import common as C

HERE = C.HERE
W = {0: 6.0, 1: 1.0, 2: 3.0, 3: 2.0}   # v2 class weights


def lgbm4(**kw):
    p = dict(n_estimators=600, num_leaves=48, max_depth=6, learning_rate=0.03,
             min_child_samples=15, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, reg_lambda=0.2, random_state=42, n_jobs=4,
             verbose=-1)
    p.update(kw)
    def fit(X, y):
        m = lgb.LGBMClassifier(**p)
        m.fit(X, y, sample_weight=np.array([W[l] for l in y]))
        return m
    return fit


def xgb4(**kw):
    p = dict(n_estimators=600, max_depth=6, learning_rate=0.03,
             min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
             reg_lambda=1.0, tree_method="hist", n_jobs=4, random_state=42,
             eval_metric="mlogloss")
    p.update(kw)
    def fit(X, y):
        m = xgb.XGBClassifier(**p)
        m.fit(X, y, sample_weight=np.array([W[l] for l in y]))
        return m
    return fit


def hgbt4(**kw):
    p = dict(max_iter=600, learning_rate=0.03, max_leaf_nodes=48,
             min_samples_leaf=15, l2_regularization=0.2, random_state=42)
    p.update(kw)
    def fit(X, y):
        m = HistGradientBoostingClassifier(**p)
        m.fit(X, y, sample_weight=np.array([W[l] for l in y]))
        return m
    return fit


def candidates():
    c = {}
    for nl in (31, 48, 63):
        for lr in (0.02, 0.03):
            for mcs in (15, 30):
                c[f"lgbm_nl{nl}_lr{lr}_mcs{mcs}"] = lgbm4(
                    num_leaves=nl, learning_rate=lr, min_child_samples=mcs,
                    n_estimators=800)
    c["lgbm_deep_reg"] = lgbm4(num_leaves=63, max_depth=8, learning_rate=0.02,
                               min_child_samples=30, reg_lambda=0.5, reg_alpha=0.2,
                               n_estimators=900)
    for md in (5, 6, 8):
        c[f"xgb_md{md}"] = xgb4(max_depth=md, n_estimators=800, learning_rate=0.025)
    c["xgb_reg"] = xgb4(max_depth=6, learning_rate=0.02, reg_lambda=2.0,
                        reg_alpha=0.5, min_child_weight=10, n_estimators=900)
    c["hgbt"] = hgbt4()
    c["hgbt_deep"] = hgbt4(max_leaf_nodes=63, min_samples_leaf=30,
                           l2_regularization=0.5)
    return c


def macro_auc(y, p4):
    aucs = [roc_auc_score((y == k).astype(int), p4[:, k]) for k in range(4)]
    # light-vs-deep separation (the cascade's main consumer)
    mLD = (y == 1) | (y == 2)
    sub = p4[mLD][:, 1:3]
    sub = sub / np.maximum(sub.sum(1, keepdims=True), 1e-10)
    ld = roc_auc_score((y[mLD] == 2).astype(int), sub[:, 1])
    return aucs, float(np.mean(aucs)), float(ld)


def main():
    X, y, nid, ts, fn = C.load()
    Xz, fnz = C.add_znight(X, nid, fn)
    folds = C.make_folds(y, nid, 5)
    print(f"=== BASE4  X={Xz.shape} ===", flush=True)

    cands = candidates()
    results = {}
    oof_cache = {}
    t0 = time.time()
    for name, fit in cands.items():
        p4 = C.oof_base4(Xz, y, nid, folds, fit)
        aucs, mac, ld = macro_auc(y, p4)
        results[name] = dict(macro=mac, ld=ld,
                             per=[float(a) for a in aucs])
        oof_cache[name] = p4
        print(f"  {name:24s} macroAUC={mac:.4f} LightDeep={ld:.4f}  "
              f"[A{aucs[0]:.3f} L{aucs[1]:.3f} D{aucs[2]:.3f} R{aucs[3]:.3f}] "
              f"[{time.time()-t0:.0f}s]", flush=True)

    rank = sorted(results.items(), key=lambda kv: kv[1]["macro"] + kv[1]["ld"],
                  reverse=True)
    print("\n  TOP 5 by (macro+LightDeep):")
    for name, r in rank[:5]:
        print(f"    {name:24s} macro={r['macro']:.4f} ld={r['ld']:.4f}")

    np.savez_compressed(HERE / "base4_oof.npz",
                        **{k: v.astype(np.float32) for k, v in oof_cache.items()})
    json.dump(results, open(HERE / "base4_results.json", "w"), indent=2)
    print("\n  saved base4_oof.npz + results.json", flush=True)


if __name__ == "__main__":
    main()
