"""Sweep learners for the awake and rem gates. Maximize honest GroupKFold OOF
AUC (one-vs-rest AND vs-light). Caches OOF probabilities for every candidate so
we can later build soft-vote/stacked ensembles without refitting.

Run: OMP_NUM_THREADS=4 python3 sweep_gates.py [awake|rem]
"""
import sys, time, json
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
import common as C

HERE = C.HERE


# ── learner factories: each returns fit_fn(X, yb) for a binary gate ──
def lgbm_gate(pw, **kw):
    p = dict(n_estimators=600, num_leaves=40, max_depth=6, learning_rate=0.025,
             min_child_samples=18, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, reg_lambda=0.3, random_state=42, n_jobs=4,
             verbose=-1)
    p.update(kw)
    def fit(X, yb):
        m = lgb.LGBMClassifier(**p)
        m.fit(X, yb, sample_weight=np.where(yb == 1, pw, 1.0))
        return m
    return fit


def xgb_gate(pw, **kw):
    p = dict(n_estimators=600, max_depth=6, learning_rate=0.03,
             min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
             reg_lambda=1.0, reg_alpha=0.0, tree_method="hist", n_jobs=4,
             random_state=42, eval_metric="logloss")
    p.update(kw)
    def fit(X, yb):
        m = xgb.XGBClassifier(**p, scale_pos_weight=pw)
        m.fit(X, yb)
        return m
    return fit


def hgbt_gate(pw, **kw):
    p = dict(max_iter=600, learning_rate=0.03, max_leaf_nodes=40,
             min_samples_leaf=18, l2_regularization=0.3, random_state=42)
    p.update(kw)
    def fit(X, yb):
        m = HistGradientBoostingClassifier(**p)
        m.fit(X, yb, sample_weight=np.where(yb == 1, pw, 1.0))
        return m
    return fit


def candidates(tgt):
    pw = 12.0 if tgt == 0 else 4.0          # gate positive weight from v2
    cands = {}
    # LightGBM grid (around the v2 gate config)
    for nl in (31, 40, 63):
        for lr in (0.02, 0.03):
            for mcs in (15, 25, 40):
                cands[f"lgbm_nl{nl}_lr{lr}_mcs{mcs}"] = lgbm_gate(
                    pw, num_leaves=nl, learning_rate=lr, min_child_samples=mcs,
                    n_estimators=800)
    # deeper / more-regularized LightGBM
    cands["lgbm_deep"] = lgbm_gate(pw, num_leaves=63, max_depth=8,
                                   learning_rate=0.02, min_child_samples=30,
                                   reg_lambda=0.5, reg_alpha=0.2, n_estimators=900)
    cands["lgbm_wide_reg"] = lgbm_gate(pw, num_leaves=96, max_depth=-1,
                                       learning_rate=0.02, min_child_samples=40,
                                       reg_lambda=1.0, colsample_bytree=0.6,
                                       n_estimators=900)
    # XGBoost
    for md in (5, 6, 8):
        cands[f"xgb_md{md}"] = xgb_gate(pw, max_depth=md, n_estimators=800,
                                        learning_rate=0.025)
    cands["xgb_reg"] = xgb_gate(pw, max_depth=6, learning_rate=0.02,
                                reg_lambda=2.0, reg_alpha=0.5, min_child_weight=10,
                                n_estimators=900)
    # HistGBT
    cands["hgbt"] = hgbt_gate(pw)
    cands["hgbt_deep"] = hgbt_gate(pw, max_leaf_nodes=63, min_samples_leaf=30,
                                   l2_regularization=0.5)
    return cands


def main():
    tgt_name = sys.argv[1] if len(sys.argv) > 1 else "awake"
    tgt = 0 if tgt_name == "awake" else 3
    X, y, nid, ts, fn = C.load()
    Xz, fnz = C.add_znight(X, nid, fn)
    folds = C.make_folds(y, nid, 5)
    print(f"=== GATE {tgt_name} (tgt={tgt})  X={Xz.shape} ===", flush=True)

    cands = candidates(tgt)
    results = {}
    oof_cache = {}
    t0 = time.time()
    for name, fit in cands.items():
        p = C.oof_gate(Xz, y, nid, folds, tgt, fit)
        ovr, vl = C.gate_aucs(y, p, tgt)
        results[name] = dict(ovr=float(ovr), vslight=float(vl))
        oof_cache[name] = p
        print(f"  {name:24s} ovr={ovr:.4f} vsLight={vl:.4f}  [{time.time()-t0:.0f}s]",
              flush=True)

    # rank by sum of the two AUCs (cascade uses ovr separation primarily, but
    # vs-light matters for the light/rem and light/awake boundary)
    rank = sorted(results.items(), key=lambda kv: kv[1]["ovr"] + kv[1]["vslight"],
                  reverse=True)
    print("\n  TOP 5 by (ovr+vsLight):")
    for name, r in rank[:5]:
        print(f"    {name:24s} ovr={r['ovr']:.4f} vsLight={r['vslight']:.4f}")

    np.savez_compressed(HERE / f"gate_{tgt_name}_oof.npz",
                        **{k: v for k, v in oof_cache.items()})
    json.dump(results, open(HERE / f"gate_{tgt_name}_results.json", "w"), indent=2)
    print(f"\n  saved gate_{tgt_name}_oof.npz + results.json", flush=True)


if __name__ == "__main__":
    main()
