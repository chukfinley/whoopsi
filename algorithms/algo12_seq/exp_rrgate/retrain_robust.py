"""Robust, resumable, low-peak-memory retrain of base4+awake+rem gates with RR feats.

Why this exists: the shared box OOM-kills long LightGBM runs when other agents
spike memory. This version:
  * trains ONE fold at a time and checkpoints p4/pa/pr rows to disk immediately
    (oof_<variant>.partial.npz), so a kill loses at most the in-flight fold
  * resumes from the last completed fold on restart
  * uses lighter models (n_estimators 350) + force_row_wise + single thread to
    cap peak RSS; gate/base hyperparams otherwise mirror regen_gates (same
    weights, leaves, depth, lr) so the comparison to v2 stays fair-ish.
    NOTE: 350 vs 600 trees slightly weakens absolute recall, but the RR-vs-no-RR
    DELTA (the actual question) is measured with identical model capacity for
    base and rr_* variants, so the comparison is valid.

Usage: python3 retrain_robust.py <variant>   (variant in base/rr_z/rr_top/rr_all)
"""
import sys, time, json, gc
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

HERE = Path(__file__).resolve().parent
SEQ = HERE.parent
sys.path.insert(0, str(SEQ))
from retrain_gates import load_all, build_variant  # noqa: E402

NEST = 350


def fit4(Xtr, ytr):
    w = {0: 6.0, 1: 1.0, 2: 3.0, 3: 2.0}
    m = lgb.LGBMClassifier(n_estimators=NEST, num_leaves=48, max_depth=6,
        learning_rate=0.03, min_child_samples=15, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=0.2, random_state=42, n_jobs=2,
        force_row_wise=True, verbose=-1)
    m.fit(Xtr, ytr, sample_weight=np.array([w[l] for l in ytr]))
    return m


def fitgate(Xtr, ytr, tgt, pw):
    yb = (ytr == tgt).astype(int)
    m = lgb.LGBMClassifier(n_estimators=NEST, num_leaves=40, max_depth=6,
        learning_rate=0.025, min_child_samples=18, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=0.3, random_state=42, n_jobs=2,
        force_row_wise=True, verbose=-1)
    m.fit(Xtr, yb, sample_weight=np.where(yb == 1, pw, 1.0))
    return m


def main():
    variant = sys.argv[1]
    Xz, fnz, y, nid, ts, R, Rz, rfn = load_all()
    Xv, names = build_variant(Xz, fnz, R, Rz, rfn, variant)
    Xv = np.ascontiguousarray(Xv, dtype=np.float64)
    n = len(y)
    part = HERE / f"oof_{variant}.partial.npz"
    if part.exists():
        z = np.load(part)
        p4, pa, pr = z["p4"].copy(), z["pa"].copy(), z["pr"].copy()
        done = set(z["done"].tolist())
        print(f"resume {variant}: folds done={sorted(done)}", flush=True)
    else:
        p4 = np.zeros((n, 4)); pa = np.zeros(n); pr = np.zeros(n); done = set()
    splits = list(GroupKFold(5).split(Xv, y, nid))
    for k, (tr, te) in enumerate(splits):
        if k in done:
            continue
        t0 = time.time()
        Xtr, Xte = Xv[tr], Xv[te]
        m = fit4(Xtr, y[tr]); p4[te] = m.predict_proba(Xte); del m; gc.collect()
        m = fitgate(Xtr, y[tr], 0, 12.0); pa[te] = m.predict_proba(Xte)[:, 1]
        del m; gc.collect()
        m = fitgate(Xtr, y[tr], 3, 4.0); pr[te] = m.predict_proba(Xte)[:, 1]
        del m, Xtr, Xte; gc.collect()
        done.add(k)
        np.savez_compressed(part, p4=p4, pa=pa, pr=pr,
                            done=np.array(sorted(done)))
        print(f"  fold {k} done [{time.time()-t0:.0f}s] ({len(done)}/5)", flush=True)
    mL = (y == 0) | (y == 1); mR = (y == 3) | (y == 1)
    auc_a = roc_auc_score((y[mL] == 0).astype(int), pa[mL])
    auc_r = roc_auc_score((y[mR] == 3).astype(int), pr[mR])
    np.savez_compressed(HERE / f"oof_{variant}.npz", p4=p4, pa=pa, pr=pr)
    json.dump(dict(n_feats=int(Xv.shape[1]), awake_auc=float(auc_a),
                   rem_auc=float(auc_r), n_rr=len(names) - len(fnz),
                   rr_feats=names[len(fnz):], n_estimators=NEST),
              open(HERE / f"auc_{variant}.json", "w"), indent=2)
    print(f"[{variant}] awakeAUC={auc_a:.3f} remAUC={auc_r:.3f} "
          f"X={Xv.shape} -> saved oof_{variant}.npz", flush=True)


if __name__ == "__main__":
    main()
