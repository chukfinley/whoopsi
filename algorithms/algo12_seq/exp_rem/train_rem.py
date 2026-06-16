"""Train the REM specialist gate (rem-vs-rest), honest GroupKFold-by-night OOF.

Produces:
  oof_rem.npz : pr_spec (raw OOF), pr_spec_sm (night-smoothed OOF), y, nid, ts, frac
Reports rem-vs-rest and rem-vs-light AUC vs the current v2 gate (oof_v2.npz pr).

Two specialist variants compared:
  (a) binary LightGBM rem-vs-rest on base+znight+REM-temporal feats
  (b) (a) followed by causal night-EWMA smoothing of P(rem) (sequence-aware)
"""
import sys, time, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from rem_features import load_raw, build_rem_features


def fit_rem(Xtr, ytr, pw=4.0):
    yb = (ytr == 3).astype(int)
    m = lgb.LGBMClassifier(
        n_estimators=700, num_leaves=48, max_depth=7, learning_rate=0.025,
        min_child_samples=20, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=0.3, random_state=42, n_jobs=4,
        verbose=-1)
    m.fit(Xtr, yb, sample_weight=np.where(yb == 1, pw, 1.0))
    return m


def smooth_night(p, nid, ts, alpha=0.5):
    """Causal symmetric (centered) EWMA-style smoothing per night."""
    out = p.copy()
    for n in sorted(set(nid.tolist())):
        idx = np.where(nid == n)[0]
        idx = idx[np.argsort(ts[idx])]
        v = p[idx]
        # centered 3-window blend then forward EWMA (sequence-aware)
        sm = v.copy()
        for i in range(len(v)):
            lo, hi = max(0, i - 1), min(len(v), i + 2)
            sm[i] = v[lo:hi].mean()
        ew = np.empty_like(sm)
        acc = sm[0]
        for i in range(len(sm)):
            acc = alpha * sm[i] + (1 - alpha) * acc
            ew[i] = acc
        # blend forward+backward for symmetry
        ewb = np.empty_like(sm)
        acc = sm[-1]
        for i in range(len(sm) - 1, -1, -1):
            acc = alpha * sm[i] + (1 - alpha) * acc
            ewb[i] = acc
        out[idx] = 0.5 * (ew + ewb)
    return out


def main():
    t0 = time.time()
    X, y, nid, ts, fn = load_raw()
    Xr, names, nb, nz, nrem = build_rem_features(X, y, nid, ts, fn)
    print(f"feats: base={nb} znight={nz} rem={nrem} total={Xr.shape[1]} "
          f"[{time.time()-t0:.0f}s]", flush=True)

    pr_spec = np.zeros(len(y))
    imp = np.zeros(Xr.shape[1])
    for k, (tr, te) in enumerate(GroupKFold(5).split(Xr, y, nid)):
        m = fit_rem(Xr[tr], y[tr])
        pr_spec[te] = m.predict_proba(Xr[te])[:, 1]
        imp += m.booster_.feature_importance(importance_type="gain")
        print(f"  fold {k+1}/5 [{time.time()-t0:.0f}s]", flush=True)

    pr_sm = smooth_night(pr_spec, nid, ts, alpha=0.5)

    # AUCs
    cur = np.load(ROOT / "oof_v2.npz")["pr"]
    mR = (y == 3) | (y == 1)
    def auc_rest(p): return roc_auc_score((y == 3).astype(int), p)
    def auc_light(p): return roc_auc_score((y[mR] == 3).astype(int), p[mR])
    print("\n=== rem-vs-rest AUC ===")
    print(f"  current v2 gate : {auc_rest(cur):.4f}")
    print(f"  specialist raw  : {auc_rest(pr_spec):.4f}")
    print(f"  specialist smooth: {auc_rest(pr_sm):.4f}")
    print("=== rem-vs-light AUC ===")
    print(f"  current v2 gate : {auc_light(cur):.4f}")
    print(f"  specialist raw  : {auc_light(pr_spec):.4f}")
    print(f"  specialist smooth: {auc_light(pr_sm):.4f}")

    # top features
    order = np.argsort(imp)[::-1][:25]
    print("\n=== top-25 gain features (rem specialist) ===")
    for i in order:
        tag = "REM*" if names[i].startswith("rem_") else ("ZN" if names[i].endswith("_zn") else "")
        print(f"  {names[i]:28s} {imp[i]:10.0f}  {tag}")

    frac = X[:, fn.index("fraction_of_night")]
    np.savez_compressed(HERE / "oof_rem.npz", pr_spec=pr_spec, pr_spec_sm=pr_sm,
                        y=y, nid=nid, ts=ts, frac=frac)
    json.dump({n: float(v) for n, v in zip(names, imp)},
              open(HERE / "rem_importance.json", "w"), indent=2)
    print(f"\nsaved oof_rem.npz [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
