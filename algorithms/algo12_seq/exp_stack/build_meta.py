"""Stacked generalization meta-learner over diverse OOF base predictors.

Base predictors (all verified OUT-OF-FOLD, aligned to dataset_aug row order):
  - oof_v2.npz   p4 (4-class proba), pa (awake-gate proba), pr (rem-gate proba)
                 -> GroupKFold(5), per-night z-scored feats, leakage-safe
  - algo5_pred.npy  hard 0..3, GroupKFold(5) HistGBT+Viterbi -> OOF
  - hybrid_pred.npy hard 0..3, deterministic function of algo5+oof_v2 gates -> OOF
  - sleepecg_3c.npy native 3-class (0 wake,1 rem,2 nrem), PRETRAINED external
                 model (wrn-gru-mesa) never fit on our data -> inherently OOF
  - oof_best_aug.npz p4 (alt 4-class base) -> GroupKFold(5) -> OOF

Meta-features per window = base probs/onehots + a few context features
(fraction_of_night, per-night-z HR/HRV, prev/next base-stage hints).

The meta-learner is trained ONLY on OOF base predictions via GroupKFold-by-night,
so its own output is a proper second-level OOF prediction (stacked generalization).
Saves meta_oof.npz: pmeta_lr (m,4), pmeta_lgb (m,4) + the fitted full-data models.
"""
import sys, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import lightgbm as lgb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INT = {0: "awake", 1: "light", 2: "deep", 3: "rem"}

# context feats to per-night z-score (subset of the strongest discriminators)
ZCTX = ["hr_mean", "hr_std", "sdnn", "rmssd", "rr_std", "gyro_std", "atonia_score"]


def onehot(lab, k):
    o = np.zeros((len(lab), k))
    valid = lab >= 0
    o[np.arange(len(lab))[valid], lab[valid].astype(int)] = 1.0
    return o


def znight(v, nid):
    out = np.zeros_like(v, dtype=float)
    for n in set(nid):
        m = nid == n
        s = v[m].std()
        out[m] = (v[m] - v[m].mean()) / (s + 1e-6)
    return out


def neighbor_hint(p4, nid, ts):
    """prev/next window argmax-stage one-hot (per night, time-sorted)."""
    m = len(p4)
    prev = np.full(m, -1, int); nxt = np.full(m, -1, int)
    arg = p4.argmax(1)
    for n in set(nid):
        idx = np.where(nid == n)[0]
        idx = idx[np.argsort(ts[idx])]
        a = arg[idx]
        pv = np.concatenate([[a[0]], a[:-1]])
        nx = np.concatenate([a[1:], [a[-1]]])
        prev[idx] = pv; nxt[idx] = nx
    return onehot(prev, 4), onehot(nxt, 4)


def build_meta_X(d, base):
    """Assemble meta-feature matrix from OOF base arrays + context."""
    X, y, nid, ts, fn = d["X"], d["y"], d["night_ids"], d["timestamps"], list(d["feature_names"])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    cols = []
    names = []
    # v2 base 4-class proba
    cols.append(base["p4"]); names += [f"v2_p4_{INT[i]}" for i in range(4)]
    # gates
    cols.append(base["pa"][:, None]); names += ["v2_pa"]
    cols.append(base["pr"][:, None]); names += ["v2_pr"]
    # alt base p4
    cols.append(base["p4b"]); names += [f"best_p4_{INT[i]}" for i in range(4)]
    # algo5 one-hot
    cols.append(onehot(base["a5"], 4)); names += [f"a5_{INT[i]}" for i in range(4)]
    # hybrid one-hot
    cols.append(onehot(base["hy"], 4)); names += [f"hy_{INT[i]}" for i in range(4)]
    # sleepecg one-hot. Saved values are discrete {1,2,3}; remap to 0-based
    # contiguous codes and one-hot whatever classes are present.
    se = base["se"].astype(int)
    uniq = sorted(set(se.tolist()))
    remap = {v: i for i, v in enumerate(uniq)}
    se0 = np.array([remap[v] for v in se])
    cols.append(onehot(se0, len(uniq))); names += [f"se_c{v}" for v in uniq]

    # context: fraction_of_night
    frac = X[:, fn.index("fraction_of_night")]
    cols.append(frac[:, None]); names += ["frac_night"]
    # per-night z context
    for c in ZCTX:
        if c in fn:
            cols.append(znight(X[:, fn.index(c)], nid)[:, None]); names += [c + "_zn"]
    # neighbor hints from v2 base
    ph, nh = neighbor_hint(base["p4"], nid, ts)
    cols.append(ph); names += [f"prev_{INT[i]}" for i in range(4)]
    cols.append(nh); names += [f"next_{INT[i]}" for i in range(4)]

    return np.hstack(cols), names, y, nid, ts, frac


def recalls(yt, yp):
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    return np.array([cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0 for i in range(4)])


def main():
    t0 = time.time()
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    z2 = np.load(ROOT / "oof_v2.npz")
    zb = np.load(ROOT / "oof_best_aug.npz")
    base = dict(
        p4=z2["p4"], pa=z2["pa"], pr=z2["pr"], p4b=zb["p4"],
        a5=np.load(ROOT / "algo5_pred.npy"),
        hy=np.load(ROOT / "hybrid_pred.npy"),
        se=np.load(ROOT / "sleepecg_3c.npy"),
    )
    Xm, names, y, nid, ts, frac = build_meta_X(d, base)
    print(f"meta-X {Xm.shape}  feats={len(names)}  [{time.time()-t0:.0f}s]", flush=True)

    # class weights — push minority stages (awake/deep/rem) like the cascade does
    W = {0: 6.0, 1: 1.0, 2: 3.0, 3: 2.0}
    sw = np.array([W[l] for l in y])

    pmeta_lr = np.zeros((len(y), 4))
    pmeta_lgb = np.zeros((len(y), 4))
    gkf = GroupKFold(5)
    for k, (tr, te) in enumerate(gkf.split(Xm, y, nid)):
        # ---- multinomial logistic ----
        sc = StandardScaler().fit(Xm[tr])
        lr = LogisticRegression(max_iter=2000, C=1.0, class_weight={0: 6, 1: 1, 2: 3, 3: 2})
        lr.fit(sc.transform(Xm[tr]), y[tr])
        pmeta_lr[te] = lr.predict_proba(sc.transform(Xm[te]))
        # ---- lightgbm ----
        gb = lgb.LGBMClassifier(n_estimators=400, num_leaves=24, max_depth=5,
            learning_rate=0.04, min_child_samples=30, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=0.5, random_state=42, n_jobs=4, verbose=-1)
        gb.fit(Xm[tr], y[tr], sample_weight=sw[tr])
        pmeta_lgb[te] = gb.predict_proba(Xm[te])
        print(f"  fold {k+1}/5 done [{time.time()-t0:.0f}s]", flush=True)

    # naive argmax recalls for a quick read
    for nm, P in [("LR", pmeta_lr), ("LGB", pmeta_lgb)]:
        r = recalls(y, P.argmax(1))
        print(f"{nm} argmax:  " + "  ".join(f"{INT[i]} {r[i]*100:.1f}%" for i in range(4)) +
              f"  | overall {(y==P.argmax(1)).mean()*100:.2f}%  min {r.min()*100:.1f}%", flush=True)

    np.savez_compressed(HERE / "meta_oof.npz", pmeta_lr=pmeta_lr, pmeta_lgb=pmeta_lgb)
    json.dump(names, open(HERE / "meta_feat_names.json", "w"))
    print("saved meta_oof.npz + meta_feat_names.json")

    # ---- fit full-data models for production + feature importances ----
    sc = StandardScaler().fit(Xm)
    lr = LogisticRegression(max_iter=2000, C=1.0, class_weight={0: 6, 1: 1, 2: 3, 3: 2})
    lr.fit(sc.transform(Xm), y)
    gb = lgb.LGBMClassifier(n_estimators=400, num_leaves=24, max_depth=5,
        learning_rate=0.04, min_child_samples=30, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=0.5, random_state=42, n_jobs=4, verbose=-1)
    gb.fit(Xm, y, sample_weight=sw)
    import joblib
    joblib.dump(dict(scaler=sc, lr=lr, gb=gb, names=names), HERE / "models" / "meta_models.joblib")

    # per-class LR coefficient importances (who it trusts per stage)
    imp = {}
    for ci in range(4):
        coef = lr.coef_[ci]
        order = np.argsort(-np.abs(coef))[:10]
        imp[INT[ci]] = [(names[j], round(float(coef[j]), 3)) for j in order]
    json.dump(imp, open(HERE / "lr_importances.json", "w"), indent=2)
    # LGB global importance
    gi = sorted(zip(names, gb.feature_importances_.tolist()), key=lambda x: -x[1])[:20]
    json.dump(gi, open(HERE / "lgb_importances.json", "w"), indent=2)
    print("LR per-class top features written; LGB importances written.")


if __name__ == "__main__":
    main()
