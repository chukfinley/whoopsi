"""Awake-specialist detector -> honest OOF P(awake) -> cascade re-tune.

Pipeline (all GroupKFold-by-night, no leakage):
  1. Reproduce v2 OOF (base4 p4, awake-gate pa_v2, rem-gate pr) as anchor.
     -> compute awake-vs-rest AUC of pa_v2 (CURRENT specialist baseline).
  2. Train awake SPECIALIST (LightGBM, awake-vs-rest, class-weighted) on
     [137 v2 feats + awake_feats], honest OOF pa_sp.
     -> awake-vs-rest AUC of pa_sp.
  3. Feed pa_sp into the FROZEN decode_v2 cascade, then re-tune tau_a + bridges
     on OOF (matching the search's own OOF-threshold protocol) and report honest
     per-class recall vs v2.

We keep p4 and pr identical to v2 so the ONLY change is P(awake).

Outputs (exp_awake/):
  oof_awake.npz : p4, pa_v2, pa_sp, pr   (+ y, nid, ts, frac for repro)
  results.json  : AUCs, recalls, confusion, chosen cfg
"""
from __future__ import annotations
import sys, time, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SEQ = HERE.parent
sys.path.insert(0, str(SEQ))
sys.path.insert(0, str(SEQ.parent))

from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, confusion_matrix
import lightgbm as lgb

from regen_gates import fit4, fitgate  # noqa: E402
from awake_feats import load_base, build_awake_feats  # noqa: E402

INT = {0: "awake", 1: "light", 2: "deep", 3: "rem"}
NFOLD = 5
SEED = 42


def recalls(yt, yp):
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    r = np.array([cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0 for i in range(4)])
    return r, cm


def fit_awake_specialist(Xtr, ytr, pw):
    """Tuned awake-vs-rest LightGBM. Heavier than the v2 gate: more leaves,
    stronger class weight, more estimators to chase the rare awake class."""
    yb = (ytr == 0).astype(int)
    m = lgb.LGBMClassifier(
        n_estimators=800, num_leaves=56, max_depth=7,
        learning_rate=0.02, min_child_samples=12,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_lambda=0.5, reg_alpha=0.1, random_state=SEED, n_jobs=4, verbose=-1)
    m.fit(Xtr, yb, sample_weight=np.where(yb == 1, pw, 1.0))
    return m


def main():
    t0 = time.time()
    X, fn, Xz, fnz, y, nid, ts, R, rfn = load_base()
    A, anames = build_awake_feats(X, fn, nid, R, rfn)
    frac = X[:, fn.index("fraction_of_night")]
    Xsp = np.hstack([Xz, A])
    print(f"v2 base={Xz.shape[1]}  +awake feats={A.shape[1]}  -> {Xsp.shape[1]}", flush=True)
    print(f"awake feats: {anames}", flush=True)

    gkf = GroupKFold(NFOLD)
    folds = list(gkf.split(Xz, y, nid))

    p4 = np.zeros((len(y), 4))
    pa_v2 = np.zeros(len(y))
    pr = np.zeros(len(y))
    pa_sp = np.zeros(len(y))

    for k, (tr, te) in enumerate(folds):
        # v2 anchor (identical models/weights to regen_gates)
        p4[te] = fit4(Xz[tr], y[tr]).predict_proba(Xz[te])
        pa_v2[te] = fitgate(Xz[tr], y[tr], 0, 12.0).predict_proba(Xz[te])[:, 1]
        pr[te] = fitgate(Xz[tr], y[tr], 3, 4.0).predict_proba(Xz[te])[:, 1]
        # specialist on augmented features
        pa_sp[te] = fit_awake_specialist(Xsp[tr], y[tr], 12.0).predict_proba(Xsp[te])[:, 1]
        print(f"  fold {k+1}/{NFOLD} [{time.time()-t0:.0f}s]", flush=True)

    # ── awake-vs-rest AUC (all non-awake as negative) ──
    yb = (y == 0).astype(int)
    auc_v2 = roc_auc_score(yb, pa_v2)
    auc_sp = roc_auc_score(yb, pa_sp)
    # also awake-vs-light only (the hard pair)
    mL = (y == 0) | (y == 1)
    auc_v2_L = roc_auc_score((y[mL] == 0).astype(int), pa_v2[mL])
    auc_sp_L = roc_auc_score((y[mL] == 0).astype(int), pa_sp[mL])
    print(f"\nawake-vs-REST AUC  v2={auc_v2:.4f}  specialist={auc_sp:.4f}  d={auc_sp-auc_v2:+.4f}")
    print(f"awake-vs-LIGHT AUC v2={auc_v2_L:.4f}  specialist={auc_sp_L:.4f}  d={auc_sp_L-auc_v2_L:+.4f}")

    np.savez_compressed(HERE / "oof_awake.npz",
                        p4=p4, pa_v2=pa_v2, pa_sp=pa_sp, pr=pr,
                        y=y, nid=nid, ts=ts, frac=frac)
    json.dump(dict(auc_v2_rest=float(auc_v2), auc_sp_rest=float(auc_sp),
                   auc_v2_light=float(auc_v2_L), auc_sp_light=float(auc_sp_L),
                   awake_feats=anames),
              open(HERE / "auc.json", "w"), indent=2)
    print(f"saved oof_awake.npz  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
