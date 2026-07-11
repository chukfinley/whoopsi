"""Retrain base4 + awake-gate + rem-gate with true-RR HRV features added,
producing HONEST OOF (GroupKFold by night) p4/pa/pr per variant.

Reuses regen_gates.fit4/fitgate/add_znight/ZCOLS exactly (same model+weights as v2),
so the ONLY change vs the v2 OOF is the feature matrix (137 base feats + RR feats).

Row alignment: dataset_aug.npz and exp_rr/rr_feats.npz share identical ts+night_ids
ordering (verified equal), so RR rows are appended column-wise with no reindex needed.

Variants:
  base   : 137 feats only (sanity = should match oof_v2)
  rr_all : 137 + all 30 RR feats (15 raw + 15 znight)
  rr_top : 137 + curated top-AUC RR feats (raw + znight subset)
  rr_z   : 137 + all 15 znight RR feats only
"""
import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # algorithms/
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
SEQ = HERE.parent
sys.path.insert(0, str(SEQ))
from regen_gates import add_znight, fit4, fitgate, ZCOLS  # noqa: E402

# Curated top-AUC RR feats from the prior agent's separation analysis:
#  awake-vs-light: rr_n (znight) AUC .810, rr_sqrt_si AUC .726
#  rem:            rr_meanhr (znight) .724, rr_median (znight) .720
# Include their raw + znight forms plus a few classic HRV (rmssd/sdnn/pnn50).
TOP_RAW = ["rr_n", "rr_sqrt_si", "rr_meanhr", "rr_median", "rr_rmssd",
           "rr_sdnn", "rr_pnn50", "rr_baevsky_si"]
TOP_ZN = ["rr_n", "rr_meanhr", "rr_median", "rr_sqrt_si", "rr_rmssd", "rr_baevsky_si"]


def load_all():
    d = np.load(SEQ / "dataset_aug.npz", allow_pickle=True)
    X = np.nan_to_num(d["X"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    y, nid, ts = d["y"], d["night_ids"], d["timestamps"]
    fn = list(d["feature_names"])
    r = np.load(SEQ / "exp_rr" / "rr_feats.npz", allow_pickle=True)
    assert np.array_equal(ts, r["ts"]), "ts misaligned"
    assert np.array_equal(nid, r["night_ids"]), "night_ids misaligned"
    R = np.nan_to_num(r["R"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    Rz = np.nan_to_num(r["R_z"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    rfn = [str(s) for s in r["feat_names"]]
    # base 137 = 123 raw + 14 znight (same as regen_gates.main)
    Xz, fnz = add_znight(X, nid, fn)
    return Xz, fnz, y, nid, ts, R, Rz, rfn


def build_variant(Xz, fnz, R, Rz, rfn, variant):
    if variant == "base":
        return Xz, fnz
    cols, names = [], []
    if variant == "rr_all":
        cols = [R, Rz]
        names = rfn + [c + "_zn" for c in rfn]
    elif variant == "rr_z":
        cols = [Rz]
        names = [c + "_zn" for c in rfn]
    elif variant == "rr_top":
        ridx = [rfn.index(c) for c in TOP_RAW]
        zidx = [rfn.index(c) for c in TOP_ZN]
        cols = [R[:, ridx], Rz[:, zidx]]
        names = [rfn[i] for i in ridx] + [rfn[i] + "_zn" for i in zidx]
    Xadd = np.hstack(cols)
    return np.hstack([Xz, Xadd]), fnz + names


def run_variant(Xv, y, nid, label):
    import gc
    Xv = np.ascontiguousarray(Xv, dtype=np.float64)
    p4 = np.zeros((len(y), 4)); pa = np.zeros(len(y)); pr = np.zeros(len(y))
    t0 = time.time()
    for k, (tr, te) in enumerate(GroupKFold(5).split(Xv, y, nid)):
        Xtr, Xte = Xv[tr], Xv[te]
        m = fit4(Xtr, y[tr]); p4[te] = m.predict_proba(Xte); del m; gc.collect()
        m = fitgate(Xtr, y[tr], 0, 12.0); pa[te] = m.predict_proba(Xte)[:, 1]
        del m; gc.collect()
        m = fitgate(Xtr, y[tr], 3, 4.0); pr[te] = m.predict_proba(Xte)[:, 1]
        del m, Xtr, Xte; gc.collect()
    mL = (y == 0) | (y == 1); mR = (y == 3) | (y == 1)
    auc_a = roc_auc_score((y[mL] == 0).astype(int), pa[mL])
    auc_r = roc_auc_score((y[mR] == 3).astype(int), pr[mR])
    print(f"[{label}] X={Xv.shape} awakeAUC={auc_a:.3f} remAUC={auc_r:.3f} "
          f"[{time.time()-t0:.0f}s]", flush=True)
    return p4, pa, pr, auc_a, auc_r


def main():
    variants = sys.argv[1:] or ["base", "rr_z", "rr_top", "rr_all"]
    Xz, fnz, y, nid, ts, R, Rz, rfn = load_all()
    print(f"base feats={len(fnz)} N={len(y)} nights={len(set(nid))} "
          f"variants={variants}", flush=True)
    for variant in variants:
        Xv, names = build_variant(Xz, fnz, R, Rz, rfn, variant)
        p4, pa, pr, auc_a, auc_r = run_variant(Xv, y, nid, variant)
        np.savez_compressed(HERE / f"oof_{variant}.npz", p4=p4, pa=pa, pr=pr)
        summ = dict(n_feats=int(Xv.shape[1]), awake_auc=float(auc_a),
                    rem_auc=float(auc_r), n_rr=len(names) - len(fnz),
                    rr_feats=names[len(fnz):])
        json.dump(summ, open(HERE / f"auc_{variant}.json", "w"), indent=2)
        print(f"saved oof_{variant}.npz", flush=True)


if __name__ == "__main__":
    main()
