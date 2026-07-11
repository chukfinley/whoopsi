"""Honest GroupKFold-by-night retrain + decode comparison.

Pipeline (mirrors regen_gates.py exactly, then decode_v2 config):
  base = 123 aug feats + 14 per-night z-scored (ZCOLS)  -> oof_v2 equivalent
  +new = base + selected NEW features (passed via --add)
For each variant:
  - GroupKFold(5) OOF: base4 (fit4) + awake-gate + rem-gate (fitgate)
  - decode with models/decode_v2.json config (frozen champion decode)
  - also a quick coord re-tune of decode on the +new OOF (honest: tune is OOF-level,
    mildly optimistic but applied identically to baseline for fair delta)
  - report per-class recall, overall, min-recall

Usage:
  python3 retrain_eval.py                 # baseline (reproduce v2) only
  python3 retrain_eval.py --add sp_vlf,cx_sampen,gy_hr_coupling,...
  python3 retrain_eval.py --add TOP8      # auto-pick top-8 by AUC from auc_res.npy
"""
import sys, json, argparse, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent))
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, confusion_matrix
import lightgbm as lgb

# import decode building blocks from production decode_v2 + search
sys.path.insert(0, str(ROOT))
from decode_v2 import (trans_ld, log_init_ld, build_pos_prior, decode_night)

ZCOLS = ["hr_std", "rr_std", "sdnn", "rmssd", "hr_range", "hr_delta", "gyro_std",
         "gyro_mean", "hr_max", "hr_mean", "rr_cv", "hr_masd_std", "breath_irreg",
         "hr_accel_var", "atonia_score"]
INT_TO_PHASE = {0: "awake", 1: "light", 2: "deep", 3: "rem"}


def load_base():
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    return (d["X"].astype(float), d["y"], d["night_ids"], d["timestamps"],
            list(d["feature_names"]))


def load_new():
    nf = np.load(HERE / "newfeat.npz", allow_pickle=True)
    return nf["Xnew"].astype(float), list(nf["names"]), nf["night_ids"], nf["timestamps"]


def align_new(nid, ts, Xn, nid2, ts2):
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(nid, ts))}
    out = np.zeros((len(nid), Xn.shape[1]))
    for j, (a, b) in enumerate(zip(nid2, ts2)):
        k = (int(a), int(b))
        if k in key:
            out[key[k]] = Xn[j]
    return out


def add_znight(X, night_ids, fn):
    cols = [c for c in ZCOLS if c in fn]
    extra = np.zeros((len(X), len(cols)))
    for j, c in enumerate(cols):
        v = X[:, fn.index(c)].astype(float)
        for nid in set(night_ids):
            m = night_ids == nid
            extra[m, j] = (v[m] - v[m].mean()) / (v[m].std() + 1e-6)
    return np.hstack([X, extra]), fn + [c + "_zn" for c in cols]


def fit4(Xtr, ytr):
    w = {0: 6.0, 1: 1.0, 2: 3.0, 3: 2.0}
    m = lgb.LGBMClassifier(n_estimators=600, num_leaves=48, max_depth=6,
        learning_rate=0.03, min_child_samples=15, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=0.2, random_state=42, n_jobs=4, verbose=-1)
    m.fit(Xtr, ytr, sample_weight=np.array([w[l] for l in ytr]))
    return m


def fitgate(Xtr, ytr, tgt, pw):
    yb = (ytr == tgt).astype(int)
    m = lgb.LGBMClassifier(n_estimators=600, num_leaves=40, max_depth=6,
        learning_rate=0.025, min_child_samples=18, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=0.3, random_state=42, n_jobs=4, verbose=-1)
    m.fit(Xtr, yb, sample_weight=np.where(yb == 1, pw, 1.0))
    return m


def gen_oof(Xz, y, night_ids):
    p4 = np.zeros((len(y), 4)); pa = np.zeros(len(y)); pr = np.zeros(len(y))
    t0 = time.time()
    for k, (tr, te) in enumerate(GroupKFold(5).split(Xz, y, night_ids)):
        p4[te] = fit4(Xz[tr], y[tr]).predict_proba(Xz[te])
        pa[te] = fitgate(Xz[tr], y[tr], 0, 12.0).predict_proba(Xz[te])[:, 1]
        pr[te] = fitgate(Xz[tr], y[tr], 3, 4.0).predict_proba(Xz[te])[:, 1]
        print(f"    fold {k+1}/5 [{time.time()-t0:.0f}s]", flush=True)
    return p4, pa, pr


def recalls(yt, yp):
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    r = np.array([cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0 for i in range(4)])
    return r, cm


def decode_all(y, nid, ts, frac, p4, pa, pr, cfg):
    pos_prior = build_pos_prior(y, frac)
    lt = trans_ld(y, nid, cfg["ld_self"]); li = log_init_ld(y)
    pred = np.zeros(len(y), int)
    for n in sorted(set(nid.tolist())):
        idx = np.where(nid == n)[0]
        order = idx[np.argsort(ts[idx])]
        pred[order] = decode_night(p4[order], pa[order], pr[order], frac[order],
                                   cfg, lt, li, pos_prior)
    return pred


# ── quick OOF decode re-tune (coord ascent, same objective as search.py) ──
CONT = {"tau_a": (0.30, 0.62, 0.02), "tau_r": (0.28, 0.58, 0.02),
        "gain_l": (0.8, 1.2, 0.05), "gain_d": (0.8, 1.2, 0.05)}
DISC = {"bridge_L": [0, 1, 2, 3], "rem_bridge_L": [0, 1, 2, 3],
        "deep_floor": [2, 3, 4, 5], "rem_floor": [2, 3, 4, 5]}


def obj_of(y, pred):
    r, _ = recalls(y, pred)
    mn = r.min(); acc = (y == pred).mean()
    return (mn + (0.5 * acc if mn >= 0.70 else 0.0)), mn, acc, r


def retune(y, nid, ts, frac, p4, pa, pr, cfg0, rounds=3):
    cfg = dict(cfg0)
    best = obj_of(y, decode_all(y, nid, ts, frac, p4, pa, pr, cfg))[0]
    for _ in range(rounds):
        improved = False
        for k, (lo, hi, st) in CONT.items():
            for v in np.arange(lo, hi + 1e-9, st):
                c2 = dict(cfg); c2[k] = float(v)
                o = obj_of(y, decode_all(y, nid, ts, frac, p4, pa, pr, c2))[0]
                if o > best + 1e-9:
                    best = o; cfg = c2; improved = True
        for k, vals in DISC.items():
            for v in vals:
                c2 = dict(cfg); c2[k] = v
                o = obj_of(y, decode_all(y, nid, ts, frac, p4, pa, pr, c2))[0]
                if o > best + 1e-9:
                    best = o; cfg = c2; improved = True
        if not improved:
            break
    return cfg


def report(tag, y, pred):
    r, cm = recalls(y, pred)
    acc = (y == pred).mean()
    print(f"\n=== {tag}  acc={acc*100:.2f}%  MIN={r.min()*100:.1f}% ===")
    print("  " + "  ".join(f"{INT_TO_PHASE[i]} {r[i]*100:.1f}%" for i in range(4)))
    return r, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", default="", help="comma list of new feats, or TOPk")
    args = ap.parse_args()

    X, y, nid, ts, fn = load_base()
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    frac = X[:, fn.index("fraction_of_night")]

    # baseline: reproduce oof_v2 path
    Xz, fnz = add_znight(X, nid, fn)
    cfg = json.load(open(ROOT / "models" / "decode_v2.json"))

    print("=== BASELINE (reproduce v2: 123 aug + 14 znight) ===", flush=True)
    bcache = HERE / "oof_baseline.npz"
    if bcache.exists():
        zb = np.load(bcache); p4b, pab, prb = zb["p4"], zb["pa"], zb["pr"]
        print("  loaded cached baseline OOF")
    else:
        p4b, pab, prb = gen_oof(Xz, y, nid)
        np.savez_compressed(bcache, p4=p4b, pa=pab, pr=prb)
    mL = (y == 0) | (y == 1); mR = (y == 3) | (y == 1)
    print(f"  gate AUC aw-vs-li={roc_auc_score((y[mL]==0).astype(int), pab[mL]):.3f} "
          f"rem-vs-li={roc_auc_score((y[mR]==3).astype(int), prb[mR]):.3f}")
    pred_b = decode_all(y, nid, ts, frac, p4b, pab, prb, cfg)
    rb, accb = report("BASELINE frozen-decode", y, pred_b)
    cfg_b = retune(y, nid, ts, frac, p4b, pab, prb, cfg)
    pred_bt = decode_all(y, nid, ts, frac, p4b, pab, prb, cfg_b)
    rbt, accbt = report("BASELINE re-tuned-decode", y, pred_bt)

    if not args.add:
        print("\n(no --add given; baseline only)")
        return

    # selected new feats
    Xn, names, nid2, ts2 = load_new()
    Xn_al = align_new(nid, ts, Xn, nid2, ts2)
    if args.add.startswith("TOP"):
        k = int(args.add[3:])
        res = np.load(HERE / "auc_res.npy", allow_pickle=True)
        # rank by max(aw,rem) auc
        scored = sorted(res, key=lambda r: -max(r[1] or 0, r[2] or 0))
        sel = [r[0] for r in scored[:k]]
    else:
        sel = [s.strip() for s in args.add.split(",") if s.strip()]
    sel_idx = [names.index(s) for s in sel if s in names]
    print(f"\n=== +NEW features: {sel} ===", flush=True)
    Xadd = Xn_al[:, sel_idx]
    Xz2 = np.hstack([Xz, Xadd])  # znight already appended to Xz; new feats raw
    p4n, pan, prn = gen_oof(Xz2, y, nid)
    print(f"  gate AUC aw-vs-li={roc_auc_score((y[mL]==0).astype(int), pan[mL]):.3f} "
          f"rem-vs-li={roc_auc_score((y[mR]==3).astype(int), prn[mR]):.3f}")
    pred_n = decode_all(y, nid, ts, frac, p4n, pan, prn, cfg)
    rn, accn = report("+NEW frozen-decode", y, pred_n)
    cfg_n = retune(y, nid, ts, frac, p4n, pan, prn, cfg)
    pred_nt = decode_all(y, nid, ts, frac, p4n, pan, prn, cfg_n)
    rnt, accnt = report("+NEW re-tuned-decode", y, pred_nt)

    print("\n================ SUMMARY ================")
    def line(tag, r, acc):
        print(f"{tag:28s} A{r[0]*100:5.1f} L{r[1]*100:5.1f} D{r[2]*100:5.1f} "
              f"R{r[3]*100:5.1f}  ovr{acc*100:5.1f}  min{r.min()*100:5.1f}")
    line("v2 baseline (frozen)", rb, accb)
    line("v2 baseline (re-tuned)", rbt, accbt)
    line("+new (frozen v2 decode)", rn, accn)
    line("+new (re-tuned)", rnt, accnt)
    print("\nDELTA (+new re-tuned vs baseline re-tuned):")
    d = (rnt - rbt) * 100
    print(f"  A{d[0]:+.1f} L{d[1]:+.1f} D{d[2]:+.1f} R{d[3]:+.1f}  "
          f"ovr{(accnt-accbt)*100:+.1f}  min{(rnt.min()-rbt.min())*100:+.1f}")

    out = dict(sel=sel,
               baseline=dict(frozen=dict(r=rb.tolist(), acc=float(accb)),
                             retuned=dict(r=rbt.tolist(), acc=float(accbt), cfg=cfg_b)),
               newfeat=dict(frozen=dict(r=rn.tolist(), acc=float(accn)),
                            retuned=dict(r=rnt.tolist(), acc=float(accnt), cfg=cfg_n)))
    json.dump(out, open(HERE / "result.json", "w"), indent=2, default=float)
    print(f"\nsaved -> {HERE/'result.json'}")


if __name__ == "__main__":
    main()
