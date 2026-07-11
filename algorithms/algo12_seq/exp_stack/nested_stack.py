"""Honest nested-CV for the STACK, mirroring exp_decode/nested_cv.py exactly so
the comparison to v2 is apples-to-apples.

The meta-learner OOF (meta_oof.npz) is itself a second-level OOF prediction
(trained via GroupKFold on leakage-safe base OOF). The only remaining optimism
is tuning the decode thresholds on those meta-OOF windows. This script removes
that optimism the same way the v2 honest number was produced:

  outer 5-fold by night:
    - tune the cascade decode on TRAIN nights' meta-OOF
    - apply tuned cfg to HELD-OUT nights' meta-OOF
  -> pooled held-out per-class recall = honest stack operating point.

Run:  OMP_NUM_THREADS=4 python3 nested_stack.py <pmeta_lr|pmeta_lgb>
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp_decode"))
import search as s
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INT = s.INT_TO_PHASE


def make_P(pmeta, y, nid, ts, frac):
    night_order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                   for n in sorted(set(nid))]
    return dict(y=y, nid=nid, ts=ts, frac=frac,
                p4=pmeta, pa=pmeta[:, 0], pr=pmeta[:, 3],
                pos_prior=s.build_pos_prior(y, frac), li_ld=s.log_init_ld(y),
                night_order=night_order)


def subset_P(Pb, mask):
    nid = Pb["nid"][mask]; y = Pb["y"][mask]; ts = Pb["ts"][mask]
    frac = Pb["frac"][mask]; p4 = Pb["p4"][mask]; pa = Pb["pa"][mask]; pr = Pb["pr"][mask]
    night_order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                   for n in sorted(set(nid))]
    return dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr,
                pos_prior=s.build_pos_prior(y, frac), li_ld=s.log_init_ld(y),
                night_order=night_order)


def tune_on(Ptr, seed=0):
    best = s.random_search(Ptr, n=300, seed=seed)
    c1 = s.coord_ascent(Ptr, best[4], rounds=3)
    c2 = s.coord_ascent(Ptr, dict(s.DEFAULT), rounds=3)
    return c1 if s.evaluate(Ptr, c1)[0][0] >= s.evaluate(Ptr, c2)[0][0] else c2


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else "pmeta_lgb"
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    y, nid, ts, fn = d["y"], d["night_ids"], d["timestamps"], list(d["feature_names"])
    frac = np.nan_to_num(d["X"][:, fn.index("fraction_of_night")], nan=0.0)
    pmeta = np.load(HERE / "meta_oof.npz")[key]
    Pb = make_P(pmeta, y, nid, ts, frac)

    pred = np.full(len(y), -1, int)
    for k, (tr, te) in enumerate(GroupKFold(5).split(y, y, nid)):
        trm = np.zeros(len(y), bool); trm[tr] = True
        tem = np.zeros(len(y), bool); tem[te] = True
        cfg = tune_on(subset_P(Pb, trm), seed=k)
        Pte = s.prep(subset_P(Pb, tem), cfg["ld_self"])
        yp = s.decode(Pte, cfg)
        pred[te] = yp
        r, _ = s.recalls(Pte["y"], yp)
        print(f"fold {k}: held-out min={r.min()*100:.1f} acc={(Pte['y']==yp).mean()*100:.2f} "
              f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f}", flush=True)

    r, cm = s.recalls(y, pred)
    acc = (y == pred).mean()
    print(f"\n=== NESTED-CV STACK ({key})  acc={acc*100:.2f}%  MIN={r.min()*100:.1f}% ===")
    print("  " + "  ".join(f"{INT[i]} {r[i]*100:.1f}%" for i in range(4)))
    json.dump(dict(key=key, overall_acc=float(acc), min_recall=float(r.min()),
                   recall={INT[i]: float(r[i]) for i in range(4)}),
              open(HERE / f"nested_stack_{key}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
