"""Nested-CV honesty check for the decode threshold tuning.

The base-model OOF (oof_v2.npz) is already leakage-safe. But we then TUNE the
decode hyperparameters on those same OOF windows, which is mildly optimistic.
This script quantifies that optimism:

  outer 5-fold by night:
    - tune decode config (coordinate ascent from anchor + a small random seed
      set) on the TRAIN nights' OOF windows
    - apply the tuned config to the HELD-OUT nights, accumulate predictions
  -> pooled held-out per-class recall + overall = the honest operating point.

Compare against the full-OOF-tuned config (best_decode.json) to read the gap.

Run:  OMP_NUM_THREADS=4 python3 nested_cv.py
"""
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
import search as s

HERE = Path(__file__).resolve().parent


def subset_P(Pbase, mask):
    """Build a P over the subset of nights selected by boolean window-mask."""
    nid = Pbase["nid"][mask]
    y = Pbase["y"][mask]
    ts = Pbase["ts"][mask]
    frac = Pbase["frac"][mask]
    p4 = Pbase["p4"][mask]
    pa = Pbase["pa"][mask]
    pr = Pbase["pr"][mask]
    night_order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                   for n in sorted(set(nid))]
    return dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr,
                pos_prior=s.build_pos_prior(y, frac), li_ld=s.log_init_ld(y),
                night_order=night_order)


def tune_on(Ptrain, n_rand=400, seed=0):
    # quick random + coord ascent from anchor on the training subset
    best = s.random_search(Ptrain, n=n_rand, seed=seed)
    cfg = best[4]
    cfg = s.coord_ascent(Ptrain, cfg, rounds=3)
    # also from anchor
    cfg2 = s.coord_ascent(Ptrain, dict(s.DEFAULT), rounds=3)
    o1 = s.evaluate(Ptrain, cfg)[0][0]
    o2 = s.evaluate(Ptrain, cfg2)[0][0]
    return cfg if o1 >= o2 else cfg2


def main():
    y, nid, ts, frac, p4, pa, pr = s.load("oof_v2.npz")
    night_order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                   for n in sorted(set(nid))]
    Pbase = dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr,
                 pos_prior=s.build_pos_prior(y, frac), li_ld=s.log_init_ld(y),
                 night_order=night_order)

    pred = np.full(len(y), -1, int)
    gkf = GroupKFold(n_splits=5)
    for k, (tr, te) in enumerate(gkf.split(y, y, nid)):
        trm = np.zeros(len(y), bool); trm[tr] = True
        tem = np.zeros(len(y), bool); tem[te] = True
        Ptr = subset_P(Pbase, trm)
        cfg = tune_on(Ptr, n_rand=300, seed=k)
        # apply to held-out
        Pte = subset_P(Pbase, tem)
        Pte = s.prep(Pte, cfg["ld_self"])
        yp = s.decode(Pte, cfg)
        pred[te] = yp
        r, _ = s.recalls(Pte["y"], yp)
        print(f"fold {k}: held-out min={r.min()*100:.1f} acc={(Pte['y']==yp).mean()*100:.2f} "
              f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f}", flush=True)

    r, cm = s.recalls(y, pred)
    acc = (y == pred).mean()
    print(f"\n=== NESTED-CV pooled held-out  acc={acc*100:.2f}%  MIN={r.min()*100:.1f}% ===")
    print("  " + "  ".join(f"{s.INT_TO_PHASE[i]} {r[i]*100:.1f}%" for i in range(4)))
    json.dump(dict(overall_acc=float(acc), min_recall=float(r.min()),
                   recall={s.INT_TO_PHASE[i]: float(r[i]) for i in range(4)}),
              open(HERE / "nested_cv_result.json", "w"), indent=2)


if __name__ == "__main__":
    main()
