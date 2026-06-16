"""Fast, robust honest-CV: FIXED hyperparameters, params re-fit per train fold.

The full per-fold coord-ascent (nested_cv.py) is slow (~21 min/fold) for the HSMM.
This variant fixes the decode hyperparameters to the best full-OOF config and only
re-fits the data-driven params (duration / transition / init / positional prior) on
each TRAIN fold, then decodes the held-out nights. Pooled held-out = honest.

The residual optimism is just the fixed hyperparameters (chosen on full OOF). We
read it by comparing to the full-OOF operating point of the same config. For
viterbi4 the full coord-ascent nested showed ~0 optimism, so this is a tight bound.

Run: OMP_NUM_THREADS=4 python3 nested_fixed.py <decoder> <dur_mode>
"""
import sys, json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R
import hsmm as H

HERE = Path(__file__).resolve().parent


def subset_P(Pbase, mask):
    nid = Pbase["nid"][mask]; ts = Pbase["ts"][mask]
    return dict(
        y=Pbase["y"][mask], nid=nid, ts=ts, frac=Pbase["frac"][mask],
        p4=Pbase["p4"][mask], pa=Pbase["pa"][mask], pr=Pbase["pr"][mask],
        order=[np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
               for n in sorted(set(nid.tolist()))])


def main():
    decoder = sys.argv[1] if len(sys.argv) > 1 else "hsmm"
    dur_mode = sys.argv[2] if len(sys.argv) > 2 else "nb"
    cfgfile = "best_hsmm.json" if decoder == "hsmm" else "best_viterbi4.json"
    cfg = json.load(open(HERE / cfgfile))
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    full = dict(R.DEFAULT); full.update(cfg)
    print(f"decoder={decoder} dur_mode={dur_mode} cfg={ {k:full[k] for k in ('gate_w','aw_boost','rem_boost','dur_w','Dmax','em_mode')} }",
          flush=True)

    y, nid, ts, frac, p4, pa, pr = R.load()
    order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
             for n in sorted(set(nid.tolist()))]
    Pbase = dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr, order=order)

    pred = np.full(len(y), -1, int)
    gkf = GroupKFold(n_splits=5)
    for k, (tr, te) in enumerate(gkf.split(y, y, nid)):
        trm = np.zeros(len(y), bool); trm[tr] = True
        tem = np.zeros(len(y), bool); tem[te] = True
        Ptr = subset_P(Pbase, trm)
        fp = R.fit_params(Ptr, full["Dmax"], dur_mode)   # data params on TRAIN only
        Pte = subset_P(Pbase, tem)
        yp = R.decode_all(Pte, fp, full, decoder)
        pred[te] = yp
        r, _ = H.recalls(Pte["y"], yp)
        print(f"fold {k}: held-out min={r.min()*100:.1f} acc={(Pte['y']==yp).mean()*100:.2f} "
              f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f}", flush=True)

    r, cm = H.recalls(y, pred)
    acc = (y == pred).mean()
    print(f"\n=== HONEST-CV (fixed cfg) {decoder}/{dur_mode}  acc={acc*100:.2f}%  MIN={r.min()*100:.1f}% ===")
    print("  " + "  ".join(f"{H.INT_TO_PHASE[i]} {r[i]*100:.1f}%" for i in range(4)))
    for i in range(4):
        print("   ", "  ".join(f"{cm[i, j]:5d}" for j in range(4)))
    json.dump(dict(decoder=decoder, dur_mode=dur_mode, mode="fixed_cfg_refit_params",
                   overall_acc=float(acc), min_recall=float(r.min()),
                   recall={H.INT_TO_PHASE[i]: float(r[i]) for i in range(4)}),
              open(HERE / f"nestedfixed_{decoder}_{dur_mode}.json", "w"), indent=2)
    print(f"saved -> nestedfixed_{decoder}_{dur_mode}.json")


if __name__ == "__main__":
    main()
