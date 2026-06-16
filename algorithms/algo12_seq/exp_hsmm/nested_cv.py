"""Nested-CV honesty check for the duration-aware decoders.

Mirrors exp_decode/nested_cv.py. The base-model OOF (oof_v2.npz) is leakage-safe;
here we ALSO re-fit the duration/transition/prior params AND tune the decode
hyperparameters on TRAIN nights only, then apply to held-out nights. Pooled
held-out per-class recall = honest operating point.

Compares full-OOF-tuned config vs nested-CV to read the optimism gap.

Run: OMP_NUM_THREADS=4 python3 nested_cv.py <decoder> <dur_mode>
  decoder  in {viterbi4, hsmm}
  dur_mode in {nb, hist}
"""
import sys, json, time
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


# Lean focused grid for nested-CV tuning (the knobs that actually move the
# min-recall tradeoff). Keeps fold-time tractable for the slow HSMM decode.
LEAN = {
    "aw_boost": [3.0, 3.5, 4.0],
    "rem_boost": [1.0, 1.3, 1.6],
    "gate_w": [3.0, 4.0, 5.0],
}
LEAN_HSMM_EXTRA = {"dur_w": [0.5, 1.0, 1.5]}


def tune_on(Ptr, decoder, dur_mode, seed=0):
    """Focused coord-ascent from the known-good anchor on TRAIN windows only.

    Uses a small LEAN grid (not the full GRID) so HSMM folds stay tractable.
    """
    anchor = dict(R.DEFAULT)
    anchor.update(gate_w=4.0, aw_boost=3.5, rem_boost=1.3, em_mode="gate_prob")
    grid = dict(LEAN)
    if decoder == "hsmm":
        grid.update(LEAN_HSMM_EXTRA)
    cfg = dict(anchor)
    best = R.evalc(Ptr, cfg, decoder, dur_mode)[0]
    for _ in range(2):
        improved = False
        for k, vals in grid.items():
            for v in vals:
                c2 = dict(cfg); c2[k] = v
                o = R.evalc(Ptr, c2, decoder, dur_mode)[0]
                if o > best + 1e-9:
                    best = o; cfg = c2; improved = True
        if not improved:
            break
    return cfg


def main():
    decoder = sys.argv[1] if len(sys.argv) > 1 else "hsmm"
    dur_mode = sys.argv[2] if len(sys.argv) > 2 else "nb"
    y, nid, ts, frac, p4, pa, pr = R.load()
    order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
             for n in sorted(set(nid.tolist()))]
    Pbase = dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr, order=order)

    pred = np.full(len(y), -1, int)
    gkf = GroupKFold(n_splits=5)
    for k, (tr, te) in enumerate(gkf.split(y, y, nid)):
        t0 = time.time()
        trm = np.zeros(len(y), bool); trm[tr] = True
        tem = np.zeros(len(y), bool); tem[te] = True
        Ptr = subset_P(Pbase, trm)
        cfg = tune_on(Ptr, decoder, dur_mode, seed=k)
        # fit params on TRAIN, apply to held-out
        fp = R.fit_params(Ptr, cfg["Dmax"], dur_mode)
        Pte = subset_P(Pbase, tem)
        yp = R.decode_all(Pte, fp, cfg, decoder)
        pred[te] = yp
        r, _ = H.recalls(Pte["y"], yp)
        print(f"fold {k}: held-out min={r.min()*100:.1f} acc={(Pte['y']==yp).mean()*100:.2f} "
              f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    r, cm = H.recalls(y, pred)
    acc = (y == pred).mean()
    print(f"\n=== NESTED-CV {decoder}/{dur_mode} pooled held-out  "
          f"acc={acc*100:.2f}%  MIN={r.min()*100:.1f}% ===")
    print("  " + "  ".join(f"{H.INT_TO_PHASE[i]} {r[i]*100:.1f}%" for i in range(4)))
    for i in range(4):
        print("   ", "  ".join(f"{cm[i, j]:5d}" for j in range(4)))
    out = dict(decoder=decoder, dur_mode=dur_mode, overall_acc=float(acc),
               min_recall=float(r.min()),
               recall={H.INT_TO_PHASE[i]: float(r[i]) for i in range(4)})
    json.dump(out, open(HERE / f"nested_{decoder}_{dur_mode}.json", "w"), indent=2)
    print(f"saved -> nested_{decoder}_{dur_mode}.json")


if __name__ == "__main__":
    main()
