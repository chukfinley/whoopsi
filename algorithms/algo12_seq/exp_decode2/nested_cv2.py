"""Honest nested-CV for the deep decode search (decode2/search2).

5 outer GroupKFold-by-night folds. For each fold:
  - re-run the search (parallel random + coord ascent) on TRAIN nights' OOF only
  - freeze the config; fit calibrators / transitions on TRAIN
  - decode the HELD-OUT nights using train-fit objects (fit_P=train)
  - accumulate held-out predictions
Pooled held-out per-class recall + overall = the honest operating point.

This removes the optimism of tuning thresholds + fitting calibrators on the
same windows being scored.

  OMP_NUM_THREADS=1 python3 nested_cv2.py --evals 6000 --workers 11
"""
import sys, json, argparse, time
from pathlib import Path
import numpy as np
import multiprocessing as mp
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exp_decode"))
import decode2 as d
import search as s
import search2 as s2

_PTR = None  # per-fold train P, set in worker init


def _init(payload):
    global _PTR
    y, nid, ts, frac, p4, pa, pr = payload
    _PTR = d.make_P(y, nid, ts, frac, p4, pa, pr)


def _shard(args):
    seed, n, topk = args
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n):
        cfg = s2.sample(rng)
        try:
            (obj, mn, acc, r), _ = d.evaluate(_PTR, cfg)
        except Exception:
            continue
        res.append((obj, cfg))
    res.sort(key=lambda x: -x[0])
    return res[:topk]


def tune_on(Ptr_payload, evals, workers, seed0):
    per = max(1, evals // workers)
    with mp.Pool(workers, initializer=_init, initargs=(Ptr_payload,)) as pool:
        shards = pool.map(_shard, [(seed0 + i, per, 6) for i in range(workers)])
    pooled = [x for sh in shards for x in sh]
    pooled.sort(key=lambda x: -x[0])
    # refine top few serially
    _init(Ptr_payload)
    seeds = [cfg for _, cfg in pooled[:6]]
    champ = json.load(open(HERE.parent / "exp_decode" / "best_decode.json"))
    champ = {k: v for k, v in champ.items() if not k.startswith("_")}
    cs = dict(d.DEFAULT)
    for k in champ:
        if k in cs:
            cs[k] = champ[k]
    seeds.append(cs)
    best = None
    for c in seeds:
        cc = s2.coord_ascent(_PTR, c, rounds=5)
        o = d.evaluate(_PTR, cc)[0][0]
        if best is None or o > best[0]:
            best = (o, cc)
    return best[1]


def subset(y, nid, ts, frac, p4, pa, pr, mask):
    return (y[mask], nid[mask], ts[mask], frac[mask],
            p4[mask], pa[mask], pr[mask])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=11)
    args = ap.parse_args()

    y, nid, ts, frac, p4, pa, pr = s.load("oof_v2.npz")
    pred = np.full(len(y), -1, int)
    gkf = GroupKFold(n_splits=5)
    fold_cfgs = []
    t0 = time.time()
    for k, (tr, te) in enumerate(gkf.split(y, y, nid)):
        trm = np.zeros(len(y), bool); trm[tr] = True
        tem = np.zeros(len(y), bool); tem[te] = True
        tr_payload = subset(y, nid, ts, frac, p4, pa, pr, trm)
        cfg = tune_on(tr_payload, args.evals, args.workers, seed0=1000 * (k + 1))
        # build train + test P; fit on train, decode test
        Ptr = d.make_P(*tr_payload)
        te_payload = subset(y, nid, ts, frac, p4, pa, pr, tem)
        Pte = d.make_P(*te_payload)
        (_, _, _, _), yp = d.evaluate(Pte, cfg, fit_P=Ptr)
        pred[te] = yp
        r, _ = s.recalls(Pte["y"], yp)
        acc = (Pte["y"] == yp).mean()
        fold_cfgs.append({kk: vv for kk, vv in cfg.items() if not kk.startswith("_")})
        print(f"fold {k}: held-out acc={acc*100:.2f} min={r.min()*100:.1f} "
              f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f} "
              f"[cal={cfg['cal_mode']} qa={cfg['qa_mode']} qr={cfg['qr_mode']} "
              f"j2d={cfg['joint2d']} 3s={cfg['three_state']}]", flush=True)

    r, cm = s.recalls(y, pred)
    acc = (y == pred).mean()
    print(f"\n=== NESTED-CV pooled held-out acc={acc*100:.2f}% MIN={r.min()*100:.1f}% ===")
    print("  " + "  ".join(f"{s.INT_TO_PHASE[i]} {r[i]*100:.1f}%" for i in range(4)))
    print(f"({time.time()-t0:.0f}s)")
    json.dump(dict(overall_acc=float(acc), min_recall=float(r.min()),
                   recall={s.INT_TO_PHASE[i]: float(r[i]) for i in range(4)},
                   fold_configs=fold_cfgs),
              open(HERE / "nested_result2.json", "w"), indent=2)


if __name__ == "__main__":
    main()
