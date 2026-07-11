"""Parallel deep decode search driver.

Phase 1: random search sharded across workers (each worker draws from its own
seed stream, evaluates, returns top-K configs by objective).
Phase 2: coordinate-ascent refine the global top-K serially (+ champion seed).
Phase 3: report OOF-tuned best, save best2.json.

Honest nested-CV is a separate script (nested_cv2.py).

  OMP_NUM_THREADS=1 python3 run_search.py --evals 18000 --workers 11
"""
import sys, json, argparse, time, os
from pathlib import Path
import numpy as np
import multiprocessing as mp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exp_decode"))
import decode2 as d
import search as s
import search2 as s2

_P = None


def _init():
    global _P
    y, nid, ts, frac, p4, pa, pr = s.load("oof_v2.npz")
    _P = d.make_P(y, nid, ts, frac, p4, pa, pr)


def _shard(args):
    seed, n, topk = args
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n):
        cfg = s2.sample(rng)
        try:
            (obj, mn, acc, r), _ = d.evaluate(_P, cfg)
        except Exception:
            continue
        res.append((obj, mn, acc, r.tolist(), cfg))
    res.sort(key=lambda x: -x[0])
    return res[:topk]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", type=int, default=18000)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--out", default="best2.json")
    args = ap.parse_args()

    per = args.evals // args.workers
    print(f"random: {args.workers} workers x {per} = {args.workers*per} evals",
          flush=True)
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        shards = pool.map(_shard, [(100 + i, per, args.topk)
                                   for i in range(args.workers)])
    pooled = [x for sh in shards for x in sh]
    pooled.sort(key=lambda x: -x[0])
    print(f"random done {time.time()-t0:.0f}s. top random:", flush=True)
    for obj, mn, acc, r, cfg in pooled[:6]:
        print(f"  obj={obj:.4f} acc={acc*100:.2f} min={mn*100:.1f} "
              f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f} "
              f"cal={cfg['cal_mode']} qa={cfg['qa_mode']} qr={cfg['qr_mode']} "
              f"j2d={cfg['joint2d']} 3s={cfg['three_state']}", flush=True)

    # refine top-K serially with coord ascent
    _init()
    seeds = [cfg for _, _, _, _, cfg in pooled[:args.topk]]
    # add champion seed
    champ = json.load(open(HERE.parent / "exp_decode" / "best_decode.json"))
    champ = {k: v for k, v in champ.items() if not k.startswith("_")}
    cs = dict(d.DEFAULT)
    for k in champ:
        if k in cs:
            cs[k] = champ[k]
    seeds.append(cs)

    refined = []
    for i, c in enumerate(seeds):
        cc = s2.coord_ascent(_P, c, rounds=6)
        (obj, mn, acc, r), _ = d.evaluate(_P, cc)
        refined.append((obj, mn, acc, r, cc))
        print(f"  refined[{i}] obj={obj:.4f} acc={acc*100:.2f} min={mn*100:.1f} "
              f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f}",
              flush=True)
    refined.sort(key=lambda x: -x[0])
    obj, mn, acc, r, final = refined[0]
    print(f"\n=== BEST OOF-tuned: acc={acc*100:.2f} MIN={mn*100:.1f} "
          f"A{r[0]*100:.1f} L{r[1]*100:.1f} D{r[2]*100:.1f} R{r[3]*100:.1f} ===")
    out = {k: v for k, v in final.items() if not k.startswith("_")}
    out["_meta"] = dict(min_recall=float(mn), overall_acc=float(acc),
                        recall={d.INT_TO_PHASE[i]: float(r[i]) for i in range(4)},
                        evals=args.workers * per,
                        note="OOF-tuned (optimistic); honest in nested_result2.json")
    json.dump(out, open(HERE / args.out, "w"), indent=2)
    print(f"saved -> {HERE/args.out}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
