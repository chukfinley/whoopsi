"""Fast driver: 600-iter random (capped slow knobs) + coord ascent from both
the best-random and the anchor. Saves best_decode.json. Reuses search.py.
"""
import json
from pathlib import Path
import numpy as np
import search as s

HERE = Path(__file__).resolve().parent


def Pbase():
    y, nid, ts, frac, p4, pa, pr = s.load("oof_v2.npz")
    no = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
          for n in sorted(set(nid))]
    return dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr,
                pos_prior=s.build_pos_prior(y, frac), li_ld=s.log_init_ld(y),
                night_order=no)


def random_search_fast(P, n=600, seed=1):
    rng = np.random.default_rng(seed)
    best = None
    for it in range(n):
        cfg = dict(s.DEFAULT)
        cfg["tau_a"] = float(rng.uniform(0.30, 0.62))
        cfg["tau_r"] = float(rng.uniform(0.28, 0.58))
        cfg["adaptive_a"] = bool(rng.random() < 0.30)
        cfg["adaptive_r"] = bool(rng.random() < 0.30)
        cfg["joint"] = bool(rng.random() < 0.20)
        cfg["za"] = float(rng.uniform(0.2, 1.6))
        cfg["zr"] = float(rng.uniform(0.2, 1.6))
        cfg["bridge_L"] = int(rng.integers(0, 4))
        cfg["rem_bridge_L"] = int(rng.integers(0, 3))
        cfg["prior_alpha"] = float(rng.uniform(0.0, 1.2))
        cfg["blend_alpha"] = float(rng.uniform(0.0, 0.45))
        cfg["blend_look"] = int(rng.integers(1, 4))   # cap at 3 for speed
        cfg["ld_self"] = float(rng.uniform(1.0, 2.2))
        cfg["deep_floor"] = int(rng.integers(2, 7))
        cfg["rem_floor"] = int(rng.integers(2, 6))
        cfg["gain_l"] = float(rng.uniform(0.8, 1.2))
        cfg["gain_d"] = float(rng.uniform(0.9, 1.5))
        (obj, mn, acc, r), _ = s.evaluate(P, cfg)
        if best is None or obj > best[0]:
            best = (obj, mn, acc, r, cfg)
            print(f"[{it}] obj={obj:.4f} min={mn*100:.1f} acc={acc*100:.2f} "
                  f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f}",
                  flush=True)
    return best


def main():
    P = Pbase()
    s.report(P, dict(s.DEFAULT), "ANCHOR")
    print("--- random (fast) ---", flush=True)
    b = random_search_fast(P, n=700, seed=1)
    cfg_r = s.coord_ascent(P, b[4], rounds=5)
    cfg_a = s.coord_ascent(P, dict(s.DEFAULT), rounds=5)
    o_r = s.evaluate(P, cfg_r)[0][0]
    o_a = s.evaluate(P, cfg_a)[0][0]
    s.report(P, cfg_r, "coord-from-random")
    s.report(P, cfg_a, "coord-from-anchor")
    final = cfg_r if o_r >= o_a else cfg_a
    obj, mn, acc, r = s.report(P, final, "FINAL CHOICE")
    out = dict(final)
    out["_meta"] = dict(cache="oof_v2.npz", min_recall=float(mn),
                        overall_acc=float(acc),
                        recall=dict(awake=float(r[0]), light=float(r[1]),
                                    deep=float(r[2]), rem=float(r[3])),
                        objective="min_recall + 0.5*acc if min>=0.70",
                        note="OOF threshold-tuned (mildly optimistic); see nested_cv.py")
    json.dump(out, open(HERE / "best_decode.json", "w"), indent=2)
    print(f"saved -> {HERE/'best_decode.json'}", flush=True)


if __name__ == "__main__":
    main()
