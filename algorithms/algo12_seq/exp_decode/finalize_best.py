"""Recover and save the winning decode config.

The search's coordinate-ascent FROM THE ANCHOR (deterministic) reached the best
objective (min 73.4%, acc 75.44%), beating coord-from-random (min 72.6%). Since
coord ascent from the fixed anchor is deterministic, re-running just that pass
reproduces the winner without the slow random search. Saves best_decode.json.
"""
import json
from pathlib import Path
import numpy as np
import search as s

HERE = Path(__file__).resolve().parent


def main():
    y, nid, ts, frac, p4, pa, pr = s.load("oof_v2.npz")
    no = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
          for n in sorted(set(nid))]
    P = dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr,
             pos_prior=s.build_pos_prior(y, frac), li_ld=s.log_init_ld(y),
             night_order=no)

    s.report(P, dict(s.DEFAULT), "ANCHOR")
    cfg = s.coord_ascent(P, dict(s.DEFAULT), rounds=8)
    obj, mn, acc, r = s.report(P, cfg, "BEST (coord-from-anchor)")

    out = {k: v for k, v in cfg.items()}
    out["_meta"] = dict(
        cache="oof_v2.npz",
        min_recall=float(mn), overall_acc=float(acc),
        recall=dict(awake=float(r[0]), light=float(r[1]),
                    deep=float(r[2]), rem=float(r[3])),
        objective="min_recall + 0.5*acc when min>=0.70 else min_recall",
        method="coordinate ascent from cascade anchor, 8 rounds, on oof_v2 OOF",
        note="OOF threshold-tuned (mildly optimistic); honest estimate in nested_cv_result.json",
    )
    json.dump(out, open(HERE / "best_decode.json", "w"), indent=2)
    print(f"\nsaved -> {HERE/'best_decode.json'}")


if __name__ == "__main__":
    main()
