"""Stage 2: local refinement of the basins the random stage found.

Two design points that matter here:

1. The real objective is discontinuous — min_recall below 0.725 costs a flat
   1.0 — so a hill climber that ranks by it gets no gradient from the
   infeasible side and simply stalls. The climb therefore ranks by a SOFT
   surrogate (linear ramp on the shortfall) and only ever reports the true
   objective. Only 15 of 1604 random draws were feasible, so most of the
   space is on the wrong side of that cliff.
2. Parallel (1+lambda) ES rather than coordinate descent: the axes are
   coupled (temp rescales every emission, which the transition edits then
   have to be re-balanced against), so one-at-a-time moves walk past the
   optimum.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

import research as R
import joint_lib as J
from harness import Config

HERE = Path(__file__).resolve().parent
# The hard gate research.evaluate() applies. JOINT_FLOOR raises it on purpose:
# the unconstrained optimum sits exactly on the cliff (min_recall 72.5%), where
# a 0.1pp slip costs a full 1.0. A run with a raised floor searches the safe
# interior instead, so the two tracks can be compared.
import os
FLOOR = float(os.environ.get("JOINT_FLOOR", 0.7396365121502961 - 0.015))


def soft(r: dict, w: float = 10.0) -> float:
    """Objective without the cliff: same value when feasible, smooth below."""
    base = r["kappa"] - 0.015 * r["structure_err"]
    return base - w * max(0.0, FLOOR - r["min_recall"])


def to_cfg(d: dict) -> Config:
    d = dict(d)
    d["diag_scale"] = tuple(d["diag_scale"])
    d["entry_bonus"] = tuple(d["entry_bonus"])
    return Config(**d)


def main():
    pool_f = HERE / (sys.argv[1] if len(sys.argv) > 1 else "joint_pool.json")
    out_f = HERE / (sys.argv[2] if len(sys.argv) > 2 else "joint_refined.json")
    nseed = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 14
    lam = int(sys.argv[5]) if len(sys.argv) > 5 else 24
    seed0 = int(sys.argv[6]) if len(sys.argv) > 6 else 7
    rng = np.random.default_rng(seed0)

    pool = json.loads(pool_f.read_text())
    cand = [(to_cfg(p["config"]), p["result"]) for p in pool]
    cand.sort(key=lambda s: -soft(s[1]))
    seeds = cand[:nseed]
    print(f"refining {len(seeds)} seeds from {pool_f.name}: "
          f"soft range {soft(seeds[0][1]):.4f} .. {soft(seeds[-1][1]):.4f}")

    t0 = time.time()
    for rd in range(rounds):
        scale = 0.25 * (0.80 ** rd)
        batch, owner = [], []
        for i, (c, _) in enumerate(seeds):
            for _ in range(lam):
                batch.append(J.jitter(c, rng, scale))
                owner.append(i)
        res = J.pmap(batch)
        improved = 0
        for cfg, r, i in zip(batch, res, owner):
            if soft(r) > soft(seeds[i][1]):
                seeds[i] = (cfg, r)
                improved += 1
        seeds.sort(key=lambda s: -soft(s[1]))
        real = max(seeds, key=lambda s: s[1]["objective"])[1]
        print(f"  round {rd} scale={scale:.3f} improved={improved} "
              f"soft={soft(seeds[0][1]):.4f} | best real: {J.fmt(real)} "
              f"({time.time()-t0:.0f}s)", flush=True)

    seeds.sort(key=lambda s: -s[1]["objective"])
    print("\nfinal seeds by true objective:")
    for c, r in seeds:
        print("  " + J.fmt(r) + "\n     " + J.cfg_brief(c))
    out_f.write_text(json.dumps([{"config": asdict(c), "result": r}
                                 for c, r in seeds], indent=1))
    print("wrote", out_f.name)


if __name__ == "__main__":
    main()
