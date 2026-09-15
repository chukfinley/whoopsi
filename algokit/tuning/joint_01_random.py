"""Stage 1: broad random search over the full continuous decoder space.

Single-factor sweeps fix every other knob at the shipped value. If the levers
interact (temp trades emission sharpness against the transition matrix, which
is exactly what diag_scale and entry_bonus also move), the optimum lives off
those axes. So: sample the whole space, find basins, then refine.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

import research as R
import joint_lib as J
from harness import Config

HERE = Path(__file__).resolve().parent
POOL = HERE / "joint_pool.json"

N = 1600
rng = np.random.default_rng(20260914)

# seed the pool with baseline + whatever other agents have already banked
seeds = [R.baseline_config()]
for row in json.loads((HERE / "leaderboard.json").read_text()):
    c = dict(row["config"])
    c["diag_scale"] = tuple(c.get("diag_scale", (1, 1, 1, 1)))
    c["entry_bonus"] = tuple(c.get("entry_bonus", (0, 0, 0, 0)))
    seeds.append(Config(**c))

cands = list(seeds) + [J.sample(rng) for _ in range(N)]
print(f"evaluating {len(cands)} configs ({len(seeds)} seeded)...", flush=True)
t0 = time.time()
res = J.pmap(cands)
print("done in %.1fs" % (time.time() - t0), flush=True)

rows = sorted(zip(cands, res), key=lambda x: -x[1]["objective"])
print(f"\nbaseline obj 0.6584 | feasible (no penalty): "
      f"{sum(1 for _, r in rows if r['objective'] > 0)} / {len(rows)}")
print("\ntop 15 of random stage:")
for c, r in rows[:15]:
    print("  " + J.fmt(r) + "\n     " + J.cfg_brief(c))

POOL.write_text(json.dumps(
    [{"config": asdict(c), "result": r} for c, r in rows[:120]], indent=1))
print(f"\nwrote top 120 to {POOL.name}")
