"""Stage 3: the same joint search, but with the explicit-duration HSMM on.

The HSMM probe lost on its own because it was bolted onto the shipped gate /
boost values. Its whole effect is on dwell time, and the gate weights were
tuned against a decoder whose dwell time came from the self-transition — so
the two have to move together or not at all. Here they move together.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

import research as R
import joint_lib as J
from harness import Config
from joint_02_refine import soft, to_cfg

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(1234)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 240

# Seed: best Viterbi configs so far, switched to HSMM, plus fresh draws.
seeds = []
for f in ("joint_safe.json", "joint_refined.json", "joint_pool.json"):
    p = HERE / f
    if p.exists():
        for row in json.loads(p.read_text())[:12]:
            c = to_cfg(row["config"])
            for dw in (0.6, 1.0, 1.6):
                seeds.append(replace(c, use_hsmm=True, dur_mode="nb", dur_w=dw,
                                     Dmax=45, dur_smooth=1.0))
seeds = seeds[:48]
cands = seeds + [J.sample(rng, hsmm=True) for _ in range(N)]
print(f"HSMM stage: {len(cands)} configs ({len(seeds)} seeded from Viterbi winners)",
      flush=True)
t0 = time.time()
res = J.pmap(cands)
print("random/seed pass done in %.0fs" % (time.time() - t0), flush=True)

rows = sorted(zip(cands, res), key=lambda x: -soft(x[1]))
print("top 8 by soft objective:")
for c, r in rows[:8]:
    print("  " + J.fmt(r) + "\n     " + J.cfg_brief(c))

# short refinement of the best few
seeds2 = rows[:6]
for rd in range(6):
    scale = 0.22 * (0.8 ** rd)
    batch, owner = [], []
    for i, (c, _) in enumerate(seeds2):
        for _ in range(12):
            batch.append(J.jitter(c, rng, scale))
            owner.append(i)
    rs = J.pmap(batch)
    for cfg, r, i in zip(batch, rs, owner):
        if soft(r) > soft(seeds2[i][1]):
            seeds2[i] = (cfg, r)
    seeds2.sort(key=lambda s: -soft(s[1]))
    print(f"  refine {rd}: soft={soft(seeds2[0][1]):.4f} "
          f"real={J.fmt(seeds2[0][1])} ({time.time()-t0:.0f}s)", flush=True)

print("\nfinal HSMM candidates:")
for c, r in seeds2:
    print("  " + J.fmt(r) + "\n     " + J.cfg_brief(c))
(HERE / "joint_hsmm.json").write_text(json.dumps(
    [{"config": asdict(c), "result": r} for c, r in seeds2], indent=1))
