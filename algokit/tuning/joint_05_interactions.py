"""Does the gain actually need the joint move, or is it one lever in disguise?

Three tests:
  1. One-lever ablation: start at the shipped baseline and move exactly ONE
     field to the winner's value. If any single move recovers most of the gain,
     the joint search was unnecessary.
  2. Greedy accumulation: add the fields one at a time in the order that helps
     most, and watch where the gain actually appears.
  3. Ridge probe: the same 2-D grid over (gate_w, aw_boost) evaluated twice —
     once with every other field at the baseline, once with every other field
     at the winner. If the optimum of that grid moves between the two, the
     levers are coupled and a single-factor sweep cannot find it.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace, fields
from pathlib import Path

import numpy as np

import research as R
import joint_lib as J
from joint_02_refine import to_cfg

HERE = Path(__file__).resolve().parent
win = to_cfg(json.loads((HERE / (sys.argv[1] if len(sys.argv) > 1
                                 else "joint_cons.json")).read_text())[0]["config"])
base = R.baseline_config()
rb, rw = R.evaluate(base), R.evaluate(win)
print("baseline:", J.fmt(rb))
print("winner  :", J.fmt(rw))
print("          ", J.cfg_brief(win))

FIELDS = [f.name for f in fields(base)
          if getattr(base, f.name) != getattr(win, f.name)]
print("\nfields that differ:", FIELDS)

# 1. one-lever ablation
cfgs = [replace(base, **{f: getattr(win, f)}) for f in FIELDS]
res = J.pmap(cfgs)
print("\n1. one lever moved from baseline to the winner's value:")
for f, r in sorted(zip(FIELDS, res), key=lambda x: -x[1]["objective"]):
    print(f"   {f:18s} {J.fmt(r)}  (gain {r['objective']-rb['objective']:+.4f} "
          f"of {rw['objective']-rb['objective']:+.4f})")

# 2. greedy accumulation
cur, left, hist = base, list(FIELDS), []
while left:
    trial = [replace(cur, **{f: getattr(win, f)}) for f in left]
    rs = J.pmap(trial)
    i = int(np.argmax([r["objective"] for r in rs]))
    cur = trial[i]
    hist.append((left[i], rs[i]))
    left.pop(i)
print("\n2. greedy accumulation (best next field each step):")
for f, r in hist:
    print(f"   +{f:18s} -> obj {r['objective']:.4f}  minrec={r['min_recall']*100:.1f}")

# 3. ridge probe
gws = [0.8, 1.2, 1.8, 2.7, 4.0, 6.0, 9.0]
aws = [1.5, 2.2, 3.0, 4.2, 5.8, 8.0]
for name, ctx in (("baseline context", base), ("winner context", win)):
    grid = [replace(ctx, gate_w=g, aw_boost=a) for g in gws for a in aws]
    rs = J.pmap(grid)
    M = np.array([r["objective"] for r in rs]).reshape(len(gws), len(aws))
    i, j = np.unravel_index(np.argmax(M), M.shape)
    print(f"\n3. ridge probe, {name}: best gate_w={gws[i]} aw_boost={aws[j]} "
          f"obj={M[i,j]:.4f}")
    print("      aw:  " + " ".join(f"{a:>7.1f}" for a in aws))
    for k, g in enumerate(gws):
        print(f"   gw={g:<4.1f} " + " ".join(
            f"{v:7.4f}" if v > 0 else "   pen." for v in M[k]))
