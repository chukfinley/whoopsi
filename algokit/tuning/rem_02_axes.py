"""REM fragmentation, step 2: the other structural axes.

Step 1 showed REM-only levers move the objective by <0.001. The binding
constraint is LIGHT recall (74.0%), and light bouts are also far too few
(11.5 vs 17.4). So sweep every diag_scale / entry_bonus axis, and the
emission knobs, to find where kappa actually lives.
"""
from dataclasses import replace
import time

import research as R

base = R.baseline_config()
BASE_OBJ = R.evaluate(base)["objective"]


def row(tag, r):
    mark = " *" if r["objective"] > BASE_OBJ else ""
    print(f"{tag:<26} obj={r['objective']:.4f} acc={r['acc']*100:.2f} "
          f"kap={r['kappa']:.4f} minrec={r['min_recall']*100:.1f} "
          f"serr={r['structure_err']:.3f} "
          f"B[a/l/d/r]={r['bouts_pred']['awake']:.1f}/{r['bouts_pred']['light']:.1f}/"
          f"{r['bouts_pred']['deep']:.1f}/{r['bouts_pred']['rem']:.1f}{mark}")


t0 = time.time()
NAMES = ["awake", "light", "deep", "rem"]

for i, nm in enumerate(NAMES):
    print(f"--- diag_scale[{i}] ({nm}) ---")
    for v in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 4.0]:
        ds = [1.0] * 4
        ds[i] = v
        row(f"diag[{nm}]={v}", R.evaluate(replace(base, diag_scale=tuple(ds))))
    print()

for i, nm in enumerate(NAMES):
    print(f"--- entry_bonus[{i}] ({nm}) ---")
    for v in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]:
        eb = [0.0] * 4
        eb[i] = v
        row(f"entry[{nm}]={v}", R.evaluate(replace(base, entry_bonus=tuple(eb))))
    print()

print("--- gate_w ---")
for v in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]:
    row(f"gate_w={v}", R.evaluate(replace(base, gate_w=v)))
print()
print("--- temp ---")
for v in [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0]:
    row(f"temp={v}", R.evaluate(replace(base, temp=v)))
print()
print("--- aw_boost ---")
for v in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]:
    row(f"aw_boost={v}", R.evaluate(replace(base, aw_boost=v)))
print()
print("--- prior_alpha ---")
for v in [0.0, 0.1, 0.25, 0.5, 1.0]:
    row(f"prior_alpha={v}", R.evaluate(replace(base, prior_alpha=v)))
print()
print("--- adaptive_gate ---")
row("adaptive_gate=True", R.evaluate(replace(base, adaptive_gate=True)))

print(f"\nelapsed {time.time()-t0:.1f}s")
