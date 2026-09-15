"""Shape search, follow-up: keep the long-range gain without losing wake.

What the full sweep showed (shape_04_full.py):
  ref +-8          acc 79.47  kappa 0.6860  awake 73.1  light 81.2  deep 84.7  rem 72.1
  dense20          acc 79.69  kappa 0.6872  awake 68.6  light 82.1  deep 84.6  rem 72.4
  core8_out_hour   acc 79.93  kappa 0.6902  awake 67.7  light 82.6  deep 85.0  rem 72.4

Reach past about +-8 improves light, deep AND rem, and pays for it only in
wake. Wake is 6.9% of the data and arrives as short arousals, so a long window
appears to drown a brief wake bout in sleepy context.

So this batch asks two things:
  1. shape only - is there a milder outrigger set that keeps the kappa gain and
     costs less wake?
  2. the winner's shape at a heavier wake weight - does simply telling the model
     that wake matters more buy the weakest stage back? (That changes the
     protocol away from the reference's wake_weight 3.0, so it is reported
     separately and never compared as if it were shape alone.)

Run bounded: OMP_NUM_THREADS=2 python3 -u shape_05_refine.py
"""
from shape_lib import run

H = ("Reach beyond +-8 helps light/deep/REM but drowns short wake bouts; a milder "
     "outrigger set, or a heavier wake weight, should keep the gain without the cost.")

core8 = list(range(-8, 9))
core12 = list(range(-12, 13))
OUT_HOUR = core8 + [-60, -40, -25, -16, 16, 25, 40, 60]

# 1. shape only: milder and mid outriggers
run("core8_out_mild", core8 + [-24, -16, 16, 24], H,
    "Only two outrigger pairs, reach 24 min.")
run("core8_out_mid", core8 + [-40, -24, -16, 16, 24, 40], H,
    "Three outrigger pairs, reach 40 min.")
run("core12_out_hour", core12 + [-60, -40, -24, 24, 40, 60], H,
    "Wider dense core, same one-hour reach.")

# 2. the sweep winner's shape, with wake weighted more heavily
for w in (4.0, 5.0, 6.0):
    run(f"out_hour_wake{w:g}", OUT_HOUR, H,
        f"core8_out_hour shape at wake_weight {w:g} instead of the reference 3.0. "
        f"NOT a shape-only comparison.", wake_weight=w)
