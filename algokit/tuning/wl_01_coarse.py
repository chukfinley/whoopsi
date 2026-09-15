"""wake/light structure, step 1: reproduce baseline, then coarse 1-D sweeps.

Hypothesis: wake and light bouts have the wrong shape. Light is 11.5 bouts/night
vs 17.4 truth (median len 12 vs 9) -- too few, too long. Awake count is right
(8.4 vs 8.4) but each episode runs too long (median 5 vs 3). Light recall 74.0%
is the weakest stage and sets min_recall.

Levers: diag_scale[0]/[1] shorten awake/light runs, entry_bonus[0]/[1] change
how often each stage is entered, aw_boost controls the awake gate override.
"""
from dataclasses import replace
import time

import research as R
from harness import Config


def row(tag, r):
    rec = r["recall"]
    bp, bt = r["bouts_pred"], r["bouts_truth"]
    lp, lt = r["median_len_pred"], r["median_len_truth"]
    print(f"{tag:<26} obj={r['objective']:.4f} acc={r['acc']*100:.2f} "
          f"kap={r['kappa']:.4f} minrec={r['min_recall']*100:.1f} "
          f"serr={r['structure_err']:.3f} | "
          f"rec A/L/D/R={rec['awake']*100:.1f}/{rec['light']*100:.1f}/"
          f"{rec['deep']*100:.1f}/{rec['rem']*100:.1f} | "
          f"bouts A={bp['awake']:.1f} L={bp['light']:.1f} D={bp['deep']:.1f} R={bp['rem']:.1f} | "
          f"len A={lp['awake']:.0f} L={lp['light']:.0f}")


t0 = time.time()
base = R.baseline_config()
rb = R.evaluate(base)
print("BASELINE config:", base)
row("baseline", rb)
print(f"  truth bouts={ {k: round(v,2) for k,v in rb['bouts_truth'].items()} }")
print(f"  truth medlen={rb['median_len_truth']}")
print()

print("--- 1D: diag_scale[1] (light self-transition) ---")
for v in [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]:
    row(f"diagL={v}", R.evaluate(replace(base, diag_scale=(1.0, v, 1.0, 1.0))))
print()

print("--- 1D: entry_bonus[1] (light entry) ---")
for v in [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]:
    row(f"entryL={v}", R.evaluate(replace(base, entry_bonus=(0.0, v, 0.0, 0.0))))
print()

print("--- 1D: diag_scale[0] (awake self-transition) ---")
for v in [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]:
    row(f"diagA={v}", R.evaluate(replace(base, diag_scale=(v, 1.0, 1.0, 1.0))))
print()

print("--- 1D: entry_bonus[0] (awake entry) ---")
for v in [-1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]:
    row(f"entryA={v}", R.evaluate(replace(base, entry_bonus=(v, 0.0, 0.0, 0.0))))
print()

print("--- 1D: aw_boost ---")
for v in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0]:
    row(f"aw_boost={v}", R.evaluate(replace(base, aw_boost=v)))

print(f"\nelapsed {time.time()-t0:.1f}s")
