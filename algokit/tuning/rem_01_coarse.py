"""REM fragmentation, step 1: reproduce baseline, then coarse 1-D sweeps.

Hypothesis: REM bouts are 2.4x too long and only 4.0/night vs 7.3 in truth.
Shortening the REM self-transition (diag_scale[3] < 1) and/or making REM
easier to enter (entry_bonus[3] > 0) should raise REM recall and kappa.
"""
from dataclasses import replace
import time

import research as R
from harness import Config


def row(tag, cfg, r):
    print(f"{tag:<28} obj={r['objective']:.4f} acc={r['acc']*100:.2f} "
          f"kap={r['kappa']:.4f} minrec={r['min_recall']*100:.1f} "
          f"serr={r['structure_err']:.3f} "
          f"remB={r['bouts_pred']['rem']:.2f} remLen={r['median_len_pred']['rem']:.0f} "
          f"remRec={r['recall']['rem']*100:.1f}")


t0 = time.time()
base = R.baseline_config()
rb = R.evaluate(base)
print("BASELINE config:", base)
row("baseline", base, rb)
print(f"  truth bouts={rb['bouts_truth']} medlen={rb['median_len_truth']}")
print()

print("--- 1D: diag_scale[3] (REM self-transition) ---")
for v in [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0.02, 0.01]:
    cfg = replace(base, diag_scale=(1.0, 1.0, 1.0, v))
    row(f"diag3={v}", cfg, R.evaluate(cfg))
print()

print("--- 1D: entry_bonus[3] (REM entry) ---")
for v in [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
    cfg = replace(base, entry_bonus=(0.0, 0.0, 0.0, v))
    row(f"entry3={v}", cfg, R.evaluate(cfg))
print()

print("--- 1D: rem_smooth_alpha ---")
for v in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]:
    cfg = replace(base, rem_smooth_alpha=v)
    row(f"smooth={v}", cfg, R.evaluate(cfg))
print()

print("--- 1D: rem_boost ---")
for v in [0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0]:
    cfg = replace(base, rem_boost=v)
    row(f"remboost={v}", cfg, R.evaluate(cfg))

print(f"\nelapsed {time.time()-t0:.1f}s")
