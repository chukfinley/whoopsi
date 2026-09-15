"""REM fragmentation, step 3: explicit-duration HSMM.

Geometric dwell (plain Viterbi) cannot express "REM bouts last ~10 windows";
it only has one self-transition probability per stage. decode_v3 ships
hsmm_decode with a fitted duration pmf. Bout length IS the failure, so this
is the lever with the right shape.
"""
from dataclasses import replace
import time

import research as R
import rem_hsmm_fix

rem_hsmm_fix.apply()

base = R.baseline_config()
BASE_OBJ = 0.6583871158417144


def row(tag, r):
    mark = " *" if r["objective"] > BASE_OBJ else ""
    print(f"{tag:<30} obj={r['objective']:.4f} acc={r['acc']*100:.2f} "
          f"kap={r['kappa']:.4f} minrec={r['min_recall']*100:.1f} "
          f"serr={r['structure_err']:.3f} "
          f"B={r['bouts_pred']['awake']:.1f}/{r['bouts_pred']['light']:.1f}/"
          f"{r['bouts_pred']['deep']:.1f}/{r['bouts_pred']['rem']:.1f} "
          f"remLen={r['median_len_pred']['rem']:.0f}{mark}")


t0 = time.time()
print("--- HSMM on/off, dur_mode, dur_w ---")
for dm in ("nb", "hist"):
    for w in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
        cfg = replace(base, use_hsmm=True, dur_mode=dm, dur_w=w)
        row(f"hsmm {dm} w={w}", R.evaluate(cfg))
    print()

print("--- Dmax (dur_mode=nb, w=1.0) ---")
for D in [20, 30, 45, 60, 90]:
    row(f"hsmm nb Dmax={D}", R.evaluate(replace(base, use_hsmm=True, Dmax=D)))
print()
print("--- Dmax (dur_mode=hist, w=1.0) ---")
for D in [20, 30, 45, 60, 90]:
    row(f"hsmm hist Dmax={D}", R.evaluate(replace(base, use_hsmm=True,
                                                  dur_mode="hist", Dmax=D)))
print()
print("--- dur_smooth (hist) ---")
for s in [0.25, 1.0, 3.0, 10.0]:
    row(f"hsmm hist smooth={s}", R.evaluate(replace(base, use_hsmm=True,
                                                    dur_mode="hist", dur_smooth=s)))
print(f"\nelapsed {time.time()-t0:.1f}s")
