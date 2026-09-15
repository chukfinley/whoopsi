"""HSMM step 2: one axis at a time from the HSMM probe point.

The probe loses on two counts: awake recall 74.3 -> 72.8 (that is the hard
gate) and REM bouts barely move (4.0 -> 4.2) while median REM length gets
LONGER (24 -> 26). So the duration model as configured is not actually
shortening bouts. Dmax is a hard cap under this decoder (self-transitions are
forbidden, so no bout can exceed Dmax windows), which makes it the bluntest
and most promising structural lever.
"""
from dataclasses import replace
import time

import research as R

base = R.baseline_config()
H0 = replace(base, use_hsmm=True, dur_mode="nb", dur_w=1.5)
BASE_OBJ = 0.6583871158417144


def row(tag, r):
    mark = " *" if r["objective"] > BASE_OBJ else ""
    print(f"{tag:<26} obj={r['objective']:.4f} acc={r['acc']*100:.2f} "
          f"kap={r['kappa']:.4f} minrec={r['min_recall']*100:.1f} "
          f"serr={r['structure_err']:.3f} "
          f"B={r['bouts_pred']['awake']:.1f}/{r['bouts_pred']['light']:.1f}/"
          f"{r['bouts_pred']['deep']:.1f}/{r['bouts_pred']['rem']:.1f} "
          f"med={r['median_len_pred']['awake']:.0f}/{r['median_len_pred']['light']:.0f}/"
          f"{r['median_len_pred']['deep']:.0f}/{r['median_len_pred']['rem']:.0f} "
          f"rec={r['recall']['awake']*100:.1f}/{r['recall']['light']*100:.1f}/"
          f"{r['recall']['deep']*100:.1f}/{r['recall']['rem']*100:.1f}{mark}")


def sweep(title, field, values, cfg=H0):
    print(f"\n--- {title} ---")
    for v in values:
        row(f"{field}={v}", R.evaluate(replace(cfg, **{field: v})))


t0 = time.time()
print("truth: B=8.4/17.4/7.5/7.3  med=3/9/12/10")
row("hsmm probe (nb w=1.5)", R.evaluate(H0))

sweep("Dmax (hard cap on bout length)", "Dmax", [8, 12, 16, 20, 25, 30, 45, 60])
sweep("dur_w", "dur_w", [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0])
sweep("aw_boost (recover awake recall)", "aw_boost", [3.0, 3.5, 4.5, 5.5, 7.0, 9.0])
sweep("rem_boost", "rem_boost", [1.0, 1.15, 1.3, 1.5, 1.8, 2.2])
sweep("rem_smooth_alpha", "rem_smooth_alpha", [0.0, 0.2, 0.35, 0.5, 0.7, 1.0])
sweep("gate_w", "gate_w", [2.0, 3.0, 4.0, 5.5, 7.0, 10.0])
sweep("temp", "temp", [0.6, 0.8, 1.0, 1.3, 1.7, 2.2])
sweep("prior_alpha", "prior_alpha", [0.0, 0.15, 0.3, 0.5, 0.8])

print("\n--- dur_mode=hist x dur_smooth ---")
for s in [0.1, 0.5, 1.0, 3.0, 10.0]:
    row(f"hist smooth={s}", R.evaluate(replace(H0, dur_mode="hist", dur_smooth=s)))

print(f"\nelapsed {time.time()-t0:.1f}s")
