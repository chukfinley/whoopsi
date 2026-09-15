"""HSMM duration model, step 1: reproduce baseline + the known probe, time it,
and check which levers are actually live on the HSMM path.

Note on the code path: harness.decode_all builds `lt` (with diag_scale and
entry_bonus applied) but, when use_hsmm is on, decodes with `lt_nd` built
fresh from fit_transition/trans_nodiag. So diag_scale and entry_bonus are
INERT under the HSMM. Confirmed empirically below.
"""
from dataclasses import replace
import time

import research as R

base = R.baseline_config()
BASE_OBJ = 0.6583871158417144


def row(tag, r, t=None):
    mark = " *" if r["objective"] > BASE_OBJ else ""
    tt = f" [{t:.1f}s]" if t else ""
    print(f"{tag:<34} obj={r['objective']:.4f} acc={r['acc']*100:.2f} "
          f"kap={r['kappa']:.4f} minrec={r['min_recall']*100:.1f} "
          f"serr={r['structure_err']:.3f} "
          f"B={r['bouts_pred']['awake']:.1f}/{r['bouts_pred']['light']:.1f}/"
          f"{r['bouts_pred']['deep']:.1f}/{r['bouts_pred']['rem']:.1f} "
          f"medREM={r['median_len_pred']['rem']:.0f} "
          f"rec={r['recall']['awake']*100:.1f}/{r['recall']['light']*100:.1f}/"
          f"{r['recall']['deep']*100:.1f}/{r['recall']['rem']*100:.1f}{mark}{tt}")


t0 = time.time()
r = R.evaluate(base)
row("baseline (viterbi)", r, time.time() - t0)

t0 = time.time()
r = R.evaluate(replace(base, use_hsmm=True, dur_mode="nb", dur_w=1.5))
row("probe nb w=1.5 (first, fits dur)", r, time.time() - t0)

t0 = time.time()
r = R.evaluate(replace(base, use_hsmm=True, dur_mode="nb", dur_w=1.5))
row("probe nb w=1.5 (cached)", r, time.time() - t0)

# Are diag_scale / entry_bonus live under HSMM?
t0 = time.time()
r = R.evaluate(replace(base, use_hsmm=True, dur_mode="nb", dur_w=1.5,
                       entry_bonus=(0.0, 0.0, 0.0, 3.0),
                       diag_scale=(0.2, 0.2, 0.2, 0.2)))
row("probe + entry/diag (should be same)", r, time.time() - t0)
print(f"\ntotal {time.time()-t0:.1f}s for last eval")
