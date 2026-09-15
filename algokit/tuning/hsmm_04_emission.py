"""HSMM step 4: the two emission knobs the axis scan left out, plus a
diagnostic that separates the duration model's SHAPE from its per-segment COST.

Mechanism found in step 2: dur_w does not sharpen the duration distribution,
it scales a set of log-probabilities that are all negative. So raising dur_w
raises the price of *every* segment boundary and therefore makes bouts LONGER,
not shorter (dur_w 5.0 -> median REM 33 windows). The only lever that truly
shortens bouts is Dmax, which is a hard cap because self-transitions are
forbidden. That is why the duration model cannot fix bout length on its own.

Diagnostic below: dur_mode="hist" with a huge dur_smooth flattens the
histogram to near-uniform, which removes the SHAPE and leaves only the COST.
If flat scores the same as fitted, the "explicit duration" story is empty.
"""
from dataclasses import replace
import time

import research as R

base = R.baseline_config()
BASE_OBJ = 0.6583871158417144
t0 = time.time()


def row(tag, r):
    mark = " *" if r["objective"] > BASE_OBJ else ""
    print(f"{tag:<34} obj={r['objective']:.4f} acc={r['acc']*100:.2f} "
          f"kap={r['kappa']:.4f} minrec={r['min_recall']*100:.1f} "
          f"serr={r['structure_err']:.3f} "
          f"B={r['bouts_pred']['awake']:.1f}/{r['bouts_pred']['light']:.1f}/"
          f"{r['bouts_pred']['deep']:.1f}/{r['bouts_pred']['rem']:.1f} "
          f"med={r['median_len_pred']['awake']:.0f}/{r['median_len_pred']['light']:.0f}/"
          f"{r['median_len_pred']['deep']:.0f}/{r['median_len_pred']['rem']:.0f} "
          f"rec={r['recall']['awake']*100:.1f}/{r['recall']['light']*100:.1f}/"
          f"{r['recall']['deep']*100:.1f}/{r['recall']['rem']*100:.1f}{mark}", flush=True)


print("truth: B=8.4/17.4/7.5/7.3  med=3/9/12/10   baseline obj=0.6584")

print("\n--- shape vs cost: dur_mode=hist, dur_smooth flattens the pmf ---")
for s in [0.05, 1.0, 20.0, 200.0, 2000.0]:
    row(f"hist smooth={s} w=1.5", R.evaluate(replace(
        base, use_hsmm=True, dur_mode="hist", dur_smooth=s, dur_w=1.5)))

print("\n--- em_mode / adaptive_gate under HSMM (nb, w=1.5, Dmax=45) ---")
H = replace(base, use_hsmm=True, dur_mode="nb", dur_w=1.5, gate_w=3.0,
            rem_smooth_alpha=0.0)
for em in ("gate_prob", "blend"):
    for ag in (False, True):
        for gw in ([1.5, 3.0, 5.0] if em == "gate_prob" else [0.3, 0.6, 1.0, 1.6]):
            row(f"{em} ag={ag} gate_w={gw}",
                R.evaluate(replace(H, em_mode=em, adaptive_gate=ag, gate_w=gw)))

print("\n--- same emission variants under PLAIN VITERBI (control) ---")
for em in ("blend",):
    for ag in (False, True):
        for gw in [0.3, 0.6, 1.0, 1.6]:
            row(f"viterbi {em} ag={ag} gw={gw}",
                R.evaluate(replace(base, em_mode=em, adaptive_gate=ag, gate_w=gw)))

print(f"\nelapsed {time.time()-t0:.0f}s")
