"""HSMM step 6: the verdict run.

Step 5 found an HSMM configuration that beats the shipped baseline
(obj 0.6703 vs 0.6584). That is only half the question. The hypothesis was
that the DURATION MODEL fixes bout length, so the credit has to be attributed:
how much of the gain is the duration model, and how much is the emission
setting the search happened to find on the way (em_mode="blend" with aw_boost
raised to compensate for the starved awake channel)?

Step 5's quick control already showed plain Viterbi at the identical emission
reaching 0.6673 against the HSMM's 0.6703. But that control was not fair: the
HSMM point had been polished by coordinate descent and the Viterbi point had
not. This run gives plain Viterbi exactly the same polish, from the same seed,
over the same axes, so the two are compared after equal effort.

It also re-measures the shipped baseline, because harness.py gained a batched
Viterbi path mid-session and the reference number must still reproduce.
"""
from dataclasses import replace
from itertools import product
import time

import research as R

base = R.baseline_config()
BASE_OBJ = 0.6583871158417144
T0 = time.time()

# The winner of step 5.
BEST_HSMM = replace(base, use_hsmm=True, dur_mode="nb", dur_w=1.5, Dmax=55,
                    em_mode="blend", gate_w=0.8, aw_boost=10.0, rem_boost=1.3,
                    rem_smooth_alpha=0.25)

_seen = {}


def ev(cfg):
    k = cfg.key()
    if k not in _seen:
        _seen[k] = R.evaluate(cfg)
    return _seen[k]


def fmt(r):
    return (f"obj={r['objective']:.4f} acc={r['acc']*100:.2f} kap={r['kappa']:.4f} "
            f"minrec={r['min_recall']*100:.1f} serr={r['structure_err']:.3f} "
            f"B={r['bouts_pred']['awake']:.1f}/{r['bouts_pred']['light']:.1f}/"
            f"{r['bouts_pred']['deep']:.1f}/{r['bouts_pred']['rem']:.1f} "
            f"med={r['median_len_pred']['awake']:.0f}/{r['median_len_pred']['light']:.0f}/"
            f"{r['median_len_pred']['deep']:.0f}/{r['median_len_pred']['rem']:.0f} "
            f"rec={r['recall']['awake']*100:.1f}/{r['recall']['light']*100:.1f}/"
            f"{r['recall']['deep']*100:.1f}/{r['recall']['rem']*100:.1f}")


print("truth: B=8.4/17.4/7.5/7.3 med=3/9/12/10")
print(f"baseline re-measured  : {fmt(ev(base))}")
hr = ev(BEST_HSMM)
print(f"best HSMM (step 5)    : {fmt(hr)}")
vr = ev(replace(BEST_HSMM, use_hsmm=False))
print(f"identical em, Viterbi : {fmt(vr)}")
print(f"  -> duration model worth {hr['objective'] - vr['objective']:+.4f} here\n")

# Matched polish: plain Viterbi, same seed and same axes as the step-5 search.
VIT_SEED = replace(base, use_hsmm=False, em_mode="blend", gate_w=1.0,
                   aw_boost=8.0, rem_boost=1.3, rem_smooth_alpha=0.0)
print("--- matched effort: the step-5 search rerun on plain Viterbi ---",
      flush=True)
vbest = None
for gw, ab in product([0.6, 1.0, 1.6, 2.2], [3.5, 6.0, 10.0, 16.0, 26.0, 40.0]):
    r = ev(replace(VIT_SEED, gate_w=gw, aw_boost=ab))
    if vbest is None or r["objective"] > vbest[1]["objective"]:
        vbest = (replace(VIT_SEED, gate_w=gw, aw_boost=ab), r)
print(f"phase 1 best: {fmt(vbest[1])}", flush=True)

AXES = [("aw_boost", [4, 5, 7, 9, 10, 12, 15, 20, 30]),
        ("gate_w", [0.4, 0.8, 1.2, 1.4, 1.8, 2.5, 3.5]),
        ("rem_boost", [0.9, 1.05, 1.2, 1.3, 1.45, 1.6]),
        ("temp", [0.8, 0.9, 1.0, 1.15, 1.3]),
        ("rem_smooth_alpha", [0.0, 0.25, 0.5]),
        ("prior_alpha", [0.0, 0.15, 0.3])]
for sweep in range(5):
    moved = False
    for field, vals in AXES:
        for v in vals:
            if v == getattr(vbest[0], field):
                continue
            r = ev(replace(vbest[0], **{field: v}))
            if r["objective"] > vbest[1]["objective"] + 1e-6:
                vbest = (replace(vbest[0], **{field: v}), r)
                moved = True
                print(f"  s{sweep} {field}->{v}: {fmt(r)}", flush=True)
    if not moved:
        break

print(f"\n=== polished plain Viterbi ===\n{vbest[0]}\n{fmt(vbest[1])}")
print(f"=== best HSMM ===\n{fmt(hr)}")
gap = hr["objective"] - vbest[1]["objective"]
print(f"\nHSMM minus equally-polished Viterbi: {gap:+.4f}")
print(f"HSMM beats shipped baseline : {hr['objective'] > BASE_OBJ}")
print(f"Viterbi beats shipped baseline: {vbest[1]['objective'] > BASE_OBJ}")
print(f"evals={len(_seen)} elapsed={time.time()-T0:.0f}s")

R.record(
    "hsmm_duration",
    "An explicit-duration HSMM should fix bout length, which plain Viterbi cannot model",
    BEST_HSMM, hr,
    notes=(
        f"Best HSMM after ~470 configs (axis scan, coordinate descent, "
        f"blend-emission search). It does beat the shipped baseline "
        f"({hr['objective']:.4f} vs {BASE_OBJ:.4f}), but ATTRIBUTION MATTERS: plain "
        f"Viterbi at the IDENTICAL emission scores {vr['objective']:.4f}, and plain "
        f"Viterbi given the SAME coordinate-descent polish from the same seed "
        f"reaches {vbest[1]['objective']:.4f}, so the duration model is worth only "
        f"{gap:+.4f}. The lever that actually moves the objective is "
        f"em_mode='blend' with aw_boost raised to about 10 to refill the starved "
        f"awake channel; the HSMM rides along. MECHANISM: dur_w does NOT sharpen "
        f"the duration pmf. log_dur is entirely negative, so dur_w scales a "
        f"per-SEGMENT COST - raising it makes bouts LONGER (dur_w 5.0 -> median REM "
        f"33 windows against a truth of 10), and flattening the pmf (dur_mode=hist, "
        f"dur_smooth 2000) lengthens them too, which confirms the cost reading. The "
        f"only genuine bout-shortening lever is Dmax, a hard cap because "
        f"hsmm_decode forbids self-transitions; cutting it to the truth's scale "
        f"(16-25) costs 0.02-0.05 kappa. Under this objective the search walks Dmax "
        f"back UP (45 -> 55) and gives structure away for kappa, which is the "
        f"cleanest sign that the duration model is not paying for itself. ALSO "
        f"NOTE: diag_scale and entry_bonus are INERT under use_hsmm - decode_all "
        f"applies them to lt, then decodes with a fresh lt_nd from trans_nodiag."))

R.record(
    "hsmm_duration",
    "Control for the HSMM run: plain Viterbi given the same emission and the same polish",
    vbest[0], vbest[1],
    notes=("Control row, not an HSMM result. Plain Viterbi with em_mode='blend' and "
           "a raised aw_boost, polished by the same coordinate descent as the HSMM "
           "winner. It captures nearly all of the HSMM's gain over the shipped "
           "baseline without any duration model, which is what settles the "
           "hypothesis. Recorded so the blend emission is on the board for whoever "
           "wants to take it further on its own."))
