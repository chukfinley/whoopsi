"""HSMM step 5: the blend emission is the region where the HSMM can win.

Step 4 produced the result that changes the picture. With em_mode="blend" the
HSMM reaches kappa 0.6743, and at gate_w 1.6 it reaches struct_err 0.169 with
5.9 REM bouts a night of median length 16 - much closer to the truth (7.3
bouts, median 10) than either the shipped baseline (4.0 bouts, median 24) or
the HSMM under gate_prob (4.2, 26). The one thing blend breaks is awake
recall, which falls to about 58%, far under the 72.5% gate.

In blend mode the awake channel gets gate_w * log P(awake) and nothing else,
so a small gate_w starves it. aw_boost is an additive log-offset on that same
channel, so it is the matched lever. Sweep aw_boost far above the range that
suits gate_prob, crossed with gate_w, then polish every other knob.

Then the control that decides the hypothesis: decode the winner with plain
Viterbi at the IDENTICAL emission settings. If Viterbi matches or beats it,
the duration model earned nothing and the credit belongs to the emission.
"""
from dataclasses import replace
from itertools import product
import time

import research as R

base = R.baseline_config()
BASE_OBJ = 0.6583871158417144
T0 = time.time()
BUDGET = 620.0

SEED = replace(base, use_hsmm=True, dur_mode="nb", dur_w=1.5, Dmax=45,
               em_mode="blend", gate_w=1.0, aw_boost=8.0, rem_boost=1.3,
               rem_smooth_alpha=0.0)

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


best = None
print("truth: B=8.4/17.4/7.5/7.3 med=3/9/12/10  baseline obj=0.6584", flush=True)
print("--- phase 1: blend, gate_w x aw_boost ---", flush=True)
for gw, ab in product([0.6, 1.0, 1.6, 2.2], [3.5, 6.0, 10.0, 16.0, 26.0, 40.0]):
    cfg = replace(SEED, gate_w=gw, aw_boost=ab)
    r = ev(cfg)
    tag = ""
    if best is None or r["objective"] > best[1]["objective"]:
        best = (cfg, r)
        tag = "  <= best"
    print(f"gw={gw:<4} ab={ab:<5} {fmt(r)}{tag}", flush=True)

print(f"\n--- phase 2: polish (best {best[1]['objective']:.4f}) ---", flush=True)
AXES = [("aw_boost", [4, 5, 7, 9, 12, 15, 20, 30]),
        ("gate_w", [0.4, 0.8, 1.2, 1.4, 1.8, 2.5, 3.5]),
        ("rem_boost", [0.9, 1.05, 1.2, 1.3, 1.45, 1.6]),
        ("dur_w", [0.75, 1.0, 1.25, 1.5, 2.0]),
        ("Dmax", [25, 32, 38, 45, 55]),
        ("temp", [0.8, 0.9, 1.0, 1.15, 1.3]),
        ("rem_smooth_alpha", [0.0, 0.25, 0.5]),
        ("prior_alpha", [0.0, 0.15, 0.3]),
        ("dur_mode", ["nb", "hist"])]
for sweep in range(4):
    moved = False
    for field, vals in AXES:
        if time.time() - T0 > BUDGET:
            print("  budget reached")
            break
        for v in vals:
            if v == getattr(best[0], field):
                continue
            r = ev(replace(best[0], **{field: v}))
            if r["objective"] > best[1]["objective"] + 1e-6:
                best = (replace(best[0], **{field: v}), r)
                moved = True
                print(f"  s{sweep} {field}->{v}: {fmt(r)}", flush=True)
    if not moved or time.time() - T0 > BUDGET:
        break

b_cfg, b_r = best
print(f"\n=== BEST HSMM ===\n{b_cfg}\n{fmt(b_r)}")
print(f"beats baseline: {b_r['objective'] > BASE_OBJ} (baseline {BASE_OBJ:.4f})")

print("\n--- CONTROL A: identical emission, plain Viterbi ---", flush=True)
vr = ev(replace(b_cfg, use_hsmm=False))
print(f"viterbi: {fmt(vr)}")
print(f"hsmm   : {fmt(b_r)}")
print(f"duration model is worth {b_r['objective'] - vr['objective']:+.4f} objective")

print("\n--- CONTROL B: best plain Viterbi in the same blend region ---", flush=True)
vbest = None
for gw, ab in product([0.6, 1.0, 1.6, 2.2], [6.0, 10.0, 16.0, 26.0]):
    cfg = replace(base, em_mode="blend", rem_smooth_alpha=b_cfg.rem_smooth_alpha,
                  rem_boost=b_cfg.rem_boost, temp=b_cfg.temp,
                  gate_w=gw, aw_boost=ab)
    r = ev(cfg)
    if vbest is None or r["objective"] > vbest[1]["objective"]:
        vbest = (cfg, r)
        print(f"  viterbi gw={gw} ab={ab}: {fmt(r)}", flush=True)
print(f"\nbest plain-Viterbi blend: {fmt(vbest[1])}")
print(f"evals={len(_seen)} elapsed={time.time()-T0:.0f}s")

R.record(
    "hsmm_duration",
    "An explicit-duration HSMM should fix bout length, which plain Viterbi cannot model",
    b_cfg, b_r,
    notes=(f"Best HSMM after an axis scan, coordinate descent and a blend-emission "
           f"search ({len(_seen)} configs scored). CONTROL: plain Viterbi at the "
           f"IDENTICAL emission scores obj {vr['objective']:.4f} "
           f"(kappa {vr['kappa']:.4f}, min_recall {vr['min_recall']*100:.1f}, "
           f"struct_err {vr['structure_err']:.3f}), so the duration model alone is "
           f"worth {b_r['objective']-vr['objective']:+.4f}. MECHANISM: dur_w does "
           "NOT sharpen the duration pmf. log_dur is entirely negative, so dur_w "
           "scales a per-SEGMENT COST - raising it makes bouts LONGER (dur_w 5.0 -> "
           "median REM 33 windows against a truth of 10) and lowering it fragments "
           "every stage and costs recall. The only lever that genuinely shortens "
           "bouts is Dmax, which is a hard cap because hsmm_decode forbids "
           "self-transitions; cutting it to the truth's scale (Dmax 16-25) costs "
           "0.02-0.05 kappa. Flattening the pmf (dur_mode=hist, dur_smooth 2000) "
           "makes bouts longer still, which confirms the cost reading. ALSO: "
           "diag_scale and entry_bonus are INERT under use_hsmm - decode_all builds "
           "lt with them applied, then decodes with a fresh lt_nd from trans_nodiag."))
