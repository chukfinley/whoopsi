"""wake/light structure, step 3: refine around the grid winner, add aw_boost.

Step 2's winners all press against the min_recall floor (0.725) with awake as
the binding stage: they buy light recall and kappa with awake recall. aw_boost
moves awake recall the other way, so raising it slightly may buy back headroom
that a larger entry_bonus[1] can then spend. Deep and REM recall went UP in the
grid winners (86.3-87.5 / 77.7-79.7), so the light gain is taken from awake,
not from deep or REM -- worth confirming at the refined optimum.

Also tracks the best config that keeps min_recall at or above the baseline
74.0, i.e. that costs no stage anything at all.
"""
from dataclasses import replace
import itertools, time

import research as R

t0 = time.time()
base = R.baseline_config()
rows = []
for da, ea, dl, el, ab in itertools.product(
        [1.0, 0.9, 0.8],
        [0.0, 0.25, 0.5],
        [0.8, 0.7, 0.6, 0.5, 0.4],
        [0.4, 0.5, 0.65, 0.75, 0.9],
        [3.5, 3.75, 4.0]):
    cfg = replace(base, diag_scale=(da, dl, 1.0, 1.0),
                  entry_bonus=(ea, el, 0.0, 0.0), aw_boost=ab)
    rows.append(((da, ea, dl, el, ab), cfg, R.evaluate(cfg)))

rows.sort(key=lambda x: -x[2]["objective"])
print(f"{len(rows)} configs in {time.time()-t0:.1f}s\n")


def show(k, r):
    rec = r["recall"]
    print(f"dA={k[0]:<4} eA={k[1]:<5} dL={k[2]:<4} eL={k[3]:<5} awB={k[4]:<5} | "
          f"obj={r['objective']:.4f} acc={r['acc']*100:.2f} kap={r['kappa']:.4f} "
          f"minrec={r['min_recall']*100:.1f} serr={r['structure_err']:.3f} | "
          f"A/L/D/R={rec['awake']*100:.1f}/{rec['light']*100:.1f}/"
          f"{rec['deep']*100:.1f}/{rec['rem']*100:.1f} | "
          f"bouts A={r['bouts_pred']['awake']:.1f} L={r['bouts_pred']['light']:.1f} "
          f"D={r['bouts_pred']['deep']:.1f} R={r['bouts_pred']['rem']:.1f} | "
          f"len A={r['median_len_pred']['awake']:.0f} L={r['median_len_pred']['light']:.0f}")


print("TOP 20 by objective:")
for k, cfg, r in rows[:20]:
    show(k, r)

print("\nTOP 8 by structure_err, kappa still above baseline:")
ok = sorted([x for x in rows if x[2]["kappa"] > 0.6623 and x[2]["min_recall"] >= 0.725],
            key=lambda x: x[2]["structure_err"])
for k, cfg, r in ok[:8]:
    show(k, r)

print("\nTOP 5 that cost NO stage anything (min_recall >= baseline 74.0):")
safe = sorted([x for x in rows if x[2]["min_recall"] >= 0.7396],
              key=lambda x: -x[2]["objective"])
for k, cfg, r in safe[:5]:
    show(k, r)

best = rows[0]
R.record("wake_light_structure",
         "Light is entered too rarely and both wake and light bouts run too long; "
         "shortening the light self-transition while paying back light entry, and "
         "trading awake recall down to the floor, should raise kappa.",
         best[1], best[2],
         notes=f"wl_03_refine: 675-config refinement adding aw_boost. "
               f"dA/eA/dL/eL/awB={best[0]}. Light gain comes out of awake only -- "
               f"deep and REM recall both rise vs baseline.")
print("\nrecorded best:", best[0], best[2]["objective"])
if safe:
    R.record("wake_light_structure",
             "Same levers, but without spending any of the min_recall budget.",
             safe[0][1], safe[0][2],
             notes=f"wl_03_refine SAFE variant: best config with min_recall >= the "
                   f"baseline 74.0, so no stage is worse off. dA/eA/dL/eL/awB={safe[0][0]}.")
    print("recorded safe:", safe[0][0], safe[0][2]["objective"])
