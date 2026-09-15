"""wake/light structure, step 2: 4-D coarse grid over the awake+light levers.

Step 1 showed awake recall and light recall trade off directly, and the
min_recall floor (0.725) is the binding constraint. Two levers each raise
kappa on their own: entry_bonus[1]=+0.25 (obj .6604) and diag_scale[0]=0.8
(obj .6606). diag_scale[1]<1 adds the missing light bouts but costs light
recall; entry_bonus[1]>0 pays that back. Search them jointly.
"""
from dataclasses import replace
import itertools, time

import research as R

t0 = time.time()
base = R.baseline_config()
rows = []
for da, ea, dl, el in itertools.product(
        [1.0, 0.8, 0.6, 0.5],
        [-0.5, -0.25, 0.0, 0.25],
        [1.0, 0.7, 0.5, 0.35, 0.25],
        [0.0, 0.25, 0.5, 0.75, 1.0]):
    cfg = replace(base, diag_scale=(da, dl, 1.0, 1.0), entry_bonus=(ea, el, 0.0, 0.0))
    r = R.evaluate(cfg)
    rows.append(((da, ea, dl, el), cfg, r))

rows.sort(key=lambda x: -x[2]["objective"])
print(f"{len(rows)} configs in {time.time()-t0:.1f}s\n")
print("TOP 25 by objective:")
for k, cfg, r in rows[:25]:
    rec = r["recall"]
    print(f"dA={k[0]:<4} eA={k[1]:<5} dL={k[2]:<4} eL={k[3]:<4} | "
          f"obj={r['objective']:.4f} acc={r['acc']*100:.2f} kap={r['kappa']:.4f} "
          f"minrec={r['min_recall']*100:.1f} serr={r['structure_err']:.3f} | "
          f"A/L/D/R={rec['awake']*100:.1f}/{rec['light']*100:.1f}/{rec['deep']*100:.1f}/{rec['rem']*100:.1f} | "
          f"bouts A={r['bouts_pred']['awake']:.1f} L={r['bouts_pred']['light']:.1f} | "
          f"len A={r['median_len_pred']['awake']:.0f} L={r['median_len_pred']['light']:.0f}")

print("\nTOP 10 by structure_err among configs that still beat baseline kappa:")
ok = [x for x in rows if x[2]["kappa"] > 0.6623 and x[2]["min_recall"] >= 0.725]
ok.sort(key=lambda x: x[2]["structure_err"])
for k, cfg, r in ok[:10]:
    rec = r["recall"]
    print(f"dA={k[0]:<4} eA={k[1]:<5} dL={k[2]:<4} eL={k[3]:<4} | "
          f"obj={r['objective']:.4f} kap={r['kappa']:.4f} minrec={r['min_recall']*100:.1f} "
          f"serr={r['structure_err']:.3f} bouts L={r['bouts_pred']['light']:.1f} "
          f"lenL={r['median_len_pred']['light']:.0f}")

best = rows[0]
R.record("wake_light_structure",
         "Light is entered too rarely and both wake and light bouts run too long; "
         "shortening the awake/light self-transitions while paying back light entry "
         "should raise kappa without breaking the min_recall floor.",
         best[1], best[2],
         notes=f"wl_02_grid: 4-D coarse grid (400 configs) over diag_scale[0,1] and "
               f"entry_bonus[0,1]. Best key dA/eA/dL/eL={best[0]}.")
print("\nrecorded best:", best[0], best[2]["objective"])
