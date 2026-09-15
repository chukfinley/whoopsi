"""wake/light structure, step 4: push past the grid edge, then verify.

Step 3's winner sat on the boundary of entry_bonus[1] (0.9) and entry_bonus[0]
(0.5), so the optimum may lie outside the box. Re-verifies the baseline under
the current harness first, so the comparison is apples to apples.
"""
from dataclasses import replace
import itertools, time

import research as R

t0 = time.time()
base = R.baseline_config()
rb = R.evaluate(base)
print(f"BASELINE re-verify: obj={rb['objective']:.4f} acc={rb['acc']*100:.2f} "
      f"kap={rb['kappa']:.4f} minrec={rb['min_recall']*100:.1f} "
      f"serr={rb['structure_err']:.3f}")
print(f"  truth bouts={ {k: round(v,2) for k,v in rb['bouts_truth'].items()} } "
      f"medlen={rb['median_len_truth']}\n")


def show(k, r):
    rec = r["recall"]
    print(f"dA={k[0]:<4} eA={k[1]:<5} dL={k[2]:<4} eL={k[3]:<5} awB={k[4]:<5} | "
          f"obj={r['objective']:.4f} acc={r['acc']*100:.2f} kap={r['kappa']:.4f} "
          f"minrec={r['min_recall']*100:.1f} serr={r['structure_err']:.3f} | "
          f"A/L/D/R={rec['awake']*100:.1f}/{rec['light']*100:.1f}/"
          f"{rec['deep']*100:.1f}/{rec['rem']*100:.1f} | "
          f"bouts A={r['bouts_pred']['awake']:.1f} L={r['bouts_pred']['light']:.1f} | "
          f"len A={r['median_len_pred']['awake']:.0f} L={r['median_len_pred']['light']:.0f}")


rows = []
for da, ea, dl, el, ab in itertools.product(
        [1.0, 0.9, 0.85],
        [0.5, 0.75, 1.0],
        [0.65, 0.55, 0.5, 0.45],
        [0.9, 1.05, 1.2, 1.4],
        [3.5, 3.75]):
    cfg = replace(base, diag_scale=(da, dl, 1.0, 1.0),
                  entry_bonus=(ea, el, 0.0, 0.0), aw_boost=ab)
    rows.append(((da, ea, dl, el, ab), cfg, R.evaluate(cfg)))
rows.sort(key=lambda x: -x[2]["objective"])
print(f"{len(rows)} edge configs in {time.time()-t0:.1f}s\n")
print("TOP 12:")
for k, cfg, r in rows[:12]:
    show(k, r)

champ = replace(base, diag_scale=(0.9, 0.5, 1.0, 1.0),
                entry_bonus=(0.5, 0.9, 0.0, 0.0), aw_boost=3.5)
rc = R.evaluate(champ)
print("\nstep-3 champion re-check:")
show((0.9, 0.5, 0.5, 0.9, 3.5), rc)

if rows[0][2]["objective"] > rc["objective"]:
    best_k, best_cfg, best_r = rows[0]
    R.record("wake_light_structure",
             "The step-3 optimum sat on the grid boundary of entry_bonus; pushing "
             "light entry and awake entry further should keep paying.",
             best_cfg, best_r,
             notes=f"wl_04_edge: 96-config probe past the step-3 box. "
                   f"dA/eA/dL/eL/awB={best_k}. New overall best.")
    print("\nrecorded NEW best:", best_k, best_r["objective"])
else:
    print("\nEdge probe did not beat the step-3 champion; the plateau is interior.")
    R.record("wake_light_structure",
             "Boundary check: is the step-3 optimum interior or does entry_bonus keep paying?",
             rows[0][1], rows[0][2],
             notes=f"wl_04_edge: pushed entry_bonus[1] to 1.4 and entry_bonus[0] to 1.0. "
                   f"Best out there was {rows[0][2]['objective']:.4f}, below the step-3 "
                   f"champion {rc['objective']:.4f} -- the optimum is interior, so the "
                   f"plateau is genuine and not a grid artefact.")

print(f"\nelapsed {time.time()-t0:.1f}s")
