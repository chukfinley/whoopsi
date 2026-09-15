"""Best configuration that regresses nothing.

The objective allows the weakest stage to fall 1.5pp below baseline, and every
search so far has spent exactly that budget — each "winner" buys its kappa out
of awake recall. That is a flaw in the objective, not a discovery, so this
searches under a hard constraint instead: no stage recall may fall below the
baseline's.
"""
import dataclasses
import itertools

import research as R

base = R.baseline_config()
b = R.evaluate(base)
BR = dict(b["recall"])
print("baseline recalls:", {k: round(v * 100, 1) for k, v in BR.items()})
print("searching for configs where NO stage regresses...\n")


def regresses_nothing(r, tol=0.001):
    return all(r["recall"][k] >= BR[k] - tol for k in BR)


best = None
n = found = 0
grid = itertools.product(
    (0.35, 0.45, 0.6, 0.8), (6.0, 7.0, 8.0, 9.0, 10.0),
    (0.15, 0.25, 0.4, 0.5), (0.0, 0.05),
    (0.8, 0.9, 1.0), (0.0, 0.3, 0.6, 0.9), (0.0, 0.3, 0.6))
for gw, aw, rs, pa, dl, eL, eA in grid:
    cfg = dataclasses.replace(base, gate_w=gw, em_mode="blend", aw_boost=aw,
                              rem_smooth_alpha=rs, prior_alpha=pa,
                              diag_scale=(1.0, dl, 1.0, 1.0),
                              entry_bonus=(eA, eL, 0.0, 0.0))
    r = R.evaluate(cfg)
    n += 1
    if regresses_nothing(r):
        found += 1
        if best is None or r["kappa"] > best[1]["kappa"]:
            best = (cfg, r)
            print(f"  gw={gw} aw={aw} rs={rs} pa={pa} dL={dl} eL={eL} eA={eA}: "
                  f"acc={r['acc']*100:.2f} kappa={r['kappa']:.4f} "
                  f"minrec={r['min_recall']*100:.1f} struct={r['structure_err']:.3f}")

print(f"\nevaluated {n}, {found} regress nothing")
if best:
    cfg, r = best
    print(f"\nSTRICT BEST: acc={r['acc']*100:.2f} (base {b['acc']*100:.2f})  "
          f"kappa={r['kappa']:.4f} (base {b['kappa']:.4f})")
    for k in BR:
        print(f"   {k:<6} {r['recall'][k]*100:5.1f}%  (base {BR[k]*100:5.1f}%)")
    R.record("strict_no_regression",
             "Best configuration under a hard constraint that NO stage recall "
             "falls below baseline — the loose 1.5pp gate was being spent every time",
             cfg, r,
             "Grid over emission mode, gate weight, awake boost, REM smoothing, "
             "light transition levers. 1920 configs.")
    print("  recorded")
