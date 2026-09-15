"""Search with REM protected.

The kappa-optimal configuration buys light recall by giving up 2.07pp of REM.
On a dataset that is 49% light and 20% REM the scoreboard rewards that trade,
but REM is the stage whose errors are visible in the hypnogram — long purple
blocks where Whoop has several short ones. So this search refuses it: REM recall
may not fall below baseline, and among what survives it maximises kappa.
"""
import dataclasses
import itertools
import json

import research as R

base = R.baseline_config()
b = R.evaluate(base)
BR = dict(b["recall"])
print("baseline:", {k: round(v * 100, 1) for k, v in BR.items()},
      f"acc {b['acc']*100:.2f} kappa {b['kappa']:.4f}")
print("constraint: rem >= baseline, and no stage more than 0.5pp below baseline\n")

best = None
n = ok = 0
grid = itertools.product(
    (0.3, 0.45, 0.6, 0.8, 1.2, 2.0, 4.0),      # gate_w
    ("blend", "gate_prob"),                      # em_mode
    (3.5, 5.0, 6.5, 8.0, 10.0),                  # aw_boost
    (1.1, 1.3, 1.6, 2.0, 2.5),                   # rem_boost
    (0.0, 0.15, 0.25, 0.4, 0.5),                 # rem_smooth_alpha
    (0.0, 0.3, 0.6),                             # entry_bonus rem
    (1.0, 0.85, 0.7),                            # diag_scale rem
)
for gw, em, aw, rb, rs, eR, dR in grid:
    cfg = dataclasses.replace(base, gate_w=gw, em_mode=em, aw_boost=aw,
                              rem_boost=rb, rem_smooth_alpha=rs,
                              entry_bonus=(0.0, 0.0, 0.0, eR),
                              diag_scale=(1.0, 1.0, 1.0, dR))
    r = R.evaluate(cfg)
    n += 1
    if r["recall"]["rem"] < BR["rem"]:
        continue
    if any(r["recall"][k] < BR[k] - 0.005 for k in BR):
        continue
    ok += 1
    if best is None or r["kappa"] > best[1]["kappa"]:
        best = (cfg, r)
        print(f"  gw={gw} em={em} aw={aw} rb={rb} rs={rs} eR={eR} dR={dR}: "
              f"acc={r['acc']*100:.2f} kappa={r['kappa']:.4f} "
              f"rem={r['recall']['rem']*100:.1f} remBouts={r['bouts_pred']['rem']:.1f} "
              f"struct={r['structure_err']:.3f}")

print(f"\nevaluated {n}, {ok} satisfy the REM constraint")
if best:
    cfg, r = best
    print(f"\nREM-SAFE BEST  acc={r['acc']*100:.2f} (base {b['acc']*100:.2f})  "
          f"kappa={r['kappa']:.4f} (base {b['kappa']:.4f})")
    for k in ("awake", "light", "deep", "rem"):
        print(f"   {k:<6} {r['recall'][k]*100:5.1f}%  (base {BR[k]*100:5.1f}%)  "
              f"{(r['recall'][k]-BR[k])*100:+.2f}")
    R.record("rem_protected",
             "Maximise kappa while REM recall may not fall below baseline and no "
             "stage may drop more than 0.5pp — because REM is the stage whose "
             "errors are visible in the hypnogram",
             cfg, r, f"{ok} of {n} configurations satisfy the constraint.")
    out = {k: (list(v) if isinstance(v, tuple) else v)
           for k, v in dataclasses.asdict(cfg).items()}
    json.dump(out, open("best_config_rem.json", "w"), indent=1)
    print("  recorded, wrote best_config_rem.json")
else:
    print("\nnothing satisfies the constraint — the baseline is already the REM optimum")
