"""Can we have the joint winner's agreement AND the structure fix?

The joint search found a configuration that beats baseline on every stage
(min_recall 74.0 -> 74.6) but leaves the hypnogram shape alone (REM 4.6 bouts
against a truth of 7.3). A separate configuration halves the structure error
but only matches baseline agreement. This searches the joint winner's
neighbourhood for a point that does both, under a hard floor: no stage may fall
below the baseline's recall.
"""
import dataclasses
import itertools
import json

import numpy as np

import research as R
from harness import Config

base = R.baseline_config()
b = R.evaluate(base)
BR = dict(b["recall"])

JOINT = Config(
    gate_w=1.0095, temp=1.1866, prior_alpha=0.0, adaptive_gate=False,
    em_mode="blend", aw_boost=5.7182, rem_boost=0.7915, rem_smooth_alpha=0.3147,
    diag_scale=(2.200, 0.3135, 0.3095, 0.5501),
    entry_bonus=(1.1921, -1.1354, 0.8177, 0.1900))

j = R.evaluate(JOINT)
print(f"joint winner: acc={j['acc']*100:.2f} kappa={j['kappa']:.4f} "
      f"minrec={j['min_recall']*100:.1f} struct={j['structure_err']:.3f} "
      f"remBouts={j['bouts_pred']['rem']:.2f}")
print("baseline recalls:", {k: round(v * 100, 1) for k, v in BR.items()})
print("\nfloor: every stage >= baseline. ranking: kappa first, then structure\n")

best_k = best_s = None
n = ok = 0
# push REM and light entry/dwell around the joint winner; keep the rest
for eR in (0.19, 0.8, 1.4, 2.0, 2.6):
    for dR in (0.55, 0.8, 1.2, 1.8, 2.5):
        for eL in (-1.14, -0.6, 0.0, 0.6):
            for dL in (0.31, 0.5, 0.75):
                for rb in (0.79, 1.1, 1.5):
                    cfg = dataclasses.replace(
                        JOINT, rem_boost=rb,
                        diag_scale=(2.200, dL, 0.3095, dR),
                        entry_bonus=(1.1921, eL, 0.8177, eR))
                    r = R.evaluate(cfg)
                    n += 1
                    if any(r["recall"][k] < BR[k] - 0.001 for k in BR):
                        continue
                    ok += 1
                    if best_k is None or r["kappa"] > best_k[1]["kappa"]:
                        best_k = (cfg, r)
                    if best_s is None or r["structure_err"] < best_s[1]["structure_err"]:
                        best_s = (cfg, r)
                        print(f"  struct={r['structure_err']:.3f} kappa={r['kappa']:.4f} "
                              f"acc={r['acc']*100:.2f} minrec={r['min_recall']*100:.1f} "
                              f"remBouts={r['bouts_pred']['rem']:.2f} "
                              f"(eR={eR} dR={dR} eL={eL} dL={dL} rb={rb})")

print(f"\nevaluated {n}, {ok} keep every stage at or above baseline")
for label, pick in (("best kappa", best_k), ("best structure", best_s)):
    if not pick:
        continue
    cfg, r = pick
    print(f"\n{label}: acc={r['acc']*100:.2f} kappa={r['kappa']:.4f} "
          f"minrec={r['min_recall']*100:.1f} struct={r['structure_err']:.3f}")
    for k in ("awake", "light", "deep", "rem"):
        print(f"   {k:<6} {r['recall'][k]*100:5.1f}%  (base {BR[k]*100:5.1f}%)  "
              f"{(r['recall'][k]-BR[k])*100:+.2f}   bouts {r['bouts_pred'][k]:5.2f} / {r['bouts_truth'][k]:.2f}")

if best_s:
    cfg, r = best_s
    R.record("combined_final",
             "Joint winner's neighbourhood searched for structure, under a hard "
             "floor that no stage may fall below baseline recall",
             cfg, r,
             f"{ok} of {n} configurations keep every stage at or above baseline.")
    out = {k: (list(v) if isinstance(v, tuple) else v)
           for k, v in dataclasses.asdict(cfg).items()}
    json.dump(out, open("best_config_combined.json", "w"), indent=1)
    print("\nrecorded, wrote best_config_combined.json")
