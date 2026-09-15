"""wake/light structure, step 5: consolidate and check how fragile the win is.

Every winner from steps 2-4 sits at min_recall ~72.5, and the hard gate is at
0.7396 - 0.015 = 0.7246. The optimiser is spending the entire allowed awake
budget, so the headline config is one rounding away from a 1.0 penalty. This
step prints the three candidates side by side and measures how much objective
a safety margin costs.
"""
from dataclasses import asdict, replace

import research as R

base = R.baseline_config()
CHAMP = replace(base, diag_scale=(0.85, 0.5, 1.0, 1.0),
                entry_bonus=(0.5, 1.05, 0.0, 0.0), aw_boost=3.75)
SAFE = replace(base, diag_scale=(1.0, 0.6, 1.0, 1.0),
               entry_bonus=(0.5, 0.9, 0.0, 0.0), aw_boost=3.75)

FLOOR = 0.7396 - 0.015
print(f"hard min_recall gate = {FLOOR:.4f}\n")

for tag, cfg in (("baseline", base), ("champion", CHAMP), ("safe", SAFE)):
    r = R.evaluate(cfg)
    rec, bp, bt = r["recall"], r["bouts_pred"], r["bouts_truth"]
    lp, lt = r["median_len_pred"], r["median_len_truth"]
    print(f"== {tag} ==")
    print(f"   acc={r['acc']*100:.2f}  kappa={r['kappa']:.4f}  "
          f"min_recall={r['min_recall']*100:.2f}  struct_err={r['structure_err']:.3f}  "
          f"obj={r['objective']:.4f}  margin_over_gate={(r['min_recall']-FLOOR)*100:+.2f}pp")
    print(f"   recall  awake={rec['awake']*100:.1f} light={rec['light']*100:.1f} "
          f"deep={rec['deep']*100:.1f} rem={rec['rem']*100:.1f}")
    print(f"   bouts   awake {bp['awake']:.1f} vs {bt['awake']:.1f} | "
          f"light {bp['light']:.1f} vs {bt['light']:.1f} | "
          f"deep {bp['deep']:.1f} vs {bt['deep']:.1f} | "
          f"rem {bp['rem']:.1f} vs {bt['rem']:.1f}   (pred vs truth)")
    print(f"   medlen  awake {lp['awake']:.0f} vs {lt['awake']:.0f} | "
          f"light {lp['light']:.0f} vs {lt['light']:.0f}")
    print(f"   config  {asdict(cfg)}\n")

# How much objective does a real safety margin cost? Walk awake entry down.
print("cost of a min_recall safety margin (champion, entry_bonus[0] walked down):")
for ea in [0.5, 0.25, 0.0, -0.25, -0.5]:
    r = R.evaluate(replace(CHAMP, entry_bonus=(ea, 1.05, 0.0, 0.0)))
    print(f"  eA={ea:<5} obj={r['objective']:.4f} kap={r['kappa']:.4f} "
          f"minrec={r['min_recall']*100:.2f} (margin {(r['min_recall']-FLOOR)*100:+.2f}pp) "
          f"awakeRec={r['recall']['awake']*100:.1f} lightRec={r['recall']['light']*100:.1f}")

rc = R.evaluate(CHAMP)
R.record("wake_light_structure",
         "Light is the weakest stage because it is entered far too rarely (11.5 bouts/night "
         "vs 17.4) and its bouts run too long (median 12 vs 9); shortening the light "
         "self-transition while paying the light entry back, and letting awake recall fall "
         "to the allowed floor, should raise kappa and fix the bout shape.",
         CHAMP, rc,
         notes="wl_05_final: FINAL champion of the wake_light_structure line. "
               "obj 0.6584 -> 0.6691, kappa 0.6623 -> 0.6731, acc 77.28 -> 78.15. "
               "Light bouts 11.5 -> 14.1 (truth 17.4) and median light bout 12 -> 10 "
               "(truth 9); awake median bout 5 -> 4 (truth 3). Deep and REM recall both "
               "RISE (86.4 -> 86.6, 77.1 -> 78.1), so the light gain is taken from awake "
               "alone, not from deep or REM. entry_bonus[1] is the lever that matters; "
               "diag_scale[1] alone trades light recall away and needs the entry bonus to "
               "pay it back. CAVEAT: min_recall 72.5 leaves only +0.04pp over the 0.7246 "
               "hard gate -- the win is real but sits on the cliff edge. A margin of "
               "roughly 1pp costs about 0.002 objective (see the walk in this script).")
