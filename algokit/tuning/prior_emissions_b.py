"""Stage B: blend mode has the best kappa (0.6806 vs 0.6623) AND the best bout
structure (0.20 vs 0.264), but min_recall collapses to 60%. In blend the awake
channel only gets gate_w*log(pa) of gate evidence, and aw_boost=3.5 was fitted
for gate_prob, where the gate carries far more authority. Hypothesis: raising
aw_boost/rem_boost restores the weakest stage without giving back the kappa.
"""
from dataclasses import replace

import research as R

base = R.baseline_config()
best = None
rows = []
for gw in [0.25, 0.4, 0.6, 0.8, 1.0]:
    for awb in [3.5, 6, 9, 12, 16, 22, 30, 45]:
        for rb in [1.0, 1.3, 1.8, 2.5]:
            cfg = replace(base, em_mode="blend", adaptive_gate=False,
                          gate_w=gw, aw_boost=awb, rem_boost=rb)
            r = R.evaluate(cfg)
            rows.append((cfg, r))
            if best is None or r["objective"] > best[1]["objective"]:
                best = (cfg, r)
                print(f"NEW BEST gw={gw} awb={awb} remb={rb} acc={r['acc']*100:.2f} "
                      f"k={r['kappa']:.4f} minr={r['min_recall']*100:.1f} "
                      f"st={r['structure_err']:.3f} obj={r['objective']:.4f} "
                      f"rec={ {k: round(v,3) for k,v in r['recall'].items()} }")

ok = [(c, r) for c, r in rows if r["min_recall"] >= 0.725]
print(f"\n{len(ok)}/{len(rows)} configs pass the min_recall gate")
ok.sort(key=lambda t: -t[1]["objective"])
for c, r in ok[:12]:
    print(f"gw={c.gate_w:<5} awb={c.aw_boost:<5} remb={c.rem_boost:<4} "
          f"acc={r['acc']*100:.2f} k={r['kappa']:.4f} minr={r['min_recall']*100:.1f} "
          f"st={r['structure_err']:.3f} obj={r['objective']:.4f}")
c, r = best
print(f"\nBEST: {c}\n  {r['objective']:.4f} vs baseline 0.6584")
