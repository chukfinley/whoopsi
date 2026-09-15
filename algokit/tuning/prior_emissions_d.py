"""Stage D: fine local search around the blend optimum (gate_w ~0.7, aw_boost ~8),
with a second column that asks for a *safe* variant — one whose weakest stage
stays at or above the baseline's 74.0%, not just above the 72.5% gate.
"""
from dataclasses import replace, asdict
import research as R

base = R.baseline_config()
rows = []
for gw in [0.45, 0.55, 0.65, 0.7, 0.75, 0.85, 0.95]:
    for awb in [6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 10.0]:
        for rbst in [1.0, 1.15, 1.3, 1.45, 1.6]:
            cfg = replace(base, em_mode="blend", adaptive_gate=False, temp=1.0,
                          gate_w=gw, aw_boost=awb, rem_boost=rbst)
            rows.append((cfg, R.evaluate(cfg)))

rows.sort(key=lambda t: -t[1]["objective"])
print("--- top by objective ---")
for c, r in rows[:10]:
    print(f"gw={c.gate_w:<5} awb={c.aw_boost:<5} remb={c.rem_boost:<5} "
          f"acc={r['acc']*100:.2f} k={r['kappa']:.4f} minr={r['min_recall']*100:.1f} "
          f"st={r['structure_err']:.3f} obj={r['objective']:.4f}")

safe = [(c, r) for c, r in rows if r["min_recall"] >= 0.740]
print(f"\n--- top with min_recall >= baseline 74.0% ({len(safe)} of {len(rows)}) ---")
for c, r in safe[:10]:
    print(f"gw={c.gate_w:<5} awb={c.aw_boost:<5} remb={c.rem_boost:<5} "
          f"acc={r['acc']*100:.2f} k={r['kappa']:.4f} minr={r['min_recall']*100:.1f} "
          f"st={r['structure_err']:.3f} obj={r['objective']:.4f}")

for tag, lst in (("best", rows), ("safe", safe)):
    if lst:
        c, r = lst[0]
        print(f"\n{tag.upper()} {asdict(c)}")
        print(f"  recall={ {k: round(v,3) for k,v in r['recall'].items()} }")
        print(f"  bouts_pred={ {k: round(v,2) for k,v in r['bouts_pred'].items()} }")
