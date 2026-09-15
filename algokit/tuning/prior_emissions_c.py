"""Stage C: refine the blend optimum, then layer temp, rem_smooth_alpha and the
positional prior on top of it. prior_alpha was near-useless on the shipped
gate_prob config; test whether it is worth anything once the emissions change.
"""
from dataclasses import replace, asdict

import research as R

base = R.baseline_config()
rb = R.evaluate(base)
cand = replace(base, em_mode="blend", gate_w=1.0, aw_boost=9.0, rem_boost=1.0)


def show(tag, cfg, r):
    print(f"{tag:34s} acc={r['acc']*100:.2f} k={r['kappa']:.4f} "
          f"minr={r['min_recall']*100:.1f} st={r['structure_err']:.3f} "
          f"obj={r['objective']:.4f}")


print("--- grid: gate_w x aw_boost x rem_boost (blend, temp=1) ---")
rows = []
for gw in [0.7, 0.9, 1.0, 1.2, 1.4, 1.7, 2.0]:
    for awb in [7, 8, 9, 10, 11, 13]:
        for rbst in [0.9, 1.0, 1.15, 1.3, 1.5]:
            cfg = replace(cand, gate_w=gw, aw_boost=awb, rem_boost=rbst)
            rows.append((cfg, R.evaluate(cfg)))
rows.sort(key=lambda t: -t[1]["objective"])
for c, r in rows[:8]:
    show(f"gw={c.gate_w} awb={c.aw_boost} remb={c.rem_boost}", c, r)
top = [c for c, _ in rows[:5]]

print("\n--- temp on the top 5 ---")
trows = []
for c in top:
    for temp in [0.7, 0.8, 0.9, 1.0, 1.1, 1.25]:
        cfg = replace(c, temp=temp)
        trows.append((cfg, R.evaluate(cfg)))
trows.sort(key=lambda t: -t[1]["objective"])
for c, r in trows[:8]:
    show(f"gw={c.gate_w} awb={c.aw_boost} remb={c.rem_boost} T={c.temp}", c, r)

bestc, bestr = trows[0]
print("\n--- rem_smooth_alpha x prior_alpha on the leader ---")
frows = []
for rs in [0.0, 0.25, 0.4, 0.5, 0.65, 0.8, 1.0]:
    for pa in [0.0, 0.05, 0.1, 0.2, 0.35, 0.5]:
        cfg = replace(bestc, rem_smooth_alpha=rs, prior_alpha=pa)
        frows.append((cfg, R.evaluate(cfg)))
frows.sort(key=lambda t: -t[1]["objective"])
for c, r in frows[:10]:
    show(f"rs={c.rem_smooth_alpha} prior_alpha={c.prior_alpha}", c, r)

fc, fr = frows[0]
print(f"\nFINAL {asdict(fc)}")
print(f"  acc={fr['acc']*100:.2f} kappa={fr['kappa']:.4f} minr={fr['min_recall']*100:.1f} "
      f"struct={fr['structure_err']:.3f} obj={fr['objective']:.4f} "
      f"(baseline {rb['objective']:.4f})")
print("  recall:", {k: round(v, 3) for k, v in fr['recall'].items()})
print("  bouts pred:", {k: round(v, 2) for k, v in fr['bouts_pred'].items()})
print("  bouts truth:", {k: round(v, 2) for k, v in fr['bouts_truth'].items()})
