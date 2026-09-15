"""Step 1+2: reproduce baseline, then sweep prior_alpha alone.

Hypothesis: the positional prior is fitted and loaded but switched off
(prior_alpha=0). Sleep stages are strongly position-dependent, so turning it
on should be free kappa.
"""
from dataclasses import replace

import research as R
from harness import Config

base = R.baseline_config()
print("baseline config:", base)
rb = R.evaluate(base)
print(f"BASELINE acc={rb['acc']*100:.2f} kappa={rb['kappa']:.4f} "
      f"min_rec={rb['min_recall']*100:.1f} struct={rb['structure_err']:.3f} "
      f"obj={rb['objective']:.4f}")
print("  recall:", {k: round(v, 3) for k, v in rb['recall'].items()})
print("  bouts pred:", {k: round(v, 2) for k, v in rb['bouts_pred'].items()})
print("  bouts truth:", {k: round(v, 2) for k, v in rb['bouts_truth'].items()})
print()

rows = []
for a in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9,
          1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]:
    cfg = replace(base, prior_alpha=a)
    r = R.evaluate(cfg)
    rows.append((a, r))
    print(f"prior_alpha={a:<5} acc={r['acc']*100:.2f} kappa={r['kappa']:.4f} "
          f"min_rec={r['min_recall']*100:.1f} struct={r['structure_err']:.3f} "
          f"obj={r['objective']:.4f}"
          + ("  <-- gated" if r['min_recall'] < 0.725 else ""))

best_a, best_r = max(rows, key=lambda t: t[1]["objective"])
print(f"\nbest prior_alpha={best_a} obj={best_r['objective']:.4f} "
      f"(baseline {rb['objective']:.4f}, delta {best_r['objective']-rb['objective']:+.4f})")
print("  recall:", {k: round(v, 3) for k, v in best_r['recall'].items()})
