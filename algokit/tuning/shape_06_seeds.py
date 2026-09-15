"""Is the core8_out_hour gain real, or is it seed noise?

core8_out_hour beat the +-8 reference by +0.46pp accuracy and +0.0042 kappa.
That is small enough that it has to be checked against the run-to-run spread
before it is called a win, so both shapes are re-scored at three seeds.

Run bounded: OMP_NUM_THREADS=2 python3 -u shape_06_seeds.py
"""
import statistics

import ctx_lib as C
from shape_lib import run

H = "A +0.0042 kappa gain must clear the seed-to-seed spread before it counts as a win."

core8 = list(range(-8, 9))
SHAPES = {
    "ref_dense8": core8,
    "core8_out_hour": core8 + [-60, -40, -25, -16, 16, 25, 40, 60],
}

acc, kap, mrec = {}, {}, {}
for name, offs in SHAPES.items():
    acc[name], kap[name], mrec[name] = [], [], []
    for seed in (0, 1, 2):
        r = run(f"{name}_seed{seed}", offs, H, f"Seed {seed} of the stability check.",
                model_kwargs={"random_state": seed})
        acc[name].append(r["acc"])
        kap[name].append(r["kappa"])
        mrec[name].append(r["min_recall"])

print("\n=== seed stability ===")
for name in SHAPES:
    print(f"{name:<16} acc {statistics.mean(acc[name])*100:.2f} "
          f"+-{statistics.pstdev(acc[name])*100:.2f}   "
          f"kappa {statistics.mean(kap[name]):.4f} "
          f"+-{statistics.pstdev(kap[name]):.4f}   "
          f"min_recall {statistics.mean(mrec[name])*100:.1f} "
          f"+-{statistics.pstdev(mrec[name])*100:.1f}")

d_acc = statistics.mean(acc["core8_out_hour"]) - statistics.mean(acc["ref_dense8"])
d_kap = statistics.mean(kap["core8_out_hour"]) - statistics.mean(kap["ref_dense8"])
d_mr = statistics.mean(mrec["core8_out_hour"]) - statistics.mean(mrec["ref_dense8"])
spread = max(statistics.pstdev(kap[n]) for n in SHAPES)
print(f"\ncore8_out_hour - ref: acc {d_acc*100:+.2f}pp  kappa {d_kap:+.4f}  "
      f"min_recall {d_mr*100:+.1f}pp")
print(f"largest per-shape kappa spread across seeds: {spread:.4f}")
print("VERDICT:", "gain clears the seed spread" if d_kap > 2 * spread
      else "gain is INSIDE the seed spread - not a real win")

C.record("shape:seed_stability", H,
         {"delta_acc": d_acc, "delta_kappa": d_kap, "delta_min_recall": d_mr,
          "max_kappa_seed_spread": spread,
          "acc": acc, "kappa": kap, "min_recall": mrec},
         {"shapes": {k: v for k, v in SHAPES.items()}, "seeds": [0, 1, 2]},
         "Three-seed check of the one shape that beat the +-8 reference.")
