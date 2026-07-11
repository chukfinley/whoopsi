#!/usr/bin/env python3
"""
Fast Strain Parameter Optimizer - Simplified version

Quick optimization of strain parameters with reduced iterations.
"""

import sys
import math
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from data.db_loader import load_from_db


WHOOP_ZONES = [(0, 108), (109, 135), (136, 149), (150, 162), (163, 176), (177, 189)]


def compute_strain(day_df, total_samples, zone_weights, k, c, coverage_cap):
    hr = day_df["hr"].values
    valid_hr = hr[hr > 30]
    if len(valid_hr) == 0:
        return 0.0

    coverage = len(valid_hr) / total_samples if total_samples > 0 else 1.0
    scale = min(coverage_cap, 1.0 / coverage) if coverage > 0.1 else 1.0

    load = 0.0
    for zi, (lo, hi) in enumerate(WHOOP_ZONES):
        minutes_in_zone = np.sum((valid_hr >= lo) & (valid_hr <= hi)) / 60.0
        load += minutes_in_zone * zone_weights[zi]

    load *= scale

    if load <= 0:
        return 0.0
    strain = k * math.log(1 + load / c)
    return min(21.0, round(strain, 1))


def main():
    print("=" * 70)
    print("  FAST STRAIN PARAMETER OPTIMIZER")
    print("=" * 70)

    # Load data
    print("\nLoading data...")
    df = load_from_db()

    days = sorted(df["date"].unique())
    day_data = {}
    for day in days:
        day_df = df[df["date"] == day]
        if len(day_df) >= 100:
            day_data[str(day)] = {"day_df": day_df, "n_samples": len(day_df)}

    print(f"  Loaded {len(day_data)} days with sensor data")

    # Load strain GT
    official_file = Path(__file__).parent / "data" / "raw" / "whoop_official.json"
    strain_gt = {}
    with open(official_file) as f:
        data = json.load(f)
    for date_str, day in data.items():
        if day.get("strain") and day["strain"] != "--":
            try:
                strain_gt[date_str] = float(day["strain"])
            except:
                pass

    print(f"  Loaded {len(strain_gt)} days with strain GT")

    overlap = set(day_data.keys()) & set(strain_gt.keys())
    print(f"  Overlapping: {len(overlap)} days")

    if len(overlap) < 5:
        print("ERROR: Not enough data")
        return

    # Current parameters
    current = [0, 1.0, 2.5, 5.0, 10.0, 20.0, 2.32, 6.3, 3.0]

    def compute_mae(params):
        zw = list(params[:6])
        k, c, cap = params[6], params[7], params[8]
        if any(w < 0 for w in zw) or k <= 0 or c <= 0 or cap < 1:
            return 1000.0

        errors = []
        for date, gt in strain_gt.items():
            dd = day_data.get(date)
            if dd:
                pred = compute_strain(dd["day_df"], dd["n_samples"], zw, k, c, cap)
                errors.append(abs(pred - gt))

        return float(np.mean(errors)) if errors else 1000.0

    # Evaluate current
    current_mae = compute_mae(current)
    print(f"\nCurrent MAE: {current_mae:.2f}")

    # Quick per-day breakdown
    print(f"\nPer-day (current params):")
    for date in sorted(overlap)[:10]:
        dd = day_data[date]
        pred = compute_strain(
            dd["day_df"],
            dd["n_samples"],
            current[:6],
            current[6],
            current[7],
            current[8],
        )
        gt = strain_gt[date]
        print(f"  {date}: GT={gt:.1f}, Pred={pred:.1f}, Err={abs(pred - gt):.1f}")

    # Optimize with reduced settings
    print(f"\nOptimizing (maxiter=30, popsize=10)...")

    bounds = [
        (0, 2),
        (0.5, 5),
        (1, 10),
        (2, 20),
        (5, 40),
        (10, 80),  # weights
        (1.0, 8.0),
        (1.0, 25.0),
        (1.5, 5.0),  # k, c, cap
    ]

    result = differential_evolution(
        compute_mae,
        bounds,
        seed=42,
        maxiter=30,
        popsize=10,
        tol=0.01,
        polish=True,
    )

    opt_mae = result.fun
    p = result.x

    print(f"\n" + "=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"\nBefore: MAE = {current_mae:.2f}")
    print(f"After:  MAE = {opt_mae:.2f}")
    print(
        f"Improvement: {current_mae - opt_mae:.2f} ({(current_mae - opt_mae) / current_mae * 100:.1f}%)"
    )

    print(f"\nOptimized parameters:")
    print(f"  Zone weights: [{', '.join([f'{w:.2f}' for w in p[:6]])}]")
    print(f"  k = {p[6]:.2f} (was {current[6]})")
    print(f"  c = {p[7]:.2f} (was {current[7]})")
    print(f"  coverage_cap = {p[8]:.2f} (was {current[8]})")

    # Show weight ratios
    print(f"\nWeight analysis:")
    for i in range(1, 6):
        ratio = p[i] / p[i - 1] if p[i - 1] > 0 else 0
        print(f"  Zone {i} / Zone {i - 1}: {ratio:.2f}x")

    # Save results
    results = {
        "current_mae": float(current_mae),
        "optimized_mae": float(opt_mae),
        "improvement": float(current_mae - opt_mae),
        "improvement_pct": float((current_mae - opt_mae) / current_mae * 100),
        "zone_weights": [float(w) for w in p[:6]],
        "k": float(p[6]),
        "c": float(p[7]),
        "coverage_cap": float(p[8]),
    }

    with open("strain_optimization_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to strain_optimization_results.json")

    # Output code snippet
    print(f"\n" + "=" * 70)
    print("  IMPLEMENTATION")
    print("=" * 70)
    print(f"""
# Optimized strain parameters (MAE {opt_mae:.2f} vs {current_mae:.2f})
ZONE_WEIGHTS_OPT = [{", ".join([f"{w:.2f}" for w in p[:6]])}]
STRAIN_K = {p[6]:.2f}
STRAIN_C = {p[7]:.2f}
COVERAGE_CAP = {p[8]:.2f}
""")


if __name__ == "__main__":
    main()
