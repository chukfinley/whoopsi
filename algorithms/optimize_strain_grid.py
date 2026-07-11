#!/usr/bin/env python3
"""
Strain Parameter Grid Search - Fast version

Tests specific parameter combinations to find optimal strain formula.
"""

import sys
import math
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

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
    print("  STRAIN PARAMETER GRID SEARCH")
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

    print(f"  {len(day_data)} days with sensor data")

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

    print(f"  {len(strain_gt)} days with strain GT")

    overlap = sorted(set(day_data.keys()) & set(strain_gt.keys()))
    print(f"  {len(overlap)} overlapping days")

    if len(overlap) < 5:
        print("ERROR: Not enough data")
        return

    # Current parameters
    current_weights = [0, 1.0, 2.5, 5.0, 10.0, 20.0]
    current_k = 2.32
    current_c = 6.3
    current_cap = 3.0

    # Test zone weight variations
    weight_configs = [
        ("Current", [0, 1.0, 2.5, 5.0, 10.0, 20.0]),
        ("Linear", [0, 1.0, 3.0, 6.0, 10.0, 15.0]),
        ("Steeper z4-5", [0, 1.0, 2.5, 5.0, 15.0, 35.0]),
        ("Exponential", [0, 1.0, 3.0, 9.0, 27.0, 81.0]),
        ("Equal", [0, 1.0, 2.0, 4.0, 8.0, 16.0]),
        ("High z5", [0, 1.0, 2.5, 5.0, 10.0, 50.0]),
        ("Moderate steep", [0, 1.0, 3.0, 7.0, 15.0, 30.0]),
    ]

    # Test k/c combinations
    k_values = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
    c_values = [3.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0]

    print(
        f"\nTesting {len(weight_configs)} weight configs × {len(k_values)} k × {len(c_values)} c values..."
    )
    print(f"Total combinations: {len(weight_configs) * len(k_values) * len(c_values)}")

    best_mae = float("inf")
    best_config = None
    results = []

    for w_name, w_weights in weight_configs:
        for k in k_values:
            for c in c_values:
                errors = []
                for date in overlap:
                    dd = day_data[date]
                    pred = compute_strain(
                        dd["day_df"], dd["n_samples"], w_weights, k, c, current_cap
                    )
                    gt = strain_gt[date]
                    errors.append(abs(pred - gt))

                mae = np.mean(errors)
                results.append((w_name, w_weights, k, c, mae))

                if mae < best_mae:
                    best_mae = mae
                    best_config = (w_name, w_weights, k, c)

    # Evaluate current
    current_errors = []
    for date in overlap:
        dd = day_data[date]
        pred = compute_strain(
            dd["day_df"],
            dd["n_samples"],
            current_weights,
            current_k,
            current_c,
            current_cap,
        )
        gt = strain_gt[date]
        current_errors.append(abs(pred - gt))
    current_mae = np.mean(current_errors)

    print(f"\n" + "=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"\nCurrent: MAE = {current_mae:.2f}")
    print(f"Best:    MAE = {best_mae:.2f}")
    print(
        f"Improvement: {current_mae - best_mae:.2f} ({(current_mae - best_mae) / current_mae * 100:.1f}%)"
    )

    w_name, w_weights, k, c = best_config
    print(f"\nBest configuration:")
    print(f"  Weight pattern: {w_name}")
    print(f"  Zone weights: {w_weights}")
    print(f"  k = {k}")
    print(f"  c = {c}")

    # Show top 10
    print(f"\nTop 10 configurations:")
    results.sort(key=lambda x: x[4])
    for i, (w_name, w_weights, k, c, mae) in enumerate(results[:10]):
        marker = " ***" if i == 0 else ""
        print(f"  {i + 1}. {w_name:15s} k={k:.1f} c={c:.1f} → MAE={mae:.2f}{marker}")

    # Per-day breakdown for best
    print(f"\nPer-day breakdown (BEST config):")
    print(f"  {'Date':>12} │ {'GT':>5} │ {'Old':>5} │ {'New':>5}")
    print("  " + "─" * 40)
    for date in overlap:
        dd = day_data[date]
        gt = strain_gt[date]
        old_pred = compute_strain(
            dd["day_df"],
            dd["n_samples"],
            current_weights,
            current_k,
            current_c,
            current_cap,
        )
        new_pred = compute_strain(
            dd["day_df"], dd["n_samples"], w_weights, k, c, current_cap
        )
        print(f"  {date:>12} │ {gt:>5.1f} │ {old_pred:>5.1f} │ {new_pred:>5.1f}")

    # Save results
    output = {
        "current_mae": float(current_mae),
        "best_mae": float(best_mae),
        "improvement": float(current_mae - best_mae),
        "improvement_pct": float((current_mae - best_mae) / current_mae * 100),
        "best_config": {
            "weight_pattern": w_name,
            "zone_weights": w_weights,
            "k": k,
            "c": c,
            "coverage_cap": current_cap,
        },
        "top_10": [
            {"pattern": r[0], "k": r[2], "c": r[3], "mae": float(r[4])}
            for r in results[:10]
        ],
    }

    with open("strain_grid_search_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved to strain_grid_search_results.json")

    print(f"\n" + "=" * 70)
    print("  IMPLEMENTATION CODE")
    print("=" * 70)
    print(f"""
# Recommended strain formula (MAE {best_mae:.2f} vs {current_mae:.2f})
ZONE_WEIGHTS = {w_weights}
STRAIN_K = {k}
STRAIN_C = {c}
COVERAGE_CAP = {current_cap}

def compute_strain_improved(day_df, total_samples):
    hr = day_df["hr"].values
    valid_hr = hr[hr > 30]
    if len(valid_hr) == 0:
        return 0.0
    
    coverage = len(valid_hr) / total_samples if total_samples > 0 else 1.0
    scale = min(COVERAGE_CAP, 1.0 / coverage) if coverage > 0.1 else 1.0
    
    load = 0
    for zi, (lo, hi) in enumerate(WHOOP_ZONES):
        minutes = np.sum((valid_hr >= lo) & (valid_hr <= hi)) / 60.0
        load += minutes * ZONE_WEIGHTS[zi]
    
    load *= scale
    if load <= 0:
        return 0.0
    
    return min(21.0, round(STRAIN_K * math.log(1 + load / STRAIN_C), 1))
""")


if __name__ == "__main__":
    main()
