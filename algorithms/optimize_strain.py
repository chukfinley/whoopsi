#!/usr/bin/env python3
"""
Strain-Specific Parameter Optimizer

Uses differential evolution to find optimal:
- zone_weights (6 values for zones 0-5)
- logarithmic constants k and c
- coverage scaling parameters

This optimizer only focuses on strain (not recovery/sleep) for better accuracy.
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
from data.loader import load_ground_truth


# Whoop's actual HR zones
WHOOP_ZONES = [
    (0, 108),  # Zone 0 (below zone 1)
    (109, 135),  # Zone 1
    (136, 149),  # Zone 2
    (150, 162),  # Zone 3
    (163, 176),  # Zone 4
    (177, 189),  # Zone 5
]


def compute_strain_with_params(day_df, total_samples, zone_weights, k, c, coverage_cap):
    """
    Compute strain with given parameters.

    Params:
        zone_weights: list of 6 weights for zones 0-5
        k: logarithmic multiplier
        c: logarithmic divisor constant
        coverage_cap: max scaling factor for coverage adjustment
    """
    hr = day_df["hr"].values
    valid_hr = hr[hr > 30]
    if len(valid_hr) == 0:
        return 0.0

    # Coverage adjustment
    coverage = len(valid_hr) / total_samples if total_samples > 0 else 1.0
    scale = min(coverage_cap, 1.0 / coverage) if coverage > 0.1 else 1.0

    # Compute load from HR zones
    load = 0.0
    for zi, (lo, hi) in enumerate(WHOOP_ZONES):
        minutes_in_zone = np.sum((valid_hr >= lo) & (valid_hr <= hi)) / 60.0
        load += minutes_in_zone * zone_weights[zi]

    load *= scale

    # Logarithmic strain formula
    if load <= 0:
        return 0.0
    strain = k * math.log(1 + load / c)
    return min(21.0, round(strain, 1))


def load_strain_ground_truth():
    """Load strain scores from whoop_official.json"""
    official_file = Path(__file__).parent / "data" / "raw" / "whoop_official.json"
    if not official_file.exists():
        return {}

    with open(official_file) as f:
        data = json.load(f)

    strain_gt = {}
    for date_str, day in data.items():
        if day.get("strain") and day["strain"] != "--":
            try:
                strain_gt[date_str] = float(day["strain"])
            except (ValueError, TypeError):
                pass

    return strain_gt


def prepare_day_data(df):
    """Prepare per-day data with HR data for strain calculation."""
    days = sorted(df["date"].unique())
    day_data = {}

    for day in days:
        day_df = df[df["date"] == day]
        if len(day_df) < 100:  # Skip days with too little data
            continue

        day_data[str(day)] = {
            "day_df": day_df,
            "n_samples": len(day_df),
        }

    return day_data


def compute_strain_mae(params, day_data, strain_gt):
    """
    Compute MAE for strain predictions vs ground truth.

    params = [w0, w1, w2, w3, w4, w5, k, c, coverage_cap]
    where w0-w5 are zone weights (must be >= 0)
    """
    zone_weights = list(params[:6])
    k = params[6]
    c = params[7]
    coverage_cap = params[8]

    # Validate parameters
    if any(w < 0 for w in zone_weights):
        return 1000.0
    if k <= 0 or c <= 0 or coverage_cap < 1.0:
        return 1000.0

    errors = []
    for date, gt_strain in strain_gt.items():
        dd = day_data.get(date)
        if dd is None:
            continue

        predicted = compute_strain_with_params(
            dd["day_df"], dd["n_samples"], zone_weights, k, c, coverage_cap
        )

        errors.append(abs(predicted - gt_strain))

    return float(np.mean(errors)) if errors else 1000.0


def compute_strain_mae_with_recovery_modulation(
    params, day_data, strain_gt, recovery_gt
):
    """
    Test if recovery-based modulation improves accuracy.

    params = [w0, w1, w2, w3, w4, w5, k, c, coverage_cap, modulation_strength]
    """
    zone_weights = list(params[:6])
    k = params[6]
    c = params[7]
    coverage_cap = params[8]
    mod_strength = params[9]  # 0 = no modulation, up to 0.2 = 20% max adjustment

    if any(w < 0 for w in zone_weights):
        return 1000.0
    if k <= 0 or c <= 0 or coverage_cap < 1.0:
        return 1000.0
    if mod_strength < 0 or mod_strength > 0.3:
        return 1000.0

    errors = []
    for date, gt_strain in strain_gt.items():
        dd = day_data.get(date)
        if dd is None:
            continue

        raw_strain = compute_strain_with_params(
            dd["day_df"], dd["n_samples"], zone_weights, k, c, coverage_cap
        )

        # Apply recovery modulation if recovery data available
        recovery = recovery_gt.get(date)
        if recovery is not None and recovery > 0:
            # Modulation: higher recovery = slightly lower strain (up to mod_strength%)
            mod_factor = 1.0 - mod_strength * (recovery - 50) / 100
            mod_factor = max(1.0 - mod_strength, min(1.0, mod_factor))
            raw_strain *= mod_factor

        errors.append(abs(raw_strain - gt_strain))

    return float(np.mean(errors)) if errors else 1000.0


def main():
    print("=" * 70)
    print("  STRAIN-SPECIFIC PARAMETER OPTIMIZER")
    print("=" * 70)

    print("\n1. Loading data...")
    df = load_from_db()
    day_data = prepare_day_data(df)
    print(f"   Loaded {len(day_data)} days with sensor data")

    strain_gt = load_strain_ground_truth()
    print(f"   Loaded {len(strain_gt)} days with strain ground truth")

    # Find overlapping dates
    overlap = set(day_data.keys()) & set(strain_gt.keys())
    print(f"   Overlapping dates: {len(overlap)}")

    if len(overlap) < 5:
        print("   ERROR: Not enough overlapping data for optimization")
        print(f"   Available dates: {list(day_data.keys())[:5]}...")
        print(f"   GT dates: {list(strain_gt.keys())[:5]}...")
        return

    # Load recovery data for modulation test
    official_file = Path(__file__).parent / "data" / "raw" / "whoop_official.json"
    recovery_gt = {}
    if official_file.exists():
        with open(official_file) as f:
            data = json.load(f)
        for date_str, day in data.items():
            if day.get("recovery") and day["recovery"] != "--":
                try:
                    recovery_gt[date_str] = float(day["recovery"])
                except:
                    pass

    # Current algo4 parameters
    current_weights = [0, 1.0, 2.5, 5.0, 10.0, 20.0]
    current_k = 2.32
    current_c = 6.3
    current_cap = 3.0

    print("\n2. Evaluating current algo4 parameters...")
    current_mae = compute_strain_mae(
        current_weights + [current_k, current_c, current_cap], day_data, strain_gt
    )
    print(f"   Current MAE: {current_mae:.2f}")

    # Show per-day breakdown
    print("\n   Per-day comparison (current parameters):")
    print(f"   {'Date':>12} │ {'GT':>5} │ {'Pred':>5} │ {'Error':>5}")
    print("   " + "─" * 35)
    for date in sorted(overlap):
        dd = day_data[date]
        pred = compute_strain_with_params(
            dd["day_df"],
            dd["n_samples"],
            current_weights,
            current_k,
            current_c,
            current_cap,
        )
        gt = strain_gt[date]
        print(f"   {date:>12} │ {gt:>5.1f} │ {pred:>5.1f} │ {abs(pred - gt):>5.1f}")

    print("\n3. Running optimization (zone weights + k + c + coverage_cap)...")

    # Define bounds for optimization
    # w0-w5: zone weights (zone 0 should stay near 0, but let it optimize)
    # k: 1.0 to 10.0
    # c: 1.0 to 30.0
    # coverage_cap: 1.5 to 5.0
    bounds = [
        (0, 2),  # w0 (zone 0 - below zone 1, should be minimal)
        (0.5, 5),  # w1 (zone 1)
        (1, 10),  # w2 (zone 2)
        (2, 20),  # w3 (zone 3)
        (5, 40),  # w4 (zone 4)
        (10, 80),  # w5 (zone 5)
        (1.0, 10.0),  # k
        (1.0, 30.0),  # c
        (1.5, 5.0),  # coverage_cap
    ]

    iteration = [0]

    def callback(x, convergence):
        iteration[0] += 1
        if iteration[0] % 100 == 0:
            mae = compute_strain_mae(x, day_data, strain_gt)
            print(f"   Iteration {iteration[0]:>4d} | MAE: {mae:.2f}")

    # Use wrapper function to avoid parallel worker issues
    def objective(x):
        return compute_strain_mae(x, day_data, strain_gt)

    result = differential_evolution(
        objective,
        bounds,
        seed=42,
        maxiter=50,
        popsize=15,
        tol=0.01,
        mutation=(0.5, 1.5),
        recombination=0.8,
        callback=callback,
        polish=True,
    )

    opt_mae = result.fun
    opt_params = result.x

    print(f"\n   Optimization complete!")
    print(f"   Before: MAE = {current_mae:.2f}")
    print(f"   After:  MAE = {opt_mae:.2f}")
    print(
        f"   Improvement: {current_mae - opt_mae:.2f} ({(current_mae - opt_mae) / current_mae * 100:.1f}%)"
    )

    print("\n   OPTIMAL PARAMETERS:")
    print(f"   Zone weights: [{', '.join([f'{w:.2f}' for w in opt_params[:6]])}]")
    print(f"   Zone 0: {opt_params[0]:.2f} (zone 0 - rest)")
    print(f"   Zone 1: {opt_params[1]:.2f} (109-135 bpm)")
    print(f"   Zone 2: {opt_params[2]:.2f} (136-149 bpm)")
    print(f"   Zone 3: {opt_params[3]:.2f} (150-162 bpm)")
    print(f"   Zone 4: {opt_params[4]:.2f} (163-176 bpm)")
    print(f"   Zone 5: {opt_params[5]:.2f} (177-189 bpm)")
    print(f"   Log multiplier k: {opt_params[6]:.2f}")
    print(f"   Log divisor c: {opt_params[7]:.2f}")
    print(f"   Coverage cap: {opt_params[8]:.2f}")

    # Show weight progression
    weights = opt_params[:6]
    print(f"\n   Weight ratios (relative to zone 1):")
    for i, w in enumerate(weights):
        if i == 0:
            print(f"   Zone 0: {w / opt_params[1]:.2f}x zone 1 weight")
        elif i == 1:
            print(f"   Zone 1: baseline ({w:.2f})")
        else:
            print(
                f"   Zone {i}: {w / opt_params[1]:.2f}x zone 1, {w / weights[i - 1]:.2f}x previous zone"
            )

    # Test recovery modulation
    print("\n4. Testing recovery modulation hypothesis...")
    bounds_mod = bounds + [(0, 0.2)]  # Add modulation strength

    def objective_mod(x):
        return compute_strain_mae_with_recovery_modulation(
            x, day_data, strain_gt, recovery_gt
        )

    result_mod = differential_evolution(
        objective_mod,
        bounds_mod,
        seed=42,
        maxiter=30,
        popsize=10,
        tol=0.01,
    )

    opt_mae_mod = result_mod.fun
    opt_mod_strength = result_mod.x[9]

    print(f"   Without modulation: MAE = {opt_mae:.2f}")
    print(
        f"   With modulation (strength={opt_mod_strength:.3f}): MAE = {opt_mae_mod:.2f}"
    )
    if opt_mae_mod < opt_mae - 0.1:
        print(
            f"   → Recovery modulation helps! Improvement: {opt_mae - opt_mae_mod:.2f}"
        )
    else:
        print(f"   → Recovery modulation does NOT improve accuracy")

    # Final per-day comparison
    print(f"\n5. Per-day comparison (OPTIMAL parameters):")
    print(
        f"   {'Date':>12} │ {'GT':>5} │ {'Old':>5} │ {'New':>5} │ {'ΔOld':>5} │ {'ΔNew':>5}"
    )
    print("   " + "─" * 55)
    total_old_error = 0
    total_new_error = 0
    for date in sorted(overlap):
        dd = day_data[date]
        gt = strain_gt[date]
        old_pred = compute_strain_with_params(
            dd["day_df"],
            dd["n_samples"],
            current_weights,
            current_k,
            current_c,
            current_cap,
        )
        new_pred = compute_strain_with_params(
            dd["day_df"],
            dd["n_samples"],
            list(opt_params[:6]),
            opt_params[6],
            opt_params[7],
            opt_params[8],
        )
        old_err = abs(old_pred - gt)
        new_err = abs(new_pred - gt)
        total_old_error += old_err
        total_new_error += new_err
        improved = "✓" if new_err < old_err else " "
        print(
            f"   {date:>12} │ {gt:>5.1f} │ {old_pred:>5.1f} │ {new_pred:>5.1f} │ {old_err:>5.1f} │ {new_err:>5.1f} {improved}"
        )

    print(
        f"\n   Total error reduction: {total_old_error - total_new_error:.1f} "
        f"({total_old_error / total_new_error:.1f}x better)"
    )

    # Generate Python code for the improved formula
    print("\n6. IMPLEMENTATION CODE:")
    print("-" * 70)
    print(f"""
# Add to algo4_calibrated/engine.py

# Optimized zone weights (MAE {opt_mae:.2f} vs {current_mae:.2f})
ZONE_WEIGHTS_OPTIMIZED = [{", ".join([f"{w:.2f}" for w in opt_params[:6]])}]

STRAIN_K = {opt_params[6]:.2f}  # Was {current_k}
STRAIN_C = {opt_params[7]:.2f}  # Was {current_c}
COVERAGE_CAP = {opt_params[8]:.2f}  # Was {current_cap}

def compute_strain_optimized(day_df, total_samples):
    \"\"\"Compute strain with optimized parameters.\"\"\"
    hr = day_df["hr"].values
    valid_hr = hr[hr > 30]
    if len(valid_hr) == 0:
        return 0.0
    
    # Coverage adjustment
    coverage = len(valid_hr) / total_samples if total_samples > 0 else 1.0
    scale = min(COVERAGE_CAP, 1.0 / coverage) if coverage > 0.1 else 1.0
    
    # Compute load
    load = 0
    for zi, (lo, hi) in enumerate(WHOOP_ZONES):
        minutes_in_zone = np.sum((valid_hr >= lo) & (valid_hr <= hi)) / 60.0
        load += minutes_in_zone * ZONE_WEIGHTS_OPTIMIZED[zi]
    
    load *= scale
    
    if load <= 0:
        return 0.0
    strain = STRAIN_K * math.log(1 + load / STRAIN_C)
    return min(21.0, round(strain, 1))
""")

    # Save results
    results = {
        "current_mae": float(current_mae),
        "optimized_mae": float(opt_mae),
        "improvement": float(current_mae - opt_mae),
        "improvement_pct": float((current_mae - opt_mae) / current_mae * 100),
        "zone_weights": [float(w) for w in opt_params[:6]],
        "k": float(opt_params[6]),
        "c": float(opt_params[7]),
        "coverage_cap": float(opt_params[8]),
        "modulation_strength": float(opt_mod_strength)
        if opt_mae_mod < opt_mae - 0.1
        else None,
        "n_days": len(overlap),
        "dates": sorted(list(overlap)),
    }

    results_file = Path(__file__).parent / "strain_optimization_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n   Results saved to: {results_file}")


if __name__ == "__main__":
    main()
