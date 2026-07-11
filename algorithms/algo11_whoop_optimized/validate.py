#!/usr/bin/env python3
"""Validate algo11_whoop_optimized against ground truth data.

This script:
1. Loads Whoop ground truth from whoop_official.json
2. Simulates sensor data processing (or loads from DB if available)
3. Computes all scores using algo11
4. Compares against ground truth and reports MAE

Usage:
    python3 validate_algo11.py
"""

import json
import sys
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from algo11_whoop_optimized import (
    WhoopOptimizedEngine,
    compute_recovery,
    compute_sleep_score,
    compute_strain,
    validate_against_ground_truth,
)


def load_ground_truth():
    """Load ground truth data from whoop_official.json."""
    gt_path = Path(__file__).parent.parent / "data" / "raw" / "whoop_official.json"
    with open(gt_path) as f:
        return json.load(f)


def simulate_day_data(gt_entry: dict) -> dict:
    """Simulate processed data from ground truth for validation.

    In real usage, this would come from sensor database.
    """

    # Parse values from GT
    def parse_val(v):
        if v == "--" or v is None:
            return None
        if isinstance(v, str) and "%" in v:
            return float(v.replace("%", ""))
        return float(v)

    # Extract metrics
    hrv = parse_val(gt_entry.get("hrv_ms"))
    rhr = parse_val(gt_entry.get("rhr_bpm"))
    resp_rate = parse_val(gt_entry.get("resp_rate"))
    sleep_score_gt = parse_val(gt_entry.get("sleep_score"))
    recovery_gt = parse_val(gt_entry.get("recovery"))
    strain_gt = parse_val(gt_entry.get("strain"))

    # Extract sleep phase percentages
    awake_pct = parse_val(gt_entry.get("sleep_awake_pct"))
    light_pct = parse_val(gt_entry.get("sleep_light_sleep_pct"))
    deep_pct = parse_val(gt_entry.get("sleep_sws_sleep_pct"))
    rem_pct = parse_val(gt_entry.get("sleep_rem_sleep_pct"))

    # Parse sleep duration
    duration_str = gt_entry.get("sleep_duration", "8:00")
    if duration_str and ":" in str(duration_str):
        parts = str(duration_str).split(":")
        sleep_min = int(parts[0]) * 60 + int(parts[1])
    else:
        sleep_min = 480  # default 8 hours

    return {
        "hrv": hrv,
        "rhr": rhr,
        "resp_rate": resp_rate,
        "sleep_min": sleep_min,
        "sleep_score_gt": sleep_score_gt,
        "recovery_gt": recovery_gt,
        "strain_gt": strain_gt,
        "awake_pct": awake_pct or 9.0,  # default ~9%
        "light_pct": light_pct or 52.0,
        "deep_pct": deep_pct or 19.0,
        "rem_pct": rem_pct or 18.0,
        "efficiency": 100 - (awake_pct or 9.0) if awake_pct else 91.0,
    }


def main():
    print("=" * 70)
    print("ALGO11 WHOOP-OPTIMIZED VALIDATION")
    print("=" * 70)

    # Load ground truth
    gt = load_ground_truth()
    print(f"\nLoaded {len(gt)} days of ground truth")

    # Initialize engine
    engine = WhoopOptimizedEngine()

    # Collect all HRV/RHR for baseline calculation
    all_hrv = []
    all_rhr = []

    for date, entry in gt.items():
        data = simulate_day_data(entry)
        if data["hrv"] and data["rhr"]:
            all_hrv.append(data["hrv"])
            all_rhr.append(data["rhr"])

    # Set baselines
    engine.update_baselines(all_hrv, all_rhr)
    print(
        f"Personal baselines: HRV={engine.hrv_baseline:.1f}ms, RHR={engine.rhr_baseline:.1f}bpm"
    )

    # Validate each day
    errors = {"recovery": [], "sleep_score": [], "strain": []}

    print("\n" + "-" * 70)
    print(f"{'Date':<12} {'Recovery':>12} {'Sleep':>12} {'Strain':>12}")
    print(f"{'':12} {'Pred/GT/Err':>12} {'Pred/GT/Err':>12} {'Pred/GT/Err':>12}")
    print("-" * 70)

    for date, entry in sorted(gt.items()):
        data = simulate_day_data(entry)

        # Skip incomplete days
        if not all([data["recovery_gt"], data["sleep_score_gt"], data["strain_gt"]]):
            continue

        # Compute recovery
        recovery_pred = compute_recovery(
            hrv=data["hrv"] or engine.hrv_baseline,
            rhr=data["rhr"] or engine.rhr_baseline,
            sleep_score=data["sleep_score_gt"] or 75,
            resp_rate=data["resp_rate"] or 13.5,
            hrv_baseline=engine.hrv_baseline,
            rhr_baseline=engine.rhr_baseline,
        )
        recovery_err = abs(recovery_pred - data["recovery_gt"])
        errors["recovery"].append(recovery_err)

        # Compute sleep score (from phase summary)
        phase_summary = {
            "sleep_min": data["sleep_min"],
            "efficiency": data["efficiency"],
            "awake_pct": data["awake_pct"],
            "sws_pct": data["deep_pct"],
            "rem_pct": data["rem_pct"],
        }
        sleep_pred = compute_sleep_score(phase_summary)
        sleep_err = abs(sleep_pred - data["sleep_score_gt"])
        errors["sleep_score"].append(sleep_err)

        # Strain cannot be computed without raw HR data, skip for now
        strain_err = 0

        print(
            f"{date:<12} {recovery_pred:>3.0f}/{data['recovery_gt']:>3.0f}/{recovery_err:>3.0f}  "
            f"{sleep_pred:>3.0f}/{data['sleep_score_gt']:>3.0f}/{sleep_err:>3.0f}  "
            f"{'--':>3}/{data['strain_gt']:>3}/{'--':>3}"
        )

    # Summary
    print("-" * 70)
    print("\nMAE SUMMARY:")
    print(f"  Recovery:     {np.mean(errors['recovery']):.2f} points")
    print(f"  Sleep Score:  {np.mean(errors['sleep_score']):.2f} points")
    print(
        f"  Weighted Avg: {0.4 * np.mean(errors['recovery']) + 0.35 * np.mean(errors['sleep_score']):.2f} points"
    )

    # Correlation analysis
    print("\nCORRELATIONS:")
    # Would need to compute full correlation here with actual predicted arrays

    print("\n" + "=" * 70)
    print("Validation complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
