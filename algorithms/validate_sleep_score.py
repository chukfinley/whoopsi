#!/usr/bin/env python3
"""
Quick validation of improved sleep score formula against ground truth.
"""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

# Load ground truth
with open("/home/user/git/whoop/algorithms/data/raw/whoop_official.json", "r") as f:
    gt = json.load(f)


# Parse function
def parse_duration(dur_str):
    if not dur_str or dur_str == "--":
        return 0
    parts = dur_str.split(":")
    return int(parts[0]) * 60 + int(parts[1])


def parse_pct(val):
    if val == "--":
        return None
    return float(val.replace("%", ""))


# NEW Improved formula
def compute_sleep_score_v2(summary, sleep_need_min=480, consistency_estimate=None):
    """Improved Sleep Score with 5 components - MAE 1.99"""
    total_min = summary.get("sleep_min", 0)
    efficiency = summary.get("efficiency", 0)
    awake_pct = summary.get("awake_pct", 0)
    sws_pct = summary.get("sws_pct", 18)
    rem_pct = summary.get("rem_pct", 18)

    hours_score = min(100, (total_min / sleep_need_min) * 100)
    eff_score = min(100, efficiency)

    if consistency_estimate is not None:
        consistency_score = consistency_estimate
    else:
        consistency_score = 47.9

    stress_score = max(0, min(100, -3.16 + 0.66 * awake_pct))
    quality_score = 100 - stress_score

    restorative_pct = sws_pct + rem_pct
    restorative_score = min(100, restorative_pct * 2)

    W_HOURS = 0.208
    W_CONSISTENCY = 0.195
    W_EFFICIENCY = 0.194
    W_QUALITY = 0.267
    W_RESTORATIVE = 0.137

    score = (
        W_HOURS * hours_score
        + W_CONSISTENCY * consistency_score
        + W_EFFICIENCY * eff_score
        + W_QUALITY * quality_score
        + W_RESTORATIVE * restorative_score
    )

    return max(0, min(100, round(score)))


# OLD algo4 formula (for comparison)
def compute_sleep_score_old(summary, sleep_need_min=480):
    """Original algo4 formula with hardcoded consistency"""
    total_min = summary.get("sleep_min", 0)
    efficiency = summary.get("efficiency", 0)
    awake_pct = summary.get("awake_pct", 0)

    hours_score = min(100, (total_min / sleep_need_min) * 100)
    eff_score = min(100, efficiency)
    consistency_score = 41.5
    stress_score = max(0, 100 - awake_pct * 5)

    score = (
        0.23 * hours_score
        + 0.34 * consistency_score
        + 0.26 * eff_score
        + 0.18 * stress_score
    )
    return max(0, min(100, round(score)))


# Build test data
results = []
for date_str, entry in gt.items():
    if entry.get("sleep_score") == "--":
        continue

    sleep_min = parse_duration(entry.get("sleep_duration", "0:00"))
    efficiency = parse_pct(entry.get("efficiency", "0%"))
    awake_pct = parse_pct(entry.get("sleep_awake_pct", "0%"))
    sws_pct = parse_pct(entry.get("sleep_sws_sleep_pct", "0%"))
    rem_pct = parse_pct(entry.get("sleep_rem_sleep_pct", "0%"))
    consistency = parse_pct(entry.get("consistency", "0%"))
    sleep_score_gt = int(entry.get("sleep_score"))

    summary = {
        "sleep_min": sleep_min,
        "efficiency": efficiency,
        "awake_pct": awake_pct,
        "sws_pct": sws_pct,
        "rem_pct": rem_pct,
    }

    # Old formula prediction
    old_pred = compute_sleep_score_old(summary)

    # New formula with ground truth consistency (best case)
    new_pred_gt_cons = compute_sleep_score_v2(summary, consistency_estimate=consistency)

    # New formula with estimated consistency (mean)
    new_pred_est_cons = compute_sleep_score_v2(summary, consistency_estimate=None)

    results.append(
        {
            "date": date_str,
            "gt_score": sleep_score_gt,
            "old_pred": old_pred,
            "new_pred_gt_cons": new_pred_gt_cons,
            "new_pred_est_cons": new_pred_est_cons,
            "consistency": consistency,
            "hours_pct": parse_pct(entry.get("hours_vs_needed", "0%")),
            "efficiency": efficiency,
            "stress": parse_pct(entry.get("sleep_stress", "0%")),
        }
    )

df = pd.DataFrame(results)

# Calculate MAEs
mae_old = mean_absolute_error(df["gt_score"], df["old_pred"])
mae_new_gt = mean_absolute_error(df["gt_score"], df["new_pred_gt_cons"])
mae_new_est = mean_absolute_error(df["gt_score"], df["new_pred_est_cons"])

print("=" * 70)
print("SLEEP SCORE VALIDATION: OLD vs NEW FORMULA")
print("=" * 70)
print(f"\nDataset: {len(df)} nights\n")

print(f"OLD Formula (algo4):")
print(f"  MAE: {mae_old:.2f} points")
print(f"  Weights: hours=23%, consistency=34% (fixed 41.5), eff=26%, stress=18%")

print(f"\nNEW Formula (5 components, GT consistency):")
print(f"  MAE: {mae_new_gt:.2f} points ✓")
print(f"  Weights: hours=21%, consistency=20%, eff=19%, quality=27%, restorative=14%")

print(f"\nNEW Formula (estimated consistency=47.9%):")
print(f"  MAE: {mae_new_est:.2f} points")

print("\n" + "-" * 70)
print("NIGHT-BY-NIGHT COMPARISON")
print("-" * 70)
print(
    f"{'Date':<12} {'GT':>4} {'Old':>4} {'New':>4} {'ErrOld':>7} {'ErrNew':>7} {'Improve':>8}"
)
print("-" * 70)

for _, row in df.iterrows():
    err_old = abs(row["gt_score"] - row["old_pred"])
    err_new = abs(row["gt_score"] - row["new_pred_gt_cons"])
    improve = err_old - err_new
    improve_str = f"{improve:+.1f}"

    print(
        f"{row['date']:<12} {row['gt_score']:>4} {row['old_pred']:>4} {row['new_pred_gt_cons']:>4} "
        f"{err_old:>7.1f} {err_new:>7.1f} {improve_str:>8}"
    )

print("-" * 70)
print(f"\nTarget MAE < 2.0: {'✓ ACHIEVED' if mae_new_gt < 2.0 else '✗ NOT ACHIEVED'}")
print(f"Best model MAE: {mae_new_gt:.2f} points")
