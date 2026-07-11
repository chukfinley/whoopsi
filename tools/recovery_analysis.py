#!/usr/bin/env python3
"""
Recovery Score Reverse Engineering Analysis
Analyzes whoop_official.json to understand Recovery % calculation
"""

import json
import math
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

# Load data
with open("/home/user/git/whoop/algorithms/data/raw/whoop_official.json", "r") as f:
    data = json.load(f)

# Parse to dataframe
records = []
for date, vals in data.items():
    if vals.get("recovery") == "--" or vals.get("recovery") is None:
        continue
    try:
        rec = float(vals["recovery"])
        hrv = float(vals["hrv_ms"])
        rhr = float(vals["rhr_bpm"])
        resp = float(vals["resp_rate"])
        sleep = float(vals["sleep_score"])
        records.append(
            {
                "date": date,
                "recovery": rec,
                "hrv": hrv,
                "rhr": rhr,
                "resp_rate": resp,
                "sleep_score": sleep,
            }
        )
    except (ValueError, TypeError):
        continue

df = pd.DataFrame(records)
print(f"Loaded {len(df)} days of ground truth data")
print()

# ========================
# 1. BASIC STATISTICS
# ========================
print("=" * 60)
print("1. BASIC STATISTICS")
print("=" * 60)
print(df.describe())
print()

# Calculate baselines (mean of middle 50% - excluding extreme days)
hrv_baseline = df[(df["recovery"] >= 40) & (df["recovery"] <= 80)]["hrv"].mean()
rhr_baseline = df[(df["recovery"] >= 40) & (df["recovery"] <= 80)]["rhr"].mean()
print(f"Estimated HRV baseline (40-80% recovery days): {hrv_baseline:.1f} ms")
print(f"Estimated RHR baseline (40-80% recovery days): {rhr_baseline:.1f} bpm")
print()

# ========================
# 2. CORRELATION ANALYSIS
# ========================
print("=" * 60)
print("2. CORRELATION WITH RECOVERY %")
print("=" * 60)
for col in ["hrv", "rhr", "resp_rate", "sleep_score"]:
    corr = df["recovery"].corr(df[col])
    print(f"  Recovery vs {col}: {corr:+.3f}")
print()

# ========================
# 3. HRV RELATIONSHIP (NONLINEAR/SIGMOID)
# ========================
print("=" * 60)
print("3. HRV vs RECOVERY (NONLINEAR ANALYSIS)")
print("=" * 60)

# Add ratio column
df["hrv_ratio"] = df["hrv"] / hrv_baseline
df["rhr_diff"] = rhr_baseline - df["rhr"]  # positive = better


# Current algo4 sigmoid
def current_hrv_sigmoid(hrv_ratio):
    return 100 / (1 + math.exp(-11.6 * (hrv_ratio - 1.107)))


df["algo4_hrv_score"] = df["hrv_ratio"].apply(current_hrv_sigmoid)

print("Sample points:")
sample = df[["recovery", "hrv", "hrv_ratio", "algo4_hrv_score"]].head(15)
print(sample.to_string())

# Analyze sigmoid fit
from sklearn.linear_model import LinearRegression

X = df[["algo4_hrv_score"]].values
y = df["recovery"].values
reg = LinearRegression().fit(X, y)
print(f"\nLinear fit: Recovery = {reg.coef_[0]:.2f}*hrv_score + {reg.intercept_:.2f}")
print(f"R² = {reg.score(X, y):.3f}")

# ========================
# 4. CURRENT ALGO4 FULL IMPLEMENTATION
# ========================
print()
print("=" * 60)
print("4. CURRENT ALGO4 RECOVERY FORMULA EVALUATION")
print("=" * 60)


def compute_algo4_recovery(row, hrv_b, rhr_b):
    hrv_ratio = row["hrv"] / hrv_b
    hrv_score = 100 / (1 + math.exp(-11.6 * (hrv_ratio - 1.107)))

    rhr_diff = rhr_b - row["rhr"]
    rhr_score = max(0, min(100, 50 + rhr_diff * 8.1))

    resp_penalty = max(0, (row["resp_rate"] - 16) * 3) if row["resp_rate"] > 16 else 0
    sleep_contrib = min(100, row["sleep_score"])

    recovery = (
        0.09 * hrv_score
        + 0.43 * rhr_score
        + 0.33 * sleep_contrib
        + 0.14 * (100 - resp_penalty)
    )
    return max(0, min(100, round(recovery)))


df["algo4_recovery"] = df.apply(
    lambda r: compute_algo4_recovery(r, hrv_baseline, rhr_baseline), axis=1
)
df["algo4_error"] = df["recovery"] - df["algo4_recovery"]
df["algo4_abs_error"] = df["algo4_error"].abs()

print(f"\nCurrent algo4 MAE: {df['algo4_abs_error'].mean():.2f}")
print(f"Max error: {df['algo4_abs_error'].max():.1f}")
print(f"Days with error > 10: {(df['algo4_abs_error'] > 10).sum()}")

print("\nWorst predictions (sorted by absolute error):")
worst_cols = [
    "date",
    "recovery",
    "algo4_recovery",
    "algo4_error",
    "algo4_abs_error",
    "hrv",
    "rhr",
    "sleep_score",
    "resp_rate",
]
worst = df[worst_cols].sort_values("algo4_abs_error", ascending=False).head(10)
print(worst.to_string())

print("\nError distribution:")
print(
    f"  Error < 3:  {(df['algo4_abs_error'] < 3).sum():2d} days ({(df['algo4_abs_error'] < 3).mean() * 100:.0f}%)"
)
print(
    f"  Error 3-5:  {((df['algo4_abs_error'] >= 3) & (df['algo4_abs_error'] < 5)).sum():2d} days"
)
print(
    f"  Error 5-10: {((df['algo4_abs_error'] >= 5) & (df['algo4_abs_error'] < 10)).sum():2d} days"
)
print(f"  Error > 10: {(df['algo4_abs_error'] >= 10).sum():2d} days")

# ========================
# 5. PARAMETER OPTIMIZATION
# ========================
print()
print("=" * 60)
print("5. OPTIMIZING ALGO4 PARAMETERS")
print("=" * 60)


def compute_recovery_with_params(row, hrv_b, rhr_b, params):
    """Compute recovery with tunable parameters."""
    # params: [sigmoid_steepness, sigmoid_center, rhr_scale, rhr_offset,
    #          resp_threshold, resp_scale, w_hrv, w_rhr, w_sleep, w_resp]
    (
        steep,
        center,
        rhr_scale,
        rhr_offset,
        resp_thresh,
        resp_scale,
        w_hrv,
        w_rhr,
        w_sleep,
        w_resp,
    ) = params

    hrv_ratio = row["hrv"] / hrv_b
    hrv_score = 100 / (1 + math.exp(-steep * (hrv_ratio - center)))

    rhr_diff = rhr_b - row["rhr"]
    rhr_score = max(0, min(100, rhr_offset + rhr_diff * rhr_scale))

    resp_penalty = (
        max(0, (row["resp_rate"] - resp_thresh) * resp_scale)
        if row["resp_rate"] > resp_thresh
        else 0
    )
    sleep_contrib = min(100, row["sleep_score"])

    # Normalize weights to sum to 1
    w_sum = w_hrv + w_rhr + w_sleep + w_resp
    w_hrv, w_rhr, w_sleep, w_resp = (
        w_hrv / w_sum,
        w_rhr / w_sum,
        w_sleep / w_sum,
        w_resp / w_sum,
    )

    recovery = (
        w_hrv * hrv_score
        + w_rhr * rhr_score
        + w_sleep * sleep_contrib
        + w_resp * (100 - resp_penalty)
    )
    return max(0, min(100, recovery))


def mae_objective(params):
    pred = df.apply(
        lambda r: compute_recovery_with_params(r, hrv_baseline, rhr_baseline, params),
        axis=1,
    )
    return (df["recovery"] - pred).abs().mean()


# Bounds for optimization
bounds = [
    (1, 25),  # sigmoid_steepness (was 11.6)
    (0.8, 1.3),  # sigmoid_center (was 1.107)
    (2, 15),  # rhr_scale (was 8.1)
    (30, 70),  # rhr_offset (was 50)
    (14, 20),  # resp_threshold (was 16)
    (1, 8),  # resp_scale (was 3)
    (0.05, 0.3),  # w_hrv (was 0.09)
    (0.2, 0.6),  # w_rhr (was 0.43)
    (0.2, 0.5),  # w_sleep (was 0.33)
    (0.05, 0.3),  # w_resp (was 0.14)
]

print("Running differential evolution optimization...")
result = differential_evolution(mae_objective, bounds, maxiter=500, seed=42, workers=1)
print(f"Optimized MAE: {result.fun:.2f}")
print(f"\nOptimized parameters:")
print(f"  sigmoid_steepness: {result.x[0]:.3f} (was 11.6)")
print(f"  sigmoid_center: {result.x[1]:.3f} (was 1.107)")
print(f"  rhr_scale: {result.x[2]:.3f} (was 8.1)")
print(f"  rhr_offset: {result.x[3]:.1f} (was 50)")
print(f"  resp_threshold: {result.x[4]:.1f} (was 16)")
print(f"  resp_scale: {result.x[5]:.2f} (was 3)")

w_sum = sum(result.x[6:10])
print(f"  w_hrv: {result.x[6] / w_sum:.3f} (was 0.09)")
print(f"  w_rhr: {result.x[7] / w_sum:.3f} (was 0.43)")
print(f"  w_sleep: {result.x[8] / w_sum:.3f} (was 0.33)")
print(f"  w_resp: {result.x[9] / w_sum:.3f} (was 0.14)")

# ========================
# 6. ANALYZE OUTLIERS & PATTERNS
# ========================
print()
print("=" * 60)
print("6. OUTLIER ANALYSIS")
print("=" * 60)

# Use optimized params
df["opt_recovery"] = df.apply(
    lambda r: compute_recovery_with_params(r, hrv_baseline, rhr_baseline, result.x),
    axis=1,
)
df["opt_error"] = df["recovery"] - df["opt_recovery"]
df["opt_abs_error"] = df["opt_error"].abs()

print("\nOptimized model worst predictions:")
worst_opt_cols = [
    "date",
    "recovery",
    "opt_recovery",
    "opt_error",
    "opt_abs_error",
    "hrv",
    "hrv_ratio",
    "rhr",
    "sleep_score",
]
worst_opt = df[worst_opt_cols].sort_values("opt_abs_error", ascending=False).head(8)
print(worst_opt.to_string())

# Analyze edge cases
print("\n\nEdge case analysis:")
print(f"\nVery low HRV (< 70ms): {len(df[df['hrv'] < 70])} days")
low_hrv = df[df["hrv"] < 70]
if len(low_hrv) > 0:
    print(f"  Average recovery when HRV<70: {low_hrv['recovery'].mean():.1f}%")
    print(f"  Predicted recovery: {low_hrv['algo4_recovery'].mean():.1f}%")

print(f"\nVery high HRV (> 110ms): {len(df[df['hrv'] > 110])} days")
high_hrv = df[df["hrv"] > 110]
if len(high_hrv) > 0:
    print(f"  Average recovery when HRV>110: {high_hrv['recovery'].mean():.1f}%")
    print(f"  Predicted recovery: {high_hrv['algo4_recovery'].mean():.1f}%")

print(f"\nHigh RHR (> 60bpm): {len(df[df['rhr'] > 60])} days")
high_rhr = df[df["rhr"] > 60]
if len(high_rhr) > 0:
    print(f"  Average recovery when RHR>60: {high_rhr['recovery'].mean():.1f}%")
    print(f"  Predicted recovery: {high_rhr['algo4_recovery'].mean():.1f}%")

print(f"\nLow RHR (< 53bpm): {len(df[df['rhr'] < 53])} days")
low_rhr = df[df["rhr"] < 53]
if len(low_rhr) > 0:
    print(f"  Average recovery when RHR<53: {low_rhr['recovery'].mean():.1f}%")
    print(f"  Predicted recovery: {low_rhr['algo4_recovery'].mean():.1f}%")

# ========================
# 7. ALTERNATIVE FORMULAS
# ========================
print()
print("=" * 60)
print("7. TESTING ALTERNATIVE FORMULAS")
print("=" * 60)


# Test 1: Quadratic HRV term
def test_formula_1(row, hrv_b, rhr_b):
    """Quadratic HRV model - diminishing returns at high HRV."""
    hrv_ratio = row["hrv"] / hrv_b
    # Quadratic: steeper penalty for low HRV, less reward for very high
    hrv_score = 100 * (1 - (hrv_ratio - 1.15) ** 2 / 1.5)
    hrv_score = max(0, min(100, hrv_score))

    rhr_diff = rhr_b - row["rhr"]
    rhr_score = max(0, min(100, 50 + rhr_diff * 8))

    sleep_contrib = min(100, row["sleep_score"])
    resp_penalty = max(0, (row["resp_rate"] - 16) * 3) if row["resp_rate"] > 16 else 0

    recovery = (
        0.15 * hrv_score
        + 0.40 * rhr_score
        + 0.30 * sleep_contrib
        + 0.15 * (100 - resp_penalty)
    )
    return max(0, min(100, recovery))


df["test1_recovery"] = df.apply(
    lambda r: test_formula_1(r, hrv_baseline, rhr_baseline), axis=1
)
df["test1_error"] = (df["recovery"] - df["test1_recovery"]).abs()
print(f"Test 1 (Quadratic HRV) MAE: {df['test1_error'].mean():.2f}")


# Test 2: Logarithmic HRV
def test_formula_2(row, hrv_b, rhr_b):
    """Logarithmic HRV - more natural saturation."""
    hrv_ratio = row["hrv"] / hrv_b
    # Log term: linear in log-space
    hrv_score = 50 + 50 * math.log(max(0.3, hrv_ratio)) / 0.5
    hrv_score = max(0, min(100, hrv_score))

    rhr_diff = rhr_b - row["rhr"]
    rhr_score = max(0, min(100, 50 + rhr_diff * 8))

    sleep_contrib = min(100, row["sleep_score"])
    resp_penalty = max(0, (row["resp_rate"] - 16) * 3) if row["resp_rate"] > 16 else 0

    recovery = (
        0.15 * hrv_score
        + 0.40 * rhr_score
        + 0.30 * sleep_contrib
        + 0.15 * (100 - resp_penalty)
    )
    return max(0, min(100, recovery))


df["test2_recovery"] = df.apply(
    lambda r: test_formula_2(r, hrv_baseline, rhr_baseline), axis=1
)
df["test2_error"] = (df["recovery"] - df["test2_recovery"]).abs()
print(f"Test 2 (Log HRV) MAE: {df['test2_error'].mean():.2f}")


# Test 3: Piecewise linear (simpler)
def test_formula_3(row, hrv_b, rhr_b):
    """Piecewise linear HRV."""
    hrv_ratio = row["hrv"] / hrv_b
    if hrv_ratio < 0.85:
        hrv_score = 30
    elif hrv_ratio < 0.95:
        hrv_score = 30 + 50 * (hrv_ratio - 0.85) / 0.1
    elif hrv_ratio < 1.1:
        hrv_score = 80 + 20 * (hrv_ratio - 0.95) / 0.15
    else:
        hrv_score = 100

    rhr_diff = rhr_b - row["rhr"]
    rhr_score = max(0, min(100, 50 + rhr_diff * 8))

    sleep_contrib = min(100, row["sleep_score"])
    resp_penalty = max(0, (row["resp_rate"] - 16) * 3) if row["resp_rate"] > 16 else 0

    recovery = (
        0.15 * hrv_score
        + 0.40 * rhr_score
        + 0.30 * sleep_contrib
        + 0.15 * (100 - resp_penalty)
    )
    return max(0, min(100, recovery))


df["test3_recovery"] = df.apply(
    lambda r: test_formula_3(r, hrv_baseline, rhr_baseline), axis=1
)
df["test3_error"] = (df["recovery"] - df["test3_recovery"]).abs()
print(f"Test 3 (Piecewise linear HRV) MAE: {df['test3_error'].mean():.2f}")


# Test 4: Two-stage baseline (use personal 30-day baseline)
def test_formula_4(row, all_data_df):
    """Use rolling 30-day baseline for HRV/RHR."""
    date = row["date"]
    prior_data = all_data_df[all_data_df["date"] < date]

    if len(prior_data) >= 14:
        hrv_b = prior_data["hrv"].median()
        rhr_b = prior_data["rhr"].median()
    else:
        hrv_b = all_data_df["hrv"].median()
        rhr_b = all_data_df["rhr"].median()

    # Sigmoid with personal baseline
    hrv_ratio = row["hrv"] / hrv_b if hrv_b > 0 else 1.0
    hrv_score = 100 / (1 + math.exp(-12 * (hrv_ratio - 1.08)))

    rhr_diff = rhr_b - row["rhr"]
    rhr_score = max(0, min(100, 55 + rhr_diff * 9))

    sleep_contrib = min(100, row["sleep_score"])
    resp_penalty = max(0, (row["resp_rate"] - 16) * 3) if row["resp_rate"] > 16 else 0

    recovery = (
        0.12 * hrv_score
        + 0.38 * rhr_score
        + 0.35 * sleep_contrib
        + 0.15 * (100 - resp_penalty)
    )
    return max(0, min(100, recovery))


df["test4_recovery"] = df.apply(lambda r: test_formula_4(r, df), axis=1)
df["test4_error"] = (df["recovery"] - df["test4_recovery"]).abs()
print(f"Test 4 (Rolling 30-day baseline) MAE: {df['test4_error'].mean():.2f}")

print()
print("=" * 60)
print("SUMMARY: MAE COMPARISON")
print("=" * 60)
print(f"Current algo4:                {df['algo4_abs_error'].mean():.2f}")
print(f"Optimized params:             {df['opt_abs_error'].mean():.2f}")
print(f"Test 1 (Quadratic):           {df['test1_error'].mean():.2f}")
print(f"Test 2 (Logarithmic):         {df['test2_error'].mean():.2f}")
print(f"Test 3 (Piecewise linear):      {df['test3_error'].mean():.2f}")
print(f"Test 4 (Rolling baseline):    {df['test4_error'].mean():.2f}")
