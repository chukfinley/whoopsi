#!/usr/bin/env python3
"""Master Parameter Optimizer for Whoop Scoring System.

Unified optimization of all three Whoop scores simultaneously:
- Recovery score (weight: 40%)
- Sleep score (weight: 35%)
- Strain score (weight: 25%)

Objective: Minimize weighted total MAE with regularization to prevent overfitting.

Usage:
    python3 optimize_whoop_master.py
    python3 optimize_whoop_master.py --quick        # Fast run (fewer iterations)
    python3 optimize_whoop_master.py --weights 0.5 0.3 0.2  # Custom score weights

Output:
    - Prints optimized parameters
    - Saves results to whoop_master_optimized.json
    - Optionally applies to algo4_calibrated/engine.py
"""

import sys
import math
import json
import argparse
from pathlib import Path
from copy import deepcopy
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from data.db_loader import load_from_db
from algo4_calibrated.engine import (
    compute_sleep_rhr,
    compute_sws_hrv,
    classify_sleep_phases,
    compute_respiratory_rate,
    WHOOP_ZONES,
)

BERLIN = timedelta(hours=1)
ROOT = Path(__file__).resolve().parent

# ============================================================================
# PARAMETER DEFINITIONS
# ============================================================================

# Total: 24 parameters
# Recovery: 9 params (hrv sigmoid: 2, rhr: 2, weights: 4, resp penalty: 1)
# Sleep: 6 params (4 component weights + 1 restorative weight + 1 consistency default)
# Strain: 9 params (6 zone weights + 2 log constants + 1 coverage exponent)

PARAM_NAMES = [
    # Recovery - HRV Sigmoid (2)
    "hrv_sigmoid_steepness",  # 0: steepness of HRV sigmoid curve
    "hrv_sigmoid_center",  # 1: center point of HRV sigmoid (ratio to baseline)
    # Recovery - RHR (2)
    "rhr_offset",  # 2: RHR score offset (center point)
    "rhr_scale",  # 3: RHR score scaling factor
    # Recovery - Weights (4)
    "rec_w_hrv",  # 4: HRV weight in recovery
    "rec_w_rhr",  # 5: RHR weight in recovery
    "rec_w_sleep",  # 6: sleep score weight in recovery
    "rec_w_resp",  # 7: respiratory rate weight in recovery
    # Recovery - Resp Penalty (1)
    "resp_penalty_mult",  # 8: respiratory rate penalty multiplier
    # Sleep - Weights (5)
    "sleep_w_hours",  # 9: hours vs needed weight
    "sleep_w_consistency",  # 10: sleep consistency weight
    "sleep_w_efficiency",  # 11: sleep efficiency weight
    "sleep_w_quality",  # 12: sleep quality (inverse stress) weight
    "sleep_w_restorative",  # 13: restorative sleep (deep+rem) weight
    # Sleep - Consistency Default (1)
    "consistency_default",  # 14: default consistency score when no history
    # Strain - Zone Weights (6)
    "strain_z0_weight",  # 15: zone 0 (below zone 1) weight
    "strain_z1_weight",  # 16: zone 1 weight
    "strain_z2_weight",  # 17: zone 2 weight
    "strain_z3_weight",  # 18: zone 3 weight
    "strain_z4_weight",  # 19: zone 4 weight
    "strain_z5_weight",  # 20: zone 5 weight
    # Strain - Formula Constants (3)
    "strain_k",  # 21: strain log multiplier
    "strain_c",  # 22: strain log denominator constant
    "strain_coverage_exp",  # 23: coverage adjustment exponent
]

# Bounds for differential evolution
BOUNDS = [
    # Recovery - HRV Sigmoid (2)
    (5.0, 25.0),  # hrv_sigmoid_steepness
    (0.7, 1.3),  # hrv_sigmoid_center
    # Recovery - RHR (2)
    (30.0, 60.0),  # rhr_offset
    (3.0, 15.0),  # rhr_scale
    # Recovery - Weights (4) - will be normalized
    (0.05, 0.8),  # rec_w_hrv
    (0.05, 0.6),  # rec_w_rhr
    (0.05, 0.5),  # rec_w_sleep
    (0.0, 0.3),  # rec_w_resp
    # Recovery - Resp Penalty (1)
    (1.0, 6.0),  # resp_penalty_mult
    # Sleep - Weights (5) - will be normalized
    (0.1, 0.5),  # sleep_w_hours
    (0.02, 0.35),  # sleep_w_consistency
    (0.1, 0.5),  # sleep_w_efficiency
    (0.05, 0.45),  # sleep_w_quality
    (0.05, 0.3),  # sleep_w_restorative
    # Sleep - Consistency Default (1)
    (30.0, 85.0),  # consistency_default
    # Strain - Zone Weights (6)
    (0.0, 0.5),  # strain_z0_weight (usually 0 or very low)
    (0.5, 2.0),  # strain_z1_weight
    (1.5, 4.0),  # strain_z2_weight
    (3.0, 8.0),  # strain_z3_weight
    (6.0, 15.0),  # strain_z4_weight
    (12.0, 30.0),  # strain_z5_weight
    # Strain - Formula Constants (3)
    (2.0, 10.0),  # strain_k
    (3.0, 25.0),  # strain_c
    (0.5, 3.0),  # strain_coverage_exp
]

# Weights for normalization groups
RECOVERY_WEIGHT_IDXS = [4, 5, 6, 7]  # rec_w_hrv, rec_w_rhr, rec_w_sleep, rec_w_resp
SLEEP_WEIGHT_IDXS = [9, 10, 11, 12, 13]  # sleep component weights

# ============================================================================
# GROUND TRUTH LOADING
# ============================================================================


def load_ground_truth_official():
    """Load Whoop official ground truth from whoop_official.json."""
    gt_path = ROOT / "data" / "raw" / "whoop_official.json"
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground truth file not found: {gt_path}")

    print(f"  Loading ground truth from {gt_path}...")
    with open(gt_path) as f:
        data = json.load(f)

    records = []
    for date_str, metrics in data.items():
        rec = {"date": date_str}

        # Recovery score
        rec["recovery"] = (
            float(metrics["recovery"])
            if metrics.get("recovery") not in (None, "--", "")
            else None
        )

        # Sleep score
        rec["sleep"] = (
            float(metrics["sleep_score"])
            if metrics.get("sleep_score") not in (None, "--", "")
            else None
        )

        # Strain score
        rec["strain"] = (
            float(metrics["strain"])
            if metrics.get("strain") not in (None, "--", "")
            else None
        )

        # Physiological metrics (for validation)
        rec["hrv_ms"] = (
            float(metrics["hrv_ms"])
            if metrics.get("hrv_ms") not in (None, "--", "")
            else None
        )
        rec["rhr_bpm"] = (
            float(metrics["rhr_bpm"])
            if metrics.get("rhr_bpm") not in (None, "--", "")
            else None
        )
        rec["resp_rate"] = (
            float(metrics["resp_rate"])
            if metrics.get("resp_rate") not in (None, "--", "")
            else None
        )

        # Sleep components for analysis
        rec["hours_vs_needed"] = (
            float(metrics["hours_vs_needed"].rstrip("%")) / 100
            if metrics.get("hours_vs_needed") and metrics["hours_vs_needed"] != "--"
            else None
        )
        rec["consistency"] = (
            float(metrics["consistency"].rstrip("%")) / 100
            if metrics.get("consistency") and metrics["consistency"] != "--"
            else None
        )
        rec["efficiency"] = (
            float(metrics["efficiency"].rstrip("%")) / 100
            if metrics.get("efficiency") and metrics["efficiency"] != "--"
            else None
        )
        rec["sleep_stress"] = (
            float(metrics["sleep_stress"].rstrip("%")) / 100
            if metrics.get("sleep_stress") and metrics["sleep_stress"] != "--"
            else None
        )
        rec["awake_pct"] = (
            float(metrics["sleep_awake_pct"].rstrip("%")) / 100
            if metrics.get("sleep_awake_pct")
            else None
        )
        rec["deep_pct"] = (
            float(metrics["sleep_sws_sleep_pct"].rstrip("%")) / 100
            if metrics.get("sleep_sws_sleep_pct")
            else None
        )
        rec["rem_pct"] = (
            float(metrics["sleep_rem_sleep_pct"].rstrip("%")) / 100
            if metrics.get("sleep_rem_sleep_pct")
            else None
        )

        records.append(rec)

    print(f"  Loaded {len(records)} ground truth records")
    return pd.DataFrame(records)


def get_sleep_window(df, day):
    """Get data for the night before `day` (20:00 prev day to 12:00 day)."""
    from datetime import timedelta

    prev = day - timedelta(days=1)
    mask = (
        (df["date"] == prev)
        & (
            df["datetime_local"].apply(lambda x: x.hour if hasattr(x, "hour") else 0)
            >= 20
        )
    ) | (
        (df["date"] == day)
        & (
            df["datetime_local"].apply(lambda x: x.hour if hasattr(x, "hour") else 12)
            < 12
        )
    )
    return df[mask]


def prepare_day_data(df, gt_df):
    """Pre-compute per-day physiological data for all days with ground truth."""
    day_data = {}
    daily_hrvs = []
    daily_rhrs = []

    # Filter sensor data to reasonable date range (2025-2027) to avoid bad timestamps
    df_filtered = df[
        (df["date"] >= pd.to_datetime("2025-01-01").date())
        & (df["date"] <= pd.to_datetime("2027-12-31").date())
    ].copy()

    print(f"  Filtered to {len(df_filtered)} records in 2025-2027 range")

    matched_dates = 0
    for _, gt_row in gt_df.iterrows():
        date_str = gt_row["date"]
        try:
            day_date = pd.to_datetime(date_str).date()
        except:
            continue

        day_df = df_filtered[df_filtered["date"] == day_date]
        sleep_df = get_sleep_window(df_filtered, day_date)

        if sleep_df.empty or len(sleep_df) < 300:
            print(f"    {date_str}: No sleep data (found {len(sleep_df)} samples)")
            continue

        matched_dates += 1

        # Compute physiological metrics
        rhr = compute_sleep_rhr(sleep_df)
        hrv = compute_sws_hrv(sleep_df)
        resp = compute_respiratory_rate(sleep_df) if len(sleep_df) > 60 else 14.0

        # Classify sleep phases
        phases, sleep_sum = classify_sleep_phases(sleep_df, rhr)

        # Collect for baseline computation
        if hrv > 10:
            daily_hrvs.append(hrv)
        sleep_hr = sleep_df["hr"][sleep_df["hr"] > 30].values
        if len(sleep_hr) > 100:
            daily_rhrs.append(
                (float(np.percentile(sleep_hr, 25)) + float(np.median(sleep_hr))) / 2
            )

        day_data[date_str] = {
            "day_df": day_df,
            "sleep_df": sleep_df,
            "rhr": rhr,
            "hrv": hrv,
            "resp": resp,
            "phases": phases,
            "sleep_sum": sleep_sum,
            "n_samples": len(day_df),
        }

    # Compute baselines from available data
    hrv_baseline = float(np.median(daily_hrvs)) if daily_hrvs else 90.0
    rhr_baseline = float(np.median(daily_rhrs)) if daily_rhrs else 55.0

    print(f"  Matched {matched_dates} dates with both sensor and ground truth data")

    return day_data, hrv_baseline, rhr_baseline


# ============================================================================
# SCORING FUNCTIONS WITH PARAMETERS
# ============================================================================


def compute_recovery_score(
    p, hrv, rhr, sleep_score, resp_rate, hrv_baseline, rhr_baseline
):
    """Compute recovery score with parameterized formula.

    Parameters in p:
    0: hrv_sigmoid_steepness
    1: hrv_sigmoid_center
    2: rhr_offset
    3: rhr_scale
    4-7: recovery weights (normalized)
    8: resp_penalty_mult
    """
    # HRV score: steep sigmoid around baseline ratio
    if hrv_baseline > 0:
        hrv_ratio = hrv / hrv_baseline
        steepness = p[0]
        center = p[1]
        # Guard against overflow
        exp_arg = -steepness * (hrv_ratio - center)
        exp_arg = max(-500, min(500, exp_arg))
        hrv_score = 100 / (1 + math.exp(exp_arg))
    else:
        hrv_score = 50.0

    # RHR score: linear from baseline
    if rhr_baseline > 0:
        rhr_diff = rhr_baseline - rhr  # positive = better
        offset = p[2]
        scale = p[3]
        rhr_score = max(0, min(100, offset + rhr_diff * scale))
    else:
        rhr_score = max(0, min(100, 100 - (rhr - 45) * 2))

    # Respiratory penalty
    resp_penalty_mult = p[8]
    resp_penalty = max(0, (resp_rate - 16) * resp_penalty_mult) if resp_rate > 16 else 0

    # Normalize weights
    raw_weights = np.array([p[4], p[5], p[6], p[7]])
    weight_sum = raw_weights.sum()
    if weight_sum <= 0:
        return 0.0
    weights = raw_weights / weight_sum

    # Weighted combination
    recovery = (
        weights[0] * hrv_score
        + weights[1] * rhr_score
        + weights[2] * min(100, sleep_score)
        + weights[3] * max(0, 100 - resp_penalty)
    )

    return max(0, min(100, recovery))


def compute_sleep_score(p, sleep_sum, sleep_need_min=480):
    """Compute sleep score with parameterized formula.

    Parameters in p:
    9-13: sleep component weights (normalized)
    14: consistency_default
    """
    # Extract sleep metrics
    total_min = sleep_sum.get("sleep_min", 0)
    efficiency = sleep_sum.get("efficiency", 0)
    awake_pct = sleep_sum.get("awake_pct", 0)
    deep_pct = sleep_sum.get("deep_pct", 18)
    rem_pct = sleep_sum.get("rem_pct", 18)

    # Component scores
    hours_score = min(100, (total_min / sleep_need_min) * 100)
    eff_score = min(100, efficiency)
    consistency_score = p[14]
    # Sleep quality = inverse of stress (stress approx proportional to awake%)
    # Linear fit: stress = -3.16 + 0.66 * awake_pct
    stress_score = max(0, min(100, -3.16 + 0.66 * awake_pct * 100))
    quality_score = 100 - stress_score

    # Restorative sleep score
    restorative_pct = deep_pct + rem_pct
    restorative_score = min(100, restorative_pct * 2)  # 50% = 100 score

    # Normalize weights
    raw_weights = np.array([p[9], p[10], p[11], p[12], p[13]])
    weight_sum = raw_weights.sum()
    if weight_sum <= 0:
        return 0.0
    weights = raw_weights / weight_sum

    # Weighted combination
    score = (
        weights[0] * hours_score
        + weights[1] * consistency_score
        + weights[2] * eff_score
        + weights[3] * quality_score
        + weights[4] * restorative_score
    )

    if math.isnan(score) or math.isinf(score):
        return 0.0

    return max(0, min(100, round(score)))


def compute_strain_score(p, day_df, total_samples):
    """Compute strain score with parameterized formula.

    Parameters in p:
    15-20: zone weights (z0-z5)
    21: strain_k (log multiplier)
    22: strain_c (log denominator)
    23: strain_coverage_exp (coverage adjustment exponent)
    """
    hr = day_df["hr"].values
    valid_hr = hr[hr > 30]
    if len(valid_hr) == 0:
        return 0.0

    # Coverage adjustment
    coverage = len(valid_hr) / total_samples if total_samples > 0 else 1.0
    coverage_exp = p[23]
    scale = min(3.0, 1.0 / max(0.01, coverage**coverage_exp)) if coverage > 0.1 else 1.0

    # Zone weights from parameters
    zone_weights = [p[15], p[16], p[17], p[18], p[19], p[20]]

    # Compute load
    load = 0
    for zi, (lo, hi) in enumerate(WHOOP_ZONES):
        minutes_in_zone = np.sum((valid_hr >= lo) & (valid_hr <= hi)) / 60.0
        load += minutes_in_zone * zone_weights[zi]

    load *= scale

    # Log scale formula
    k = p[21]
    c = max(0.1, p[22])  # prevent division by zero
    if load <= 0:
        return 0.0
    strain = k * math.log(1 + load / c)

    if math.isnan(strain) or math.isinf(strain):
        return 0.0

    return min(21.0, round(strain, 1))


# ============================================================================
# OBJECTIVE FUNCTION
# ============================================================================


def compute_weighted_mae(
    p,
    day_data,
    gt_rows,
    hrv_baseline,
    rhr_baseline,
    score_weights=(0.4, 0.35, 0.25),
    reg_lambda=0.01,
):
    """Compute weighted MAE with regularization.

    score_weights: (recovery_weight, sleep_weight, strain_weight)
    reg_lambda: L2 regularization strength
    """
    rec_weight, sleep_weight, strain_weight = score_weights

    rec_errors = []
    sleep_errors = []
    strain_errors = []

    for _, gt_row in gt_rows.iterrows():
        date = str(gt_row["date"])
        dd = day_data.get(date)
        if dd is None:
            continue

        gt_rec = gt_row.get("recovery")
        gt_sleep = gt_row.get("sleep")
        gt_strain = gt_row.get("strain")

        # Compute scores with current parameters
        sleep_score = compute_sleep_score(p, dd["sleep_sum"])
        recovery = compute_recovery_score(
            p, dd["hrv"], dd["rhr"], sleep_score, dd["resp"], hrv_baseline, rhr_baseline
        )
        strain = compute_strain_score(p, dd["day_df"], dd["n_samples"])

        # Validate ground truth and accumulate errors
        def _valid_gt(v):
            if v is None:
                return False
            if isinstance(v, str):
                return v not in ("--", "")
            try:
                vf = float(v)
                return not (math.isnan(vf) or math.isinf(vf))
            except (ValueError, TypeError):
                return False

        if _valid_gt(gt_rec):
            rec_errors.append(abs(recovery - float(gt_rec)))
        if _valid_gt(gt_sleep):
            sleep_errors.append(abs(sleep_score - float(gt_sleep)))
        if _valid_gt(gt_strain):
            strain_errors.append(abs(strain - float(gt_strain)))

    # Compute MAEs
    mae_rec = np.mean(rec_errors) if rec_errors else 50.0
    mae_sleep = np.mean(sleep_errors) if sleep_errors else 50.0
    mae_strain = np.mean(strain_errors) if strain_errors else 10.0

    # Weighted total
    total_mae = (
        rec_weight * mae_rec + sleep_weight * mae_sleep + strain_weight * mae_strain
    )

    # L2 Regularization on weights to prevent overfitting
    # Only regularize the weight parameters (not the thresholds/scales)
    weight_params = np.array(
        [
            p[4],
            p[5],
            p[6],
            p[7],  # recovery weights
            p[9],
            p[10],
            p[11],
            p[12],
            p[13],  # sleep weights
        ]
    )
    # Encourage balanced weights (deviation from uniform)
    uniform_penalty = np.sum((weight_params - 0.25) ** 2)

    # Regularization term
    reg_term = reg_lambda * uniform_penalty

    return total_mae + reg_term


# ============================================================================
# OPTIMIZATION
# ============================================================================


def optimize_parameters(
    day_data,
    gt_rows,
    hrv_baseline,
    rhr_baseline,
    score_weights=(0.4, 0.35, 0.25),
    quick=False,
    reg_lambda=0.01,
):
    """Run differential evolution optimization."""

    # Filter to only days with data
    valid_gt = gt_rows[gt_rows["date"].isin(day_data.keys())].copy()
    if len(valid_gt) == 0:
        raise ValueError("No days with both sensor data and ground truth!")

    print(f"\n  Optimizing against {len(valid_gt)} days with ground truth")
    print(
        f"  Score weights: Recovery={score_weights[0]:.0%}, Sleep={score_weights[1]:.0%}, Strain={score_weights[2]:.0%}"
    )

    # Initial parameters (preliminary optimized values from user)
    x0 = np.array(
        [
            14.9,
            1.134,  # HRV sigmoid
            38.8,
            13.7,  # RHR
            0.171,
            0.353,
            0.319,
            0.157,  # recovery weights
            3.0,  # resp penalty
            0.27,
            0.25,
            0.45,
            0.03,
            0.0,  # sleep weights (restorative added as 0)
            50.0,  # consistency default
            0.0,
            1.0,
            2.5,
            5.0,
            10.0,
            20.0,  # strain zone weights
            2.32,
            6.3,
            1.0,  # strain k, c, coverage_exp
        ]
    )

    # Ensure x0 is within bounds
    for i, (xi, (lo, hi)) in enumerate(zip(x0, BOUNDS)):
        x0[i] = max(lo, min(hi, xi))

    # Evaluate initial
    initial_mae = compute_weighted_mae(
        x0, day_data, valid_gt, hrv_baseline, rhr_baseline, score_weights
    )
    print(f"  Initial weighted MAE: {initial_mae:.3f}")

    # Setup DE
    iteration = [0]
    best_mae = [initial_mae]

    def callback(xk, convergence):
        iteration[0] += 1
        if iteration[0] % 50 == 0:
            mae = compute_weighted_mae(
                xk, day_data, valid_gt, hrv_baseline, rhr_baseline, score_weights
            )
            if mae < best_mae[0]:
                best_mae[0] = mae
            print(
                f"    Iteration {iteration[0]:>4d} | Conv: {convergence:.4f} | Best MAE: {best_mae[0]:.3f}"
            )

    def objective(p):
        return compute_weighted_mae(
            p, day_data, valid_gt, hrv_baseline, rhr_baseline, score_weights
        )

    # DE parameters
    maxiter = 50 if quick else 200
    popsize = 15 if quick else 30

    print(
        f"\n  Running differential evolution (maxiter={maxiter}, popsize={popsize})..."
    )
    print("  This may take several minutes...\n")

    result = differential_evolution(
        objective,
        BOUNDS,
        seed=42,
        maxiter=maxiter,
        popsize=popsize,
        tol=0.001,
        mutation=(0.5, 1.5),
        recombination=0.8,
        callback=callback,
        workers=1,  # Single worker to avoid pickling issues
        polish=True,
    )

    return result, valid_gt


# ============================================================================
# RESULT ANALYSIS & OUTPUT
# ============================================================================


def analyze_results(
    p_opt, day_data, gt_rows, hrv_baseline, rhr_baseline, score_weights
):
    """Analyze per-score MAE breakdown."""
    rec_errors = []
    sleep_errors = []
    strain_errors = []

    per_day_results = []

    for _, gt_row in gt_rows.iterrows():
        date = str(gt_row["date"])
        dd = day_data.get(date)
        if dd is None:
            continue

        gt_rec = gt_row.get("recovery")
        gt_sleep = gt_row.get("sleep")
        gt_strain = gt_row.get("strain")

        sleep_score = compute_sleep_score(p_opt, dd["sleep_sum"])
        recovery = compute_recovery_score(
            p_opt,
            dd["hrv"],
            dd["rhr"],
            sleep_score,
            dd["resp"],
            hrv_baseline,
            rhr_baseline,
        )
        strain = compute_strain_score(p_opt, dd["day_df"], dd["n_samples"])

        day_result = {
            "date": date,
            "recovery_pred": round(recovery, 1),
            "sleep_pred": round(sleep_score, 1),
            "strain_pred": round(strain, 1),
        }

        def _valid(v):
            if v is None or (isinstance(v, str) and v in ("--", "")):
                return False
            try:
                vf = float(v)
                return not (math.isnan(vf) or math.isinf(vf))
            except:
                return False

        if _valid(gt_rec):
            err = abs(recovery - float(gt_rec))
            rec_errors.append(err)
            day_result["recovery_gt"] = float(gt_rec)
            day_result["recovery_err"] = round(err, 2)
        if _valid(gt_sleep):
            err = abs(sleep_score - float(gt_sleep))
            sleep_errors.append(err)
            day_result["sleep_gt"] = float(gt_sleep)
            day_result["sleep_err"] = round(err, 2)
        if _valid(gt_strain):
            err = abs(strain - float(gt_strain))
            strain_errors.append(err)
            day_result["strain_gt"] = float(gt_strain)
            day_result["strain_err"] = round(err, 2)

        per_day_results.append(day_result)

    mae_rec = np.mean(rec_errors) if rec_errors else 0
    mae_sleep = np.mean(sleep_errors) if sleep_errors else 0
    mae_strain = np.mean(strain_errors) if strain_errors else 0

    weighted_mae = (
        score_weights[0] * mae_rec
        + score_weights[1] * mae_sleep
        + score_weights[2] * mae_strain
    )

    return {
        "mae_recovery": round(mae_rec, 3),
        "mae_sleep": round(mae_sleep, 3),
        "mae_strain": round(mae_strain, 3),
        "weighted_mae": round(weighted_mae, 3),
        "n_recovery": len(rec_errors),
        "n_sleep": len(sleep_errors),
        "n_strain": len(strain_errors),
        "per_day": per_day_results,
    }


def format_params(p):
    """Format parameters for display and saving."""
    # Normalize weights for display
    rec_weights = np.array([p[4], p[5], p[6], p[7]])
    rec_weights = rec_weights / rec_weights.sum()

    sleep_weights = np.array([p[9], p[10], p[11], p[12], p[13]])
    sleep_weights = sleep_weights / sleep_weights.sum()

    return {
        "recovery": {
            "hrv_sigmoid": {
                "steepness": round(p[0], 3),
                "center": round(p[1], 4),
            },
            "rhr": {
                "offset": round(p[2], 2),
                "scale": round(p[3], 3),
            },
            "weights": {
                "hrv": round(rec_weights[0], 4),
                "rhr": round(rec_weights[1], 4),
                "sleep": round(rec_weights[2], 4),
                "resp": round(rec_weights[3], 4),
            },
            "resp_penalty_multiplier": round(p[8], 2),
        },
        "sleep": {
            "weights": {
                "hours": round(sleep_weights[0], 4),
                "consistency": round(sleep_weights[1], 4),
                "efficiency": round(sleep_weights[2], 4),
                "quality": round(sleep_weights[3], 4),
                "restorative": round(sleep_weights[4], 4),
            },
            "consistency_default": round(p[14], 2),
        },
        "strain": {
            "zone_weights": {
                "z0": round(p[15], 3),
                "z1": round(p[16], 3),
                "z2": round(p[17], 3),
                "z3": round(p[18], 3),
                "z4": round(p[19], 3),
                "z5": round(p[20], 3),
            },
            "formula": {
                "k": round(p[21], 3),
                "c": round(p[22], 3),
                "coverage_exponent": round(p[23], 3),
            },
        },
    }


def apply_to_engine(p, dry_run=True):
    """Apply optimized parameters to algo4_calibrated/engine.py."""
    engine_path = ROOT / "algo4_calibrated" / "engine.py"
    if not engine_path.exists():
        print(f"\n  Warning: engine.py not found at {engine_path}")
        return False

    rec_weights = np.array([p[4], p[5], p[6], p[7]])
    rec_weights = rec_weights / rec_weights.sum()

    sleep_weights = np.array([p[9], p[10], p[11], p[12], p[13]])
    sleep_weights = sleep_weights / sleep_weights.sum()

    if dry_run:
        print("\n  [DRY RUN] Would apply following changes to engine.py:")
        print(f"    - HRV sigmoid: steepness={p[0]:.2f}, center={p[1]:.4f}")
        print(f"    - RHR: offset={p[2]:.1f}, scale={p[3]:.2f}")
        print(
            f"    - Recovery weights: HRV={rec_weights[0]:.2f}, RHR={rec_weights[1]:.2f}, Sleep={rec_weights[2]:.2f}, Resp={rec_weights[3]:.2f}"
        )
        print(
            f"    - Sleep weights: Hours={sleep_weights[0]:.2f}, Consistency={sleep_weights[1]:.2f}, Efficiency={sleep_weights[2]:.2f}, Quality={sleep_weights[3]:.2f}, Restorative={sleep_weights[4]:.2f}"
        )
        print(
            f"    - Strain: k={p[21]:.2f}, c={p[22]:.2f}, zones=[{p[15]:.2f}, {p[16]:.2f}, {p[17]:.2f}, {p[18]:.2f}, {p[19]:.2f}, {p[20]:.2f}]"
        )
        return True

    # Read engine code
    engine_code = engine_path.read_text()
    import re

    # Update HRV sigmoid
    engine_code = re.sub(
        r"hrv_score = 100 / \(1 \+ math\.exp\(-[\d.]+ \* \(hrv_ratio - [\d.]+\)\)\)",
        f"hrv_score = 100 / (1 + math.exp(-{p[0]:.2f} * (hrv_ratio - {p[1]:.4f})))",
        engine_code,
    )

    # Update RHR
    engine_code = re.sub(
        r"rhr_score = max\(0, min\(100, 50 \+ rhr_diff \* [\d.]+\)\)",
        f"rhr_score = max(0, min(100, {p[2]:.1f} + rhr_diff * {p[3]:.2f}))",
        engine_code,
    )

    # Update recovery weights
    engine_code = re.sub(
        r"recovery = \([\d.]+ \* hrv_score \+ [\d.]+ \* rhr_score \+\n\s+[\d.]+ \* sleep_contrib \+ [\d.]+ \* \(100 - resp_penalty\)\)",
        f"recovery = ({rec_weights[0]:.2f} * hrv_score + {rec_weights[1]:.2f} * rhr_score +\n                {rec_weights[2]:.2f} * sleep_contrib + {rec_weights[3]:.2f} * (100 - resp_penalty))",
        engine_code,
    )

    # Update resp penalty
    engine_code = re.sub(
        r"resp_penalty = max\(0, \(resp_rate - 16\) \* [\d.]+\)",
        f"resp_penalty = max(0, (resp_rate - 16) * {p[8]:.1f})",
        engine_code,
    )

    # Update sleep weights
    engine_code = re.sub(
        r"score = \([\d.]+ \* hours_score \+ [\d.]+ \* consistency_score \+\n\s+[\d.]+ \* eff_score \+ [\d.]+ \* stress_score\)",
        f"score = ({sleep_weights[0]:.2f} * hours_score + {sleep_weights[1]:.2f} * consistency_score +\n             {sleep_weights[2]:.2f} * eff_score + {sleep_weights[3]:.2f} * quality_score + {sleep_weights[4]:.2f} * restorative_score)",
        engine_code,
    )

    # Update strain zone weights
    engine_code = re.sub(
        r"zone_weights = \[[\d., ]+\]",
        f"zone_weights = [{p[15]:.2f}, {p[16]:.2f}, {p[17]:.2f}, {p[18]:.2f}, {p[19]:.2f}, {p[20]:.2f}]",
        engine_code,
    )

    # Update strain formula
    engine_code = re.sub(
        r"strain = [\d.]+ \* math\.log\(1 \+ load / [\d.]+\)",
        f"strain = {p[21]:.2f} * math.log(1 + load / {p[22]:.2f})",
        engine_code,
    )

    engine_path.write_text(engine_code)
    print("\n  Parameters applied to algo4_calibrated/engine.py")
    return True


# ============================================================================
# MAIN
# ============================================================================


def main():
    parser = argparse.ArgumentParser(description="Master Whoop Score Optimizer")
    parser.add_argument(
        "--quick", action="store_true", help="Fast optimization (fewer iterations)"
    )
    parser.add_argument(
        "--weights",
        type=float,
        nargs=3,
        default=[0.4, 0.35, 0.25],
        metavar=("REC", "SLEEP", "STRAIN"),
        help="Score weights (default: 0.4 0.35 0.25)",
    )
    parser.add_argument(
        "--reg", type=float, default=0.01, help="Regularization lambda (default: 0.01)"
    )
    parser.add_argument(
        "--apply", action="store_true", help="Apply optimized params to engine.py"
    )
    args = parser.parse_args()

    score_weights = tuple(args.weights)

    print("=" * 70)
    print("  WHOOP MASTER PARAMETER OPTIMIZER")
    print("=" * 70)
    print(
        f"\n  Score Weights: Recovery={score_weights[0]:.0%}, Sleep={score_weights[1]:.0%}, Strain={score_weights[2]:.0%}"
    )
    print(f"  Regularization: λ={args.reg}")
    print(f"  Mode: {'Quick' if args.quick else 'Full'}")

    # Load data
    print("\n" + "-" * 70)
    print("  Loading data...")
    print("-" * 70)

    print("  Loading sensor database (this may take a moment)...")
    df = load_from_db()
    if df.empty:
        print("ERROR: No sensor data found!")
        sys.exit(1)

    print(f"  Loaded {len(df):,} sensor records")
    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")

    gt_df = load_ground_truth_official()
    print(f"  Loaded {len(gt_df)} ground truth days from whoop_official.json")

    # Prepare day data
    print("\n" + "-" * 70)
    print("  Preparing day data...")
    print("-" * 70)

    day_data, hrv_baseline, rhr_baseline = prepare_day_data(df, gt_df)
    print(f"  Days with data: {len(day_data)}")
    print(f"  HRV baseline: {hrv_baseline:.1f} ms")
    print(f"  RHR baseline: {rhr_baseline:.1f} bpm")

    if len(day_data) < 5:
        print("ERROR: Need at least 5 days with sensor data for optimization!")
        sys.exit(1)

    # Run optimization
    print("\n" + "-" * 70)
    print("  Running optimization...")
    print("-" * 70)

    result, valid_gt = optimize_parameters(
        day_data,
        gt_df,
        hrv_baseline,
        rhr_baseline,
        score_weights=score_weights,
        quick=args.quick,
        reg_lambda=args.reg,
    )

    p_opt = result.x

    # Analyze results
    print("\n" + "-" * 70)
    print("  Analyzing results...")
    print("-" * 70)

    analysis = analyze_results(
        p_opt, day_data, valid_gt, hrv_baseline, rhr_baseline, score_weights
    )

    print(f"\n  RESULTS:")
    print(f"  {'Metric':<20} {'MAE':>8} {'Count':>8}")
    print(f"  {'-' * 38}")
    print(
        f"  {'Recovery':<20} {analysis['mae_recovery']:>8.3f} {analysis['n_recovery']:>8}"
    )
    print(f"  {'Sleep':<20} {analysis['mae_sleep']:>8.3f} {analysis['n_sleep']:>8}")
    print(f"  {'Strain':<20} {analysis['mae_strain']:>8.3f} {analysis['n_strain']:>8}")
    print(f"  {'-' * 38}")
    print(f"  {'Weighted Total':<20} {analysis['weighted_mae']:>8.3f}")

    # Format and display parameters
    print("\n" + "-" * 70)
    print("  Optimized Parameters:")
    print("-" * 70)

    params_formatted = format_params(p_opt)

    print("\n  RECOVERY:")
    print(
        f"    HRV Sigmoid: steepness={params_formatted['recovery']['hrv_sigmoid']['steepness']}, "
        f"center={params_formatted['recovery']['hrv_sigmoid']['center']}"
    )
    print(
        f"    RHR: offset={params_formatted['recovery']['rhr']['offset']}, "
        f"scale={params_formatted['recovery']['rhr']['scale']}"
    )
    print(
        f"    Weights: HRV={params_formatted['recovery']['weights']['hrv']:.1%}, "
        f"RHR={params_formatted['recovery']['weights']['rhr']:.1%}, "
        f"Sleep={params_formatted['recovery']['weights']['sleep']:.1%}, "
        f"Resp={params_formatted['recovery']['weights']['resp']:.1%}"
    )
    print(
        f"    Resp Penalty Mult: {params_formatted['recovery']['resp_penalty_multiplier']}"
    )

    print("\n  SLEEP:")
    print(
        f"    Weights: Hours={params_formatted['sleep']['weights']['hours']:.1%}, "
        f"Consistency={params_formatted['sleep']['weights']['consistency']:.1%}, "
        f"Efficiency={params_formatted['sleep']['weights']['efficiency']:.1%}, "
        f"Quality={params_formatted['sleep']['weights']['quality']:.1%}, "
        f"Restorative={params_formatted['sleep']['weights']['restorative']:.1%}"
    )
    print(
        f"    Consistency Default: {params_formatted['sleep']['consistency_default']:.1f}%"
    )

    print("\n  STRAIN:")
    print(f"    Zone Weights: {params_formatted['strain']['zone_weights']}")
    print(
        f"    Formula: k={params_formatted['strain']['formula']['k']}, "
        f"c={params_formatted['strain']['formula']['c']}, "
        f"coverage_exp={params_formatted['strain']['formula']['coverage_exponent']}"
    )

    # Save results
    output = {
        "optimization_date": datetime.now().isoformat(),
        "score_weights": {
            "recovery": score_weights[0],
            "sleep": score_weights[1],
            "strain": score_weights[2],
        },
        "regularization_lambda": args.reg,
        "results": {
            "mae_recovery": analysis["mae_recovery"],
            "mae_sleep": analysis["mae_sleep"],
            "mae_strain": analysis["mae_strain"],
            "weighted_mae": analysis["weighted_mae"],
            "n_days": len(valid_gt),
        },
        "baselines": {
            "hrv": round(hrv_baseline, 2),
            "rhr": round(rhr_baseline, 2),
        },
        "parameters": params_formatted,
        "per_day": analysis["per_day"],
    }

    output_path = ROOT / "whoop_master_optimized.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to: {output_path}")

    # Apply to engine if requested
    print("\n" + "-" * 70)
    apply_to_engine(p_opt, dry_run=not args.apply)
    print("-" * 70)

    if not args.apply:
        print("\n  Tip: Run with --apply to update algo4_calibrated/engine.py")

    print("\n" + "=" * 70)
    print("  Optimization Complete!")
    print("=" * 70)

    return analysis["weighted_mae"]


if __name__ == "__main__":
    main()
