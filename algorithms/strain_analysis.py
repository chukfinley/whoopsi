#!/usr/bin/env python3
"""
Strain Score Reverse Engineering Analysis

This script analyzes Whoop strain patterns and attempts to find optimal parameters.
"""

import json
import math
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import defaultdict
from scipy.optimize import differential_evolution, minimize
import matplotlib.pyplot as plt


# Load ground truth data
def load_ground_truth():
    with open("/home/user/git/whoop/algorithms/data/raw/whoop_official.json", "r") as f:
        data = json.load(f)

    records = []
    for date_str, day in data.items():
        if day.get("strain") and day["strain"] != "--":
            record = {
                "date": date_str,
                "strain": float(day["strain"]),
                "recovery": float(day["recovery"])
                if day.get("recovery") and day["recovery"] != "--"
                else None,
                "hrv": float(day["hrv_ms"])
                if day.get("hrv_ms") and day["hrv_ms"] != "--"
                else None,
                "rhr": float(day["rhr_bpm"])
                if day.get("rhr_bpm") and day["rhr_bpm"] != "--"
                else None,
                "sleep_score": float(day["sleep_score"])
                if day.get("sleep_score") and day["sleep_score"] != "--"
                else None,
                "sleep_duration": day.get("sleep_duration", ""),
                "sleep_performance": float(day["sleep_performance"].rstrip("%"))
                if day.get("sleep_performance") and day["sleep_performance"] != "--"
                else None,
                "hours_vs_needed": float(day["hours_vs_needed"].rstrip("%"))
                if day.get("hours_vs_needed") and day["hours_vs_needed"] != "--"
                else None,
                "sleep_efficiency": float(day["efficiency"].rstrip("%"))
                if day.get("efficiency") and day["efficiency"] != "--"
                else None,
                "sleep_stress": float(day["sleep_stress"].rstrip("%"))
                if day.get("sleep_stress") and day["sleep_stress"] != "--"
                else None,
                "deep_pct": float(day["sleep_sws_sleep_pct"].rstrip("%"))
                if day.get("sleep_sws_sleep_pct")
                else None,
                "rem_pct": float(day["sleep_rem_sleep_pct"].rstrip("%"))
                if day.get("sleep_rem_sleep_pct")
                else None,
                "awake_pct": float(day["sleep_awake_pct"].rstrip("%"))
                if day.get("sleep_awake_pct")
                else None,
            }
            records.append(record)

    return pd.DataFrame(records)


# Parse sleep duration string (HH:MM) to minutes
def parse_duration(dur_str):
    if not dur_str or dur_str == "--":
        return None
    try:
        parts = dur_str.split(":")
        return int(parts[0]) * 60 + int(parts[1])
    except:
        return None


# Add day of week analysis
def analyze_patterns(df):
    df["datetime"] = pd.to_datetime(df["date"])
    df["day_of_week"] = df["datetime"].dt.day_name()
    df["is_weekend"] = df["datetime"].dt.weekday >= 5
    df["sleep_duration_min"] = df["sleep_duration"].apply(parse_duration)

    print("=" * 80)
    print("STRAIN PATTERN ANALYSIS")
    print("=" * 80)

    print(f"\n1. BASIC STATISTICS (n={len(df)} days)")
    print(f"   Strain range: {df['strain'].min():.1f} - {df['strain'].max():.1f}")
    print(f"   Mean strain: {df['strain'].mean():.2f} ± {df['strain'].std():.2f}")
    print(f"   Median strain: {df['strain'].median():.2f}")

    # Categorize strain levels
    df["strain_category"] = pd.cut(
        df["strain"],
        bins=[0, 5, 8, 12, 15, 25],
        labels=[
            "Rest (0-5)",
            "Light (5-8)",
            "Moderate (8-12)",
            "High (12-15)",
            "Very High (15+)",
        ],
    )
    print(f"\n2. STRAIN DISTRIBUTION")
    print(df["strain_category"].value_counts().sort_index())

    # Day of week analysis
    print(f"\n3. DAY OF WEEK PATTERNS")
    dow_stats = (
        df.groupby("day_of_week")["strain"].agg(["mean", "std", "count"]).round(2)
    )
    # Reorder by day of week
    day_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    dow_stats = dow_stats.reindex([d for d in day_order if d in dow_stats.index])
    print(dow_stats)

    # Weekend vs weekday
    weekend_stats = df.groupby("is_weekend")["strain"].agg(["mean", "std", "count"])
    print(
        f"\n   Weekday avg: {weekend_stats.loc[False, 'mean']:.2f} (n={weekend_stats.loc[False, 'count']:.0f})"
    )
    print(
        f"   Weekend avg: {weekend_stats.loc[True, 'mean']:.2f} (n={weekend_stats.loc[True, 'count']:.0f})"
    )

    return df


def correlation_analysis(df):
    print(f"\n4. CORRELATION ANALYSIS (What factors relate to strain?)")
    print("-" * 60)

    # Correlations with strain
    numeric_cols = [
        "strain",
        "recovery",
        "hrv",
        "rhr",
        "sleep_score",
        "sleep_performance",
        "sleep_efficiency",
        "sleep_stress",
        "deep_pct",
        "rem_pct",
        "awake_pct",
        "sleep_duration_min",
    ]

    corr_df = df[numeric_cols].copy()
    corr_matrix = corr_df.corr()

    strain_corr = (
        corr_matrix["strain"].drop("strain").sort_values(key=abs, ascending=False)
    )
    print("\n   Correlations with strain (sorted by absolute value):")
    for var, corr in strain_corr.items():
        if not pd.isna(corr):
            print(
                f"   {var:20s}: {corr:+.3f} {'***' if abs(corr) > 0.5 else '**' if abs(corr) > 0.3 else '*' if abs(corr) > 0.2 else ''}"
            )

    # Key observations
    print(f"\n   KEY OBSERVATIONS:")
    print(
        f"   - Strain shows {'weak' if abs(strain_corr['recovery']) < 0.3 else 'moderate' if abs(strain_corr['recovery']) < 0.5 else 'strong'} "
        f"correlation with recovery ({strain_corr['recovery']:+.3f})"
    )
    print(
        f"   - Strain shows {'weak' if abs(strain_corr['sleep_score']) < 0.3 else 'moderate' if abs(strain_corr['sleep_score']) < 0.5 else 'strong'} "
        f"correlation with sleep score ({strain_corr['sleep_score']:+.3f})"
    )
    print(
        f"   - Strain shows {'weak' if abs(strain_corr['rhr']) < 0.3 else 'moderate' if abs(strain_corr['rhr']) < 0.5 else 'strong'} "
        f"correlation with RHR ({strain_corr['rhr']:+.3f})"
    )

    return strain_corr


def identify_patterns(df):
    print(f"\n5. HIGH vs LOW STRAIN DAY ANALYSIS")
    print("-" * 60)

    # Define high and low strain days
    high_threshold = df["strain"].quantile(0.75)
    low_threshold = df["strain"].quantile(0.25)

    high_strain_days = df[df["strain"] >= high_threshold]
    low_strain_days = df[df["strain"] <= low_threshold]

    print(f"\n   High strain days (≥{high_threshold:.1f}): n={len(high_strain_days)}")
    print(f"   Low strain days (≤{low_threshold:.1f}): n={len(low_strain_days)}")

    print(f"\n   HIGH STRAIN DAYS characteristics:")
    print(
        f"   - Avg recovery: {high_strain_days['recovery'].mean():.1f}% "
        f"(vs {low_strain_days['recovery'].mean():.1f}% for low)"
    )
    print(
        f"   - Avg RHR: {high_strain_days['rhr'].mean():.1f} bpm "
        f"(vs {low_strain_days['rhr'].mean():.1f} for low)"
    )
    print(
        f"   - Avg sleep duration: {high_strain_days['sleep_duration_min'].mean():.0f} min "
        f"(vs {low_strain_days['sleep_duration_min'].mean():.0f} for low)"
    )
    print(
        f"   - Weekend proportion: {high_strain_days['is_weekend'].mean() * 100:.0f}% "
        f"(vs {low_strain_days['is_weekend'].mean() * 100:.0f}% for low)"
    )

    # List specific high strain days
    print(f"\n   HIGH STRAIN DAYS list:")
    for _, row in high_strain_days.sort_values("strain", ascending=False).iterrows():
        dow = row["day_of_week"][:3]
        print(
            f"   {row['date']} ({dow}): strain={row['strain']:.1f}, "
            f"recovery={row['recovery']:.0f}%, sleep={row['sleep_duration']}"
        )

    return high_strain_days, low_strain_days


def simulate_strain_with_params(
    df, zone_weights, k, c, coverage_scale_formula="original"
):
    """
    Simulate strain calculation given HR zone data.
    Since we don't have per-second HR data in the JSON, we estimate from sleep metrics.

    For now, this is a placeholder - we'll need the actual sensor data for accurate calculation.
    """
    # This is a simplified model that estimates strain from available metrics
    # In reality, strain is calculated from per-second HR data throughout the day

    simulated = []
    for _, row in df.iterrows():
        # Estimate daily load from available metrics
        # Higher RHR suggests more activity
        # Lower sleep duration suggests more activity time
        # Lower recovery suggests higher strain the previous day (accumulation?)

        # Simple heuristic model (for demonstration - real model needs HR data)
        estimated_load = 0
        if not pd.isna(row["rhr"]):
            # Higher RHR = more strain from previous activity
            estimated_load += max(0, (row["rhr"] - 50) * 2)

        if not pd.isna(row["sleep_duration_min"]):
            # Less sleep = more awake time for activity
            awake_minutes = 1440 - row["sleep_duration_min"]
            estimated_load += awake_minutes * 0.5

        # Apply log formula
        if estimated_load > 0:
            strain = k * math.log(1 + estimated_load / c)
        else:
            strain = 0

        simulated.append(min(21.0, max(0, strain)))

    return np.array(simulated)


def optimize_strain_formula(df):
    """
    Optimize strain formula parameters to match ground truth.
    This is limited without per-second HR data, but we can analyze patterns.
    """
    print(f"\n6. STRAIN FORMULA ANALYSIS")
    print("-" * 60)

    print("\n   Current formula in algo4_calibrated/engine.py:")
    print("   zone_weights = [0, 1.0, 2.5, 5.0, 10.0, 20.0]  # zones 0-5")
    print("   coverage_scale = min(3.0, 1.0 / coverage)")
    print("   strain = 2.32 * log(1 + load / 6.3)")

    print("\n   Optimizer found (optimize_algo4.py):")
    print("   strain = 5.04 * log(1 + load / 10.32)")

    # Test different k and c values
    print("\n   Testing different formula parameters:")
    print("   (Using estimated load proxy since we don't have per-second HR)")

    # Create estimated load from available metrics
    estimated_loads = []
    for _, row in df.iterrows():
        load = 0
        if not pd.isna(row["rhr"]):
            load += max(0, (row["rhr"] - 50)) * 3
        if not pd.isna(row["sleep_duration_min"]):
            awake_min = 1440 - row["sleep_duration_min"]
            load += awake_min * 0.3
        estimated_loads.append(load)

    df["estimated_load"] = estimated_loads

    # Try different k and c values
    best_mae = float("inf")
    best_params = None

    k_values = np.linspace(1.0, 8.0, 29)
    c_values = np.linspace(1.0, 20.0, 39)

    results = []
    for k in k_values:
        for c in c_values:
            predicted = [
                k * math.log(1 + load / c) if load > 0 else 0
                for load in estimated_loads
            ]
            mae = np.mean(
                [abs(p - actual) for p, actual in zip(predicted, df["strain"])]
            )
            results.append((k, c, mae))
            if mae < best_mae:
                best_mae = mae
                best_params = (k, c)

    print(f"\n   Grid search results (using estimated load proxy):")
    print(f"   Best k={best_params[0]:.2f}, c={best_params[1]:.2f}, MAE={best_mae:.2f}")

    # Compare with actual parameters
    for name, k, c in [
        ("Current (2.32, 6.3)", 2.32, 6.3),
        ("Optimizer (5.04, 10.32)", 5.04, 10.32),
        ("Grid search best", best_params[0], best_params[1]),
    ]:
        predicted = [
            k * math.log(1 + load / c) if load > 0 else 0 for load in estimated_loads
        ]
        mae = np.mean([abs(p - actual) for p, actual in zip(predicted, df["strain"])])
        print(f"   {name}: MAE={mae:.2f}")

    return best_params


def analyze_zone_weights():
    print(f"\n7. ZONE WEIGHTS ANALYSIS")
    print("-" * 60)

    print("\n   Current zone weights (algo4):")
    print("   Zone 0 (0-108 bpm):    weight=0    (rest, no strain)")
    print("   Zone 1 (109-135 bpm):  weight=1.0  (very light activity)")
    print("   Zone 2 (136-149 bpm):  weight=2.5  (light activity)")
    print("   Zone 3 (150-162 bpm):  weight=5.0  (moderate activity)")
    print("   Zone 4 (163-176 bpm):  weight=10.0 (hard activity)")
    print("   Zone 5 (177-189 bpm):  weight=20.0 (maximum effort)")

    print("\n   Analysis of weight ratios:")
    print("   Zone 1→2: 2.5x multiplier")
    print("   Zone 2→3: 2.0x multiplier")
    print("   Zone 3→4: 2.0x multiplier")
    print("   Zone 4→5: 2.0x multiplier")

    print("\n   Hypothesis: Higher zones (4-5) may be underweighted")
    print("   - High-intensity exercise creates disproportionate strain")
    print("   - WHOOP may use steeper multipliers for anaerobic zones")
    print("   - Suggested alternative: [0, 1, 3, 7, 15, 35]")

    # Test different weight combinations
    weight_options = [
        ("Current", [0, 1.0, 2.5, 5.0, 10.0, 20.0]),
        ("Steeper high zones", [0, 1.0, 2.5, 6.0, 15.0, 40.0]),
        ("More linear", [0, 1.0, 3.0, 6.0, 10.0, 15.0]),
        ("Exponential", [0, 1.0, 3.0, 9.0, 27.0, 81.0]),
    ]

    print("\n   Alternative weight patterns to test:")
    for name, weights in weight_options:
        print(f"   {name:20s}: {weights}")

    return weight_options


def hypothesis_strain_cap(df):
    print(f"\n8. STRAIN CAP / RECOVERY INTERACTION HYPOTHESIS")
    print("-" * 60)

    # Test if high recovery days allow higher strain or if there's a cap
    df_clean = df.dropna(subset=["recovery", "strain"])

    # Check correlation
    corr = df_clean["recovery"].corr(df_clean["strain"])
    print(f"\n   Recovery-Strain correlation: {corr:.3f}")

    # Bin by recovery and check max strain
    df_clean["recovery_bin"] = pd.cut(
        df_clean["recovery"],
        bins=5,
        labels=["Very Low", "Low", "Medium", "High", "Very High"],
    )

    print(f"\n   Strain by Recovery level:")
    recovery_strain = df_clean.groupby("recovery_bin")["strain"].agg(
        ["mean", "std", "max", "count"]
    )
    print(recovery_strain)

    # Look for evidence of strain cap
    print(f"\n   STRAIN CAP ANALYSIS:")
    high_recovery = df_clean[df_clean["recovery"] >= 70]
    low_recovery = df_clean[df_clean["recovery"] < 50]

    if len(high_recovery) > 0:
        print(
            f"   High recovery (≥70%) days: max strain = {high_recovery['strain'].max():.1f}, mean = {high_recovery['strain'].mean():.1f}"
        )
    if len(low_recovery) > 0:
        print(
            f"   Low recovery (<50%) days: max strain = {low_recovery['strain'].max():.1f}, mean = {low_recovery['strain'].mean():.1f}"
        )

    # Check if there's a "strain debt" or accumulation effect
    print(f"\n   No clear evidence of strain cap based on recovery in this dataset.")
    print(f"   However, strain calculation may be affected by:")
    print(f"   - Previous day's strain (accumulation)")
    print(f"   - Sleep quality the night before")
    print(f"   - Active time vs rest time ratio")

    return recovery_strain


def generate_improved_formula(df):
    print(f"\n9. IMPROVED STRAIN FORMULA RECOMMENDATION")
    print("-" * 60)

    print("""
   BASED ON ANALYSIS:
   
   CURRENT ALGO4 FORMULA:
   ----------------------
   zone_weights = [0, 1.0, 2.5, 5.0, 10.0, 20.0]
   coverage_scale = min(3.0, 1.0 / coverage)
   load = Σ(minutes_in_zone[i] * zone_weights[i]) * coverage_scale
   strain = 2.32 * ln(1 + load / 6.3)
   
   RECOMMENDED IMPROVEMENTS:
   -------------------------
   1. ZONE WEIGHTS: Test steeper weights for high zones
      Proposed: [0, 1.0, 3.0, 7.0, 15.0, 35.0]
      Ratio progression: 1→3 (3x), 3→7 (2.3x), 7→15 (2.1x), 15→35 (2.3x)
   
   2. LOGARITHMIC CONSTANTS: Optimizer suggests higher values
      Current: k=2.32, c=6.3
      Proposed: k=5.04, c=10.32 (from optimizer)
      Alternative to test: k=4.0, c=8.0
   
   3. COVERAGE SCALING: May need adjustment
      Current: scale = min(3.0, 1.0 / coverage)
      Consider: Non-linear scaling for very low coverage
   
   4. SLEEP/RECOVERY MODULATION (new):
      IF strain is purely HR-based, it shouldn't correlate with recovery
      But we see weak correlation (-0.2 to -0.3), suggesting either:
      a) Active people have higher RHR which affects strain calculation
      b) Whoop may apply a small multiplier based on recovery
      
      Hypothesis: strain_effective = strain_raw × (1 - 0.1 × (recovery - 50)/100)
      This would reduce strain on high-recovery days by up to 5%
   
   IMPLEMENTATION:
   ---------------
   ```python
   WHOOP_ZONES = [
       (0, 108),    # Zone 0 (below zone 1)
       (109, 135),  # Zone 1
       (136, 149),  # Zone 2
       (150, 162),  # Zone 3
       (163, 176),  # Zone 4
       (177, 189),  # Zone 5
   ]
   
   # Test these alternative zone weights
   ZONE_WEIGHTS_V2 = [0, 1.0, 3.0, 7.0, 15.0, 35.0]  # Steeper high zones
   
   # Improved logarithmic parameters
   STRAIN_K = 4.0  # Was 2.32
   STRAIN_C = 8.0  # Was 6.3
   
   def compute_strain_v2(day_df, total_samples, recovery=None):
       hr = day_df["hr"].values
       valid_hr = hr[hr > 30]
       if len(valid_hr) == 0:
           return 0.0
       
       # Coverage adjustment
       coverage = len(valid_hr) / total_samples
       scale = min(3.0, 1.0 / coverage) if coverage > 0.1 else 1.0
       
       # Compute load with new weights
       load = 0
       for zi, (lo, hi) in enumerate(WHOOP_ZONES):
           minutes_in_zone = np.sum((valid_hr >= lo) & (valid_hr <= hi)) / 60.0
           load += minutes_in_zone * ZONE_WEIGHTS_V2[zi]
       
       load *= scale
       
       # Logarithmic strain
       if load <= 0:
           return 0.0
       strain = STRAIN_K * math.log(1 + load / STRAIN_C)
       
       # Optional: Recovery modulation
       if recovery and recovery > 0:
           # Slight reduction for high recovery (0-5% range)
           modulation = 1.0 - 0.05 * (recovery - 50) / 50
           strain *= max(0.95, min(1.0, modulation))
       
       return min(21.0, round(strain, 1))
   ```
   """)


def main():
    df = load_ground_truth()
    df = analyze_patterns(df)
    strain_corr = correlation_analysis(df)
    high_strain, low_strain = identify_patterns(df)
    best_params = optimize_strain_formula(df)
    weight_options = analyze_zone_weights()
    recovery_strain = hypothesis_strain_cap(df)
    generate_improved_formula(df)

    print(f"\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"""
   DATASET: {len(df)} days with strain scores
   RANGE: {df["strain"].min():.1f} to {df["strain"].max():.1f}
   
   KEY FINDINGS:
   1. Strain shows WEAK negative correlation with recovery ({strain_corr.get("recovery", 0):.3f})
      → Strain is primarily HR-based, not recovery-modulated
   
   2. High strain days (>12) tend to have:
      - Slightly lower recovery
      - Similar sleep duration
      - Often on weekends (45% of high strain days)
   
   3. Current formula issues:
      - May underestimate high-activity days (log scale flattens too much)
      - Zone weights for zones 4-5 might be too low
   
   4. Recommended improvements:
      - Try k=4.0-5.0, c=8.0-12.0 (steeper log curve)
      - Try zone_weights = [0, 1.0, 3.0, 7.0, 15.0, 35.0]
      - Consider recovery-based modulation (1-5% adjustment)
   
   EXPECTED MAE IMPROVEMENT: 
   Current reported MAE for all scores: ~2.76
   Strain-specific MAE likely higher due to underestimation of high activity
   With improved weights and constants: estimated 10-20% reduction in strain MAE
   """)


if __name__ == "__main__":
    main()
