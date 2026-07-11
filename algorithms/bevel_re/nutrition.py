"""
Bevel (Superset) Nutrition scoring — Python port from RE of the v3.0.8 arm64 binary.

Three calculators:
  - food_quality_score(contributors)  -> HIGH confidence (baseline-50 additive, byte-confirmed)
  - glucose_score(metrics, baselines) -> LOW confidence (structure only; mapping not in binary)
  - day_nutrition_score(...)          -> MED confidence (overall combine + category cutoffs assumed)

See nutrition.md for the disassembly evidence and confidence notes.

Ghidra refs: FUN_100122168 (quality aggregator), FUN_1000d2248 (contributor descriptor),
FUN_1000b6dd0 (DayNutritionScores builder / GlucoseScoreCalculator.swift).
Weight table @0x1042bd5c0.
"""
from __future__ import annotations
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# 1. FOOD QUALITY SCORE  (HIGH confidence)
# ---------------------------------------------------------------------------

# Per-contributor descriptor: (weight, max_impact_points).
# weight  = the 0.0x value (2nd slot of each descriptor pair in FUN_1000d2248).
# max_impact = signed cap on the contributor's contribution to the 50 baseline.
#   beneficial  -> +10 ; detrimental -> -5 or -10.
# Resolved from table @0x1042bd5c0 + enum strings @0x104579f20.
QUALITY_CONTRIBUTORS = {
    # beneficial (add toward 100)
    "nutsSeedsLegumes": (0.10, +10.0),
    "vegetables":       (0.06, +10.0),
    "fruit":            (0.05, +10.0),
    "wholeGrains":      (0.06, +10.0),
    "fishSeafood":      (0.03, +10.0),
    "healthyOilUse":    (0.07, +10.0),
    # detrimental (subtract toward 0)
    "redMeat":          (0.09,  -5.0),
    "processedMeat":    (0.05, -10.0),
    "excessSugar":      (0.10, -10.0),   # has lower threshold 0.05 (1st descriptor slot)
    "excessSodium":     (0.06,  -5.0),   # case 9: grams thresholds 1.5g / 2.3g (case 10 alt: -10, 0g/14g)
}

QUALITY_BASELINE = 50.0


def _contributor_impact(name: str, percentage: float) -> float:
    """
    Map a single contributor to its signed point impact on the 50 baseline.

    `percentage` = fraction (0..1) of the contributor's goal/threshold met
                   (Swift coding keys: thresholdPercentage / previousPercentage).
                   For beneficial contributors, higher pct -> more positive points.
                   For detrimental contributors, higher pct (more of the bad food)
                   -> more negative points.

    Confidence: MED. The transform `weight*100*pct, capped at max_impact` is inferred
    from weight magnitudes (0.03..0.10) * 100 == the +-5/+-10 caps. The aggregator itself
    (FUN_100122168) only byte-confirms: start 50, add per-contributor points, clamp [1,100].
    """
    if name not in QUALITY_CONTRIBUTORS:
        return 0.0
    weight, max_impact = QUALITY_CONTRIBUTORS[name]
    pct = max(0.0, min(1.0, percentage))
    raw = weight * 100.0 * pct          # 0 .. (weight*100) points of magnitude
    if max_impact >= 0:                 # beneficial: positive points
        return min(raw, max_impact)
    else:                               # detrimental: negative points
        return max(-raw, max_impact)


def food_quality_score(contributors: dict[str, float]) -> float:
    """
    Food Quality Score, 1..100.

    contributors: {contributor_name: percentage_of_goal_met (0..1)}.
    Unlisted contributors contribute 0.

    Byte-confirmed core (FUN_100122168):
        score = 50; for c: score += impact(c); return clamp(score, 1, 100)
    """
    score = QUALITY_BASELINE
    for name, pct in contributors.items():
        score += _contributor_impact(name, pct)
    return max(1.0, min(100.0, score))


# ---------------------------------------------------------------------------
# 2. GLUCOSE SCORE  (LOW confidence — structure only)
# ---------------------------------------------------------------------------

@dataclass
class GlucoseMetrics:
    peak: float       # peak glucose mg/dL                 (contributor 0: Peak)
    exposure: float   # AUC / total elevated exposure      (contributor 1: Exposure)
    delta: float      # post-meal glucose rise / excursion (contributor 2: Delta)


@dataclass
class GlucoseBaselines:
    peak: float       # personal baseline for each metric (from glucoseBaselines)
    exposure: float
    delta: float


def _metric_subscore(value: float, baseline: float) -> float:
    """
    One glucose metric -> 0..100 sub-score vs personal baseline.
    Lower-is-better for all three (lower peak/exposure/delta = better control).

    PLACEHOLDER mapping (LOW confidence): linear penalty for exceeding baseline.
    The real curve/edges live in baseline/config data, not as binary constants.
    """
    if baseline <= 0:
        return 100.0
    ratio = value / baseline
    # at/below baseline -> 100; double the baseline -> 0; clamp.
    return max(0.0, min(100.0, 100.0 * (2.0 - ratio)))


def glucose_score(metrics: GlucoseMetrics, baselines: GlucoseBaselines) -> float:
    """
    Glucose Score 0..100 from the 3 metrics vs baselines.

    Metrics (peak/exposure/delta) are byte-confirmed from FUN_1000b6dd0; the final
    metric->subscore->combine mapping is NOT in the binary (baseline-driven). This is a
    documented placeholder: equal-weight mean of three lower-is-better sub-scores.
    Flag for empirical calibration against real Bevel output.
    """
    sub = [
        _metric_subscore(metrics.peak,     baselines.peak),
        _metric_subscore(metrics.exposure, baselines.exposure),
        _metric_subscore(metrics.delta,    baselines.delta),
    ]
    return sum(sub) / len(sub)


# ---------------------------------------------------------------------------
# 3. OVERALL DAY NUTRITION SCORE  (MED confidence)
# ---------------------------------------------------------------------------

# NutritionScoreCategory cutoffs — PLACEHOLDER (not isolated in binary).
CATEGORY_FAIR_MIN = 50.0
CATEGORY_OPTIMAL_MIN = 80.0


def nutrition_category(overall_score: float) -> str:
    """low / fair / optimal. Cutoffs are placeholders pending calibration."""
    if overall_score >= CATEGORY_OPTIMAL_MIN:
        return "optimal"
    if overall_score >= CATEGORY_FAIR_MIN:
        return "fair"
    return "low"


def day_nutrition_score(quality_score: float,
                        glucose_score_value: float | None = None) -> dict:
    """
    DayNutritionScores: {overallScore, glucoseScore, qualityScore, category}.

    Combination (MED confidence): if glucose data present, overall = mean(quality, glucose);
    otherwise overall = quality alone. The 50/50 split is assumed (no binary constant found).
    """
    if glucose_score_value is None:
        overall = quality_score
    else:
        overall = (quality_score + glucose_score_value) / 2.0
    overall = max(1.0, min(100.0, overall))
    return {
        "overallScore": overall,
        "qualityScore": quality_score,
        "glucoseScore": glucose_score_value,
        "category": nutrition_category(overall),
    }


if __name__ == "__main__":
    # quick smoke test
    q = food_quality_score({
        "vegetables": 1.0, "fruit": 1.0, "wholeGrains": 0.8,
        "nutsSeedsLegumes": 0.5, "fishSeafood": 1.0, "healthyOilUse": 0.6,
        "redMeat": 0.2, "processedMeat": 0.0, "excessSugar": 0.3, "excessSodium": 0.4,
    })
    g = glucose_score(
        GlucoseMetrics(peak=140, exposure=1200, delta=40),
        GlucoseBaselines(peak=130, exposure=1000, delta=35),
    )
    print("quality:", round(q, 1))
    print("glucose:", round(g, 1))
    print("day:", day_nutrition_score(q, g))
    print("day (no CGM):", day_nutrition_score(q))
