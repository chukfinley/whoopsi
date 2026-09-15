"""Cardio / fitness age. GenieMax docs/HOW-IT-WORKS.md section 8.

    age_VO2    = 20 + (base - VO2max) / slope     base 38 (M) / 33 (F)
                                                  slope 0.325 (M) / 0.30 (F)
    FitnessAge = age_VO2 + d_RHR + d_bodyfat + d_muscle
"""
from __future__ import annotations

import math

BASE_M, BASE_F = 38.0, 33.0
SLOPE_M, SLOPE_F = 0.325, 0.30


def vo2_age(vo2max: float, sex: str = "male") -> float:
    base = BASE_M if sex == "male" else BASE_F
    slope = SLOPE_M if sex == "male" else SLOPE_F
    if not math.isfinite(vo2max):
        return float("nan")
    return 20.0 + (base - vo2max) / slope


def fitness_age(vo2max: float, rhr: float, sex: str = "male",
                body_fat: float | None = None, muscle_index: float | None = None,
                rhr_reference: float = 60.0) -> float:
    """Each modifier nudges the VO2-derived age. A resting HR below the
    reference buys years back; above it costs them."""
    a = vo2_age(vo2max, sex)
    if not math.isfinite(a):
        return float("nan")
    d_rhr = (rhr - rhr_reference) * 0.15 if math.isfinite(rhr) else 0.0
    d_fat = 0.0
    if body_fat is not None:
        ref = 0.18 if sex == "male" else 0.25
        d_fat = (body_fat - ref) * 40.0
    d_muscle = -muscle_index * 2.0 if muscle_index is not None else 0.0
    return a + d_rhr + d_fat + d_muscle
