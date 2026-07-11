"""
Bevel / Superset — Fitness algorithms (reverse-engineered + in-app-text-confirmed).

Scope reality (from binary + Bevel's own help text):
  * CardioLoad  — COMPUTED by Bevel. ATL/CTL training-load model (Banister). HIGH on structure.
  * HR zones    — COMPUTED. Boundaries from maxHR or HR-reserve (Karvonen) or LTHR. MED on default %.
  * HR recovery — classified into bands (poor..superior) from 1-min HR drop after exercise.
  * VO2max      — NOT computed: imported verbatim from Apple Health (`HKQuantityTypeIdentifierVO2Max`).
  * Workout kcal— NOT computed: imported (HealthKit/Garmin active energy). TDEE is separate (see tdee.py).

CardioLoad source: in-app help text (verbatim): "This metric shows your short-term load (ATL) from
the last 7 days, within an optimal range that considers your long-term load (CTL) over the last 6
weeks." Daily load = the per-day strain / TRIMP (see workout_strain.py). Functions:
PhoneCardioLoadDataService.swift, CardioLoadBreakdown. Exact EWMA decay not byte-confirmed → standard
Banister time constants used (τ_ATL=7d, τ_CTL=42d); marked MED.
"""
from __future__ import annotations
from typing import Sequence, Optional
import math

# ---------------- Cardio Load (ATL / CTL) ----------------
TAU_ATL = 7.0     # days  (help text: "last 7 days")        — MED (standard Banister)
TAU_CTL = 42.0    # days  (help text: "last 6 weeks" = 42d) — MED

def _ewma_load(daily_load: Sequence[float], tau: float) -> float:
    """Exponentially-weighted training load with time constant tau (days), most-recent last."""
    if not daily_load:
        return 0.0
    a = 1.0 - math.exp(-1.0 / tau)
    v = float(daily_load[0])
    for x in daily_load[1:]:
        v = v + a * (float(x) - v)
    return v

def cardio_load(daily_load: Sequence[float]):
    """
    daily_load: chronological per-day training load (use per-day strain/TRIMP from workout_strain).
    Returns dict {atl, ctl, ratio, status}. status from ATL:CTL ratio (acute:chronic workload ratio):
      <0.8 detraining, 0.8-1.3 optimal/balanced, >1.5 overreaching (ACWR convention).
    """
    atl = _ewma_load(daily_load[-int(TAU_ATL * 3):], TAU_ATL)   # short EWMA
    ctl = _ewma_load(daily_load[-int(TAU_CTL * 3):], TAU_CTL)   # long EWMA
    ratio = (atl / ctl) if ctl > 0 else 0.0
    if ratio < 0.8:   status = "detraining"
    elif ratio <= 1.3: status = "balanced"
    elif ratio <= 1.5: status = "productive"
    else:              status = "overreaching"
    return dict(atl=atl, ctl=ctl, ratio=ratio, status=status)

# ---------------- HR zones ----------------
# Default 5-zone boundaries as fraction of the chosen reference (max-HR or HR-reserve).
# Bevel exposes methods {percentMaxHr, percentHrr (Karvonen), percentLthr, manual}.
ZONE_PCT_MAXHR = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]   # Z1..Z5 edges — MED (common default)
ZONE_PCT_HRR   = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]   # of (maxHR-restingHR), add restingHR

def hr_zones(max_hr: float, resting_hr: Optional[float] = None, method: str = "percentMaxHr"):
    """Return the 5 (lower,upper) bpm zone bounds."""
    if method == "percentHrr" and resting_hr is not None:
        rng = max_hr - resting_hr
        edges = [resting_hr + p * rng for p in ZONE_PCT_HRR]
    else:  # percentMaxHr (default)
        edges = [p * max_hr for p in ZONE_PCT_MAXHR]
    return [(round(edges[i], 1), round(edges[i + 1], 1)) for i in range(5)]

def max_hr_estimate(age: float) -> float:
    """Default max-HR when not user-set. Common 220-age (Bevel lets user override)."""
    return 220.0 - age

# ---------------- HR recovery zone ----------------
# 1-minute HR drop after peak exertion -> fitness band (HrRecoveryZone{poor,fair,good,excellent,superior}).
HRR_BANDS = [(12, "poor"), (20, "fair"), (30, "good"), (40, "excellent"), (10 ** 9, "superior")]

def hr_recovery_zone(hr_drop_1min: float) -> str:
    for thr, name in HRR_BANDS:
        if hr_drop_1min < thr:
            return name
    return "superior"


if __name__ == "__main__":
    load = [8, 10, 6, 0, 12, 9, 7, 5, 11, 8] * 5  # 50 days of daily load
    print("cardio_load:", cardio_load(load))
    print("zones(max=190):", hr_zones(190))
    print("zones HRR(max190,rest55):", hr_zones(190, 55, "percentHrr"))
    print("hr_recovery(25 bpm drop):", hr_recovery_zone(25))
