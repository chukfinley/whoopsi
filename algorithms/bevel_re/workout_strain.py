"""
Bevel / Superset strain intensity math.

Reverse-engineered from the decrypted arm64 Mach-O
(bevel/extracted/Payload/Superset.app/Superset).

Two layers:

  1. day_strain_score(...)  — the EXACT, verified day-level strain transform.
     Function FUN_1010dfb50 (callee of calculateDayStrainScore @ 0x1010d8720).
     Every constant decoded from instruction bytes (see workout_strain.md):
         passiveCardioScore = atan(totalSteps / 7000) * 16
         workoutUnitsTotal  = 16 + 16 + sum(muscularUnits) + sum(cardioUnits)
         workoutCardio      = atan(workoutUnitsTotal / 20000) * 66
         StrainScore        = passiveCardioScore + workoutCardio
     atan is libm atanf (radians). HIGH confidence.

  2. trimp_banister(...)  — a REFERENCE estimator for a single workout's
     cardioStrainUnits (== the persisted `trimp` field). The exact HR->TRIMP
     formula is computed at workout-ingest time and stored as a Decimal; it is
     NOT inline in calculateDayStrainScore. This is a standard TRIMP/Edwards
     model to be calibrated against ground-truth `trimp` values. CLEARLY an
     estimate, not an extracted formula.

See workout_strain.md for disassembly addresses, byte-verified constants, and
confidence levels.
"""

from __future__ import annotations
import math
from typing import Iterable, Sequence


# ---------------------------------------------------------------------------
# 1. Day strain transform  (HIGH confidence — byte-verified)
# ---------------------------------------------------------------------------

# Constants decoded from FUN_1010dfb50 (float32 immediates):
STRAIN_STEP_NORM = 7000.0      # 0x45dac000
STRAIN_PASSIVE_GAIN = 16.0     # 0x41800000  (also the two base workout credits)
STRAIN_WORKOUT_NORM = 20000.0  # 0x469c4000
STRAIN_WORKOUT_GAIN = 66.0     # 0x42840000
STRAIN_BASE_CREDIT = 16.0      # 0x41800000  (two of these added into workout units)


def passive_cardio_score(total_steps: float) -> float:
    """Steps -> passive (non-workout) cardio strain.

        passiveCardioScore = atan(total_steps / 7000) * 16        (atan in radians)

    Saturates at (pi/2)*16 ~= 25.13. HIGH confidence.
    """
    return math.atan(total_steps / STRAIN_STEP_NORM) * STRAIN_PASSIVE_GAIN


def workout_cardio_score(muscular_units: Iterable[float],
                         cardio_units: Iterable[float]) -> float:
    """Per-workout strain units -> workout cardio strain.

        workoutUnitsTotal = 16 + 16 + sum(muscularUnits) + sum(cardioUnits)
        workoutCardio     = atan(workoutUnitsTotal / 20000) * 66   (atan in radians)

    The two 16.0 are fixed base credits seen as `uVar23`,`uVar24` (0x41800000)
    that are added into the workout-units sum before the saturator.
    Saturates at (pi/2)*66 ~= 103.67. HIGH confidence.
    """
    units = (STRAIN_BASE_CREDIT + STRAIN_BASE_CREDIT
             + float(sum(muscular_units)) + float(sum(cardio_units)))
    return math.atan(units / STRAIN_WORKOUT_NORM) * STRAIN_WORKOUT_GAIN


def day_strain_score(total_steps: float,
                     muscular_units: Iterable[float] | None = None,
                     cardio_units: Iterable[float] | None = None) -> dict:
    """Reconstructed Bevel day Strain Score (FUN_1010dfb50).

    Inputs
    ------
    total_steps     : the day's total step count (sum used as `totalSteps`).
    muscular_units  : per-workout `muscularStrainUnits` (strength workouts).
    cardio_units    : per-workout `cardioStrainUnits` (== persisted `trimp`).

    Returns dict with the same decomposition the app logs:
        passive_cardio_score, workout_cardio, strain_score  (scale ~0..130).

    Confidence: HIGH (formula + all constants byte-verified).
    """
    muscular_units = list(muscular_units or [])
    cardio_units = list(cardio_units or [])
    p = passive_cardio_score(total_steps)
    w = workout_cardio_score(muscular_units, cardio_units)
    return {
        "passive_cardio_score": p,
        "workout_cardio": w,
        "strain_score": p + w,
        "workout_units_total": (STRAIN_BASE_CREDIT + STRAIN_BASE_CREDIT
                                + sum(muscular_units) + sum(cardio_units)),
    }


# ---------------------------------------------------------------------------
# 2. Per-workout TRIMP / cardioStrainUnits  (LOW — reference estimate, NOT extracted)
# ---------------------------------------------------------------------------

def trimp_banister(hr_series: Sequence[float],
                   *,
                   dt_minutes: float,
                   rest_hr: float,
                   max_hr: float,
                   sex: str = "male") -> float:
    """REFERENCE estimator for a single workout's cardioStrainUnits (`trimp`).

    NOT extracted from the binary — the on-device per-workout TRIMP is computed
    at ingest and persisted as a Decimal. This is the classic Banister TRIMP,
    given here so day_strain_score can be exercised end-to-end and calibrated
    against real `trimp` values.

        for each HR sample:
            x     = (hr - rest_hr) / (max_hr - rest_hr)          # HR reserve frac, clamp [0,1]
            wt    = 0.64 * exp(1.92 * x)   (male)  | 0.86*exp(1.67*x) (female)
            trimp += dt_minutes * x * wt

    The app text ("time spent in personalized HR zones from max HR, rises with
    higher+longer elevated HR") is consistent with this family. Calibrate the
    coefficients/scale to the persisted `trimp` before trusting magnitudes.
    """
    if max_hr <= rest_hr:
        return 0.0
    a, b = (0.64, 1.92) if sex == "male" else (0.86, 1.67)
    total = 0.0
    for hr in hr_series:
        x = (hr - rest_hr) / (max_hr - rest_hr)
        x = max(0.0, min(1.0, x))
        total += dt_minutes * x * (a * math.exp(b * x))
    return total


def trimp_edwards(zone_minutes: Sequence[float]) -> float:
    """REFERENCE Edwards zone TRIMP: sum_i minutes_i * (i+1), i over 5 zones.

    Matches the 'time-in-zone' description more literally than Banister and maps
    cleanly to StrainZoneMetric.durationMinutes. Reference only (not extracted).
    zone_minutes = [z1, z2, z3, z4, z5] minutes.
    """
    return sum(m * (i + 1) for i, m in enumerate(zone_minutes))


if __name__ == "__main__":
    # smoke test: a ~10k-step day with one moderate cardio workout
    cardio = [trimp_banister([130, 145, 150, 140, 135] * 12,  # 60 samples
                             dt_minutes=1.0, rest_hr=55, max_hr=190)]
    print("per-workout cardioStrainUnits (est):", round(cardio[0], 1))
    print(day_strain_score(total_steps=10000,
                           muscular_units=[],
                           cardio_units=cardio))
    # saturation ceilings
    print("passive max:", round(math.atan(1e9) * 16, 2),
          "workout max:", round(math.atan(1e9) * 66, 2))
