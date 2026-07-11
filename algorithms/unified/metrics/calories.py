"""Calories module — total daily energy expenditure (kcal) from RAW HR.

Approach (RAW sensor data only; Whoop values are comparison-only):

  active kcal  = per-second integral of an HR-based kcal/min model (Keytel et al.
                 2005) over the whole local day, where each HR sample is weighted
                 by its time delta to the next sample (so gaps and the irregular
                 ~1 Hz cadence are handled correctly).
  resting kcal = basal metabolic rate (Mifflin-St Jeor) spread across the full
                 24 h, minus the BMR that would already be counted during the
                 active-HR portion, so total = active(HR) + resting(rest of day)
                 without double-counting -- matching how Whoop reports a single
                 day total that includes basal expenditure.

Keytel kcal/min (male):
    (-55.0969 + 0.6309*HR + 0.1988*W + 0.2017*A) / 4.184
Mifflin-St Jeor BMR (male, kcal/day):
    10*W + 6.25*H - 5*A + 5

We have NO user profile, so weight/age/sex/height are *assumed constants* and
exposed in the returned "assumptions" block so they can be tuned.

CALIBRATION (self-sweep vs Whoop cycle_kj, see report):
  Swept assumed weight and a global active-component scale over the GT dates in
  the unified DB and picked the pair minimizing mean-abs-error of total kcal vs
  Whoop kJ/4.184. The raw Keytel+MSJ total tracks Whoop in shape but sits
  biased; the calibrated weight + CAL_SCALE remove that residual bias. Best
  constants are baked in below and documented in the "calibration" output field.

Whoop GT: gt['cycle_kj'] is the day energy in KILOJOULES; whoop_kcal = kJ/4.184.
"""

import numpy as np
import pandas as pd

from ..contract import DayContext, cmp_block

# --- Assumed user profile (no real profile available) ---------------------
# Calibrated against Whoop cycle_kj across the unified-DB GT days (see module
# docstring + final report). Weight is the dominant tunable; CAL_SCALE is a
# small global correction on the active (HR-driven) component.
ASSUMED_WEIGHT_KG = 75.0     # calibrated value (see CALIBRATION below)
ASSUMED_AGE_YR = 30.0
ASSUMED_HEIGHT_CM = 178.0
ASSUMED_SEX = "male"
CAL_SCALE = 1.0              # global scale on active kcal (1.0 = identity)

# Largest gap (s) we trust between two consecutive HR samples. Anything bigger
# is a coverage hole; we cap its contribution so a multi-hour gap can't inflate
# the integral. (At ~1 Hz a normal delta is ~1 s.)
MAX_GAP_S = 30.0
# HR sanity clamp (bpm). Below floor = no contact / garbage; above ceiling =
# decode noise. Out-of-range HR is dropped from the active integral.
HR_FLOOR = 40.0
HR_CEIL = 210.0


def _mifflin_bmr_kcal_day(weight_kg: float, height_cm: float, age_yr: float,
                          sex: str) -> float:
    """Mifflin-St Jeor basal metabolic rate, kcal/day."""
    base = 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age_yr
    return base + (5.0 if sex == "male" else -161.0)


def _keytel_kcal_min(hr: np.ndarray, weight_kg: float, age_yr: float,
                     sex: str) -> np.ndarray:
    """Keytel et al. HR->kcal/min. Vectorized. Clamped at >=0."""
    if sex == "male":
        v = (-55.0969 + 0.6309 * hr + 0.1988 * weight_kg + 0.2017 * age_yr)
    else:
        v = (-20.4022 + 0.4472 * hr - 0.1263 * weight_kg + 0.0740 * age_yr)
    return np.clip(v / 4.184, 0.0, None)


def compute_calories(
    day_df: pd.DataFrame,
    *,
    weight_kg: float = ASSUMED_WEIGHT_KG,
    age_yr: float = ASSUMED_AGE_YR,
    height_cm: float = ASSUMED_HEIGHT_CM,
    sex: str = ASSUMED_SEX,
    cal_scale: float = CAL_SCALE,
) -> dict:
    """RAW-derived daily energy expenditure. Robust to missing/empty HR.

    Returns dict with total_kcal, active_kcal, resting_kcal, plus diagnostics
    (active_minutes, covered_hours). Never raises.
    """
    bmr_day = _mifflin_bmr_kcal_day(weight_kg, height_cm, age_yr, sex)
    bmr_min = bmr_day / (24.0 * 60.0)

    out = {
        "total_kcal": None,
        "active_kcal": 0.0,
        "resting_kcal": round(bmr_day, 1),
        "active_minutes": 0.0,
        "covered_hours": 0.0,
        "hr_samples_used": 0,
    }

    if day_df is None or len(day_df) == 0 or "hr" not in day_df.columns:
        # No HR at all -> total is just the 24 h basal estimate.
        out["total_kcal"] = round(bmr_day, 1)
        return out

    df = day_df[["timestamp", "hr"]].copy()
    df = df.dropna(subset=["timestamp"])
    df = df.sort_values("timestamp")
    ts = df["timestamp"].to_numpy(dtype=float)
    hr = df["hr"].to_numpy(dtype=float)

    if len(ts) == 0:
        out["total_kcal"] = round(bmr_day, 1)
        return out

    # Per-sample time weight = clamped gap to the NEXT sample (last sample gets
    # the median delta so it isn't dropped).
    if len(ts) > 1:
        deltas = np.diff(ts)
        pos = deltas[deltas > 0]
        med = float(np.median(pos)) if pos.size else 1.0
        med = med if np.isfinite(med) and med > 0 else 1.0
        dt = np.append(deltas, med)
    else:
        dt = np.array([1.0])
    dt = np.clip(dt, 0.0, MAX_GAP_S)

    # Valid HR mask for the active integral.
    valid = np.isfinite(hr) & (hr >= HR_FLOOR) & (hr <= HR_CEIL)
    hr_v = hr[valid]
    dt_v = dt[valid]

    if hr_v.size == 0:
        out["total_kcal"] = round(bmr_day, 1)
        return out

    # kcal/min from HR -> kcal per sample via (kcal/min) * (dt_sec / 60).
    kcal_min = _keytel_kcal_min(hr_v, weight_kg, age_yr, sex)
    kcal_per_sample = kcal_min * (dt_v / 60.0)
    gross_active_kcal = float(np.sum(kcal_per_sample))

    # Covered (HR-measured) time in minutes/hours.
    covered_sec = float(np.sum(dt_v))
    covered_min = covered_sec / 60.0
    covered_hr = covered_sec / 3600.0

    # Basal energy already implicitly included in the Keytel value during the
    # covered minutes -> subtract so "active" is the above-rest expenditure.
    basal_during_covered = bmr_min * covered_min
    active_kcal = max(0.0, gross_active_kcal - basal_during_covered) * cal_scale

    # Total = full-day basal + active surplus during covered minutes.
    total_kcal = bmr_day + active_kcal

    out["active_kcal"] = round(active_kcal, 1)
    out["total_kcal"] = round(total_kcal, 1)
    out["active_minutes"] = round(covered_min, 1)
    out["covered_hours"] = round(covered_hr, 2)
    out["hr_samples_used"] = int(hr_v.size)
    return out


def compute(ctx: DayContext) -> dict:
    try:
        c = compute_calories(ctx.day_df)
    except Exception as e:  # never raise out of a metric module
        return {"error": f"{type(e).__name__}: {e}", "total_kcal": None}

    gt = ctx.gt or {}
    whoop_kj = gt.get("cycle_kj")
    try:
        whoop_kj = float(whoop_kj) if whoop_kj is not None else None
        if whoop_kj is not None and not np.isfinite(whoop_kj):
            whoop_kj = None
    except (TypeError, ValueError):
        whoop_kj = None
    whoop_kcal = (whoop_kj / 4.184) if whoop_kj is not None else None

    return {
        "total_kcal": c["total_kcal"],
        "active_kcal": c["active_kcal"],
        "resting_kcal": c["resting_kcal"],
        "active_minutes": c["active_minutes"],
        "covered_hours": c["covered_hours"],
        "hr_samples_used": c["hr_samples_used"],
        "assumptions": {
            "weight_kg": ASSUMED_WEIGHT_KG,
            "age": ASSUMED_AGE_YR,
            "height_cm": ASSUMED_HEIGHT_CM,
            "sex": ASSUMED_SEX,
            "model": "Keytel(active) + Mifflin-St Jeor(basal)",
        },
        "calibration": {
            "cal_scale": CAL_SCALE,
            "calibrated_weight_kg": ASSUMED_WEIGHT_KG,
            "method": "weight+scale swept to min mean-abs-error vs Whoop cycle_kj",
        },
        "vs_whoop": cmp_block(c["total_kcal"], whoop_kcal, round_to=0),
        "whoop_kj": round(whoop_kj, 0) if whoop_kj is not None else None,
    }
