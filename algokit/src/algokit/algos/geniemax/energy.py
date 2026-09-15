"""Energy expenditure. GenieMax docs/HOW-IT-WORKS.md section 7.

    Keytel 2005, kcal/min:
      male   E = (-55.0969 + 0.6309*HR + 0.1988*w + 0.2017*a) / 4.184
      female E = (-20.4022 + 0.4472*HR - 0.1263*w + 0.0740*a) / 4.184
    Mifflin-St Jeor BMR  = 10w + 6.25h - 5a + s     (s = +5 male, -161 female)
    Katch-McArdle  BMR   = 370 + 21.6*LBM,  LBM = w*(1 - bodyfat)
    Day blend            = w*E_HR + (1-w)*E_accel,
                           w = clamp((HRR - 0.30) / (0.50 - 0.30), 0, 1)
    steps -> km          = steps * (h*0.414) / 1000
    kcal from distance   = km * w * 0.74
    kcal from MET        = MET * 3.5 * w / 200 * minutes
"""
from __future__ import annotations

import numpy as np

KCAL_PER_KJ = 1.0 / 4.184


def keytel_kcal_per_min(hr, weight_kg: float, age: float, sex: str = "male"):
    hr = np.asarray(hr, dtype=float)
    if sex == "female":
        kj = -20.4022 + 0.4472 * hr - 0.1263 * weight_kg + 0.0740 * age
    else:
        kj = -55.0969 + 0.6309 * hr + 0.1988 * weight_kg + 0.2017 * age
    return np.clip(kj * KCAL_PER_KJ, 0.0, None)


def bmr_mifflin(weight_kg: float, height_cm: float, age: float, sex: str = "male") -> float:
    s = 5.0 if sex == "male" else -161.0
    return 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age + s


def bmr_katch(lean_mass_kg: float) -> float:
    return 370.0 + 21.6 * lean_mass_kg


def rmr_kcal_per_min(weight_kg: float, height_cm: float, age: float,
                     sex: str = "male", lean_mass_kg: float | None = None) -> float:
    bmr = bmr_katch(lean_mass_kg) if lean_mass_kg else bmr_mifflin(weight_kg, height_cm, age, sex)
    return bmr / (24.0 * 60.0)


def hr_trust_weight(hrr):
    """How much to believe the HR path vs the motion path. Below 30% HRR the
    optical HR is noise-dominated at rest; above 50% it is the better signal."""
    return np.clip((np.asarray(hrr, dtype=float) - 0.30) / (0.50 - 0.30), 0.0, 1.0)


def steps_to_km(steps: float, height_cm: float) -> float:
    return steps * (height_cm * 0.414) / 1000.0


def kcal_from_distance(km: float, weight_kg: float) -> float:
    return km * weight_kg * 0.74


def kcal_from_met(met: float, weight_kg: float, minutes: float) -> float:
    return met * 3.5 * weight_kg / 200.0 * minutes


def blended_kcal(hr, hrr, dt_min, weight_kg: float, height_cm: float, age: float,
                 sex: str = "male", lean_mass_kg: float | None = None) -> float:
    """Per-sample blend of the HR path and a resting-metabolic floor.

    Where HR is absent or the band is off the wrist we fall back to RMR, so a
    day with gaps degrades to "at least you were alive", never to zero.
    """
    hr = np.asarray(hr, dtype=float)
    dt = np.asarray(dt_min, dtype=float)
    w = hr_trust_weight(hrr)
    rmr = rmr_kcal_per_min(weight_kg, height_cm, age, sex, lean_mass_kg)
    e_hr = keytel_kcal_per_min(hr, weight_kg, age, sex)
    e_hr = np.where(np.isfinite(e_hr), e_hr, rmr)
    per_min = w * e_hr + (1.0 - w) * rmr
    return float(np.nansum(per_min * dt))
