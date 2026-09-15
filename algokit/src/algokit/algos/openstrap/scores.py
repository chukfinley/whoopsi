"""OpenStrap's daily scores. Note how different the shapes are from GenieMax:

    Recovery = clamp(50 + 25*z, 0, 100),  z = log-normal z-score of tonight's
               RMSSD against the personal baseline
    Strain   = min(21, ln(TRIMP + 1) / ln(1.5))
    Stress   = log-normal z-score of the Baevsky stress index

Both toolkits consume the same RMSSD and the same TRIMP and disagree on how to
turn them into a number. That disagreement is the whole reason to have both.
"""
from __future__ import annotations

import math

import numpy as np

MIN_BASELINE_NIGHTS = 5
FULL_CONFIDENCE_NIGHTS = 21


def _lognormal_z(value: float, baseline: list[float]) -> tuple[float | None, float | None]:
    usable = [x for x in baseline if x and x > 0]
    if value is None or value <= 0 or len(usable) < MIN_BASELINE_NIGHTS:
        return None, None
    ln = np.log(usable)
    mean = float(ln.mean())
    sd = float(ln.std(ddof=1)) if len(ln) > 1 else 0.0
    base = math.exp(mean)
    if sd <= 0:
        return None, base
    return (math.log(value) - mean) / sd, base


def recovery(rmssd_today: float | None, baseline_rmssd: list[float]) -> dict:
    z, base = _lognormal_z(rmssd_today, baseline_rmssd)
    usable = len([x for x in baseline_rmssd if x and x > 0])
    if z is None:
        return {"score": None, "rmssd": rmssd_today, "baseline_rmssd": base,
                "z": None, "confidence": 0.2 if base else 0.0}
    score = max(0.0, min(100.0, round(50 + 25 * z)))
    return {"score": float(score), "rmssd": rmssd_today, "baseline_rmssd": base,
            "z": z, "confidence": min(1.0, usable / FULL_CONFIDENCE_NIGHTS)}


def strain(hr_minutes: list[float], rhr: float, max_hr: float, sex: str = "male") -> dict:
    k, b = (0.86, 1.67) if sex == "female" else (0.64, 1.92)
    denom = max_hr - rhr
    trimp = 0.0
    worn = 0
    if denom > 0:
        for hr in hr_minutes:
            if hr is None or hr <= 0:
                continue
            worn += 1
            ratio = min(1.0, max(0.0, (hr - rhr) / denom))
            trimp += ratio * k * math.exp(b * ratio)
    score = min(21.0, math.log(trimp + 1) / math.log(1.5)) if trimp > 0 else 0.0
    return {"score": score, "trimp": trimp, "max_hr_used": max_hr,
            "confidence": min(1.0, worn / 30.0)}


def stress(si_today: float | None, baseline_si: list[float]) -> dict:
    z, base = _lognormal_z(si_today, baseline_si)
    if z is None:
        return {"score": None, "si": si_today, "z": None}
    score = max(0.0, min(100.0, round(50 + 25 * z)))
    return {"score": float(score), "si": si_today, "z": z, "baseline_si": base}
