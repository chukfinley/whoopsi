"""Heart-rate zones, VO2max. GenieMax docs/HOW-IT-WORKS.md section 2.

    HRmax  = 208 - 0.7*age                        (Tanaka 2001)
    HRR    = (HR - HRrest) / (HRmax - HRrest)     (Karvonen)
    VO2max = 15.3 * HRmax / HRrest                (Uth 2004)
    Zones Z1..Z5 at %HRR bands 0.5 / 0.6 / 0.7 / 0.8 / 0.9
"""
from __future__ import annotations

import numpy as np

ZONE_EDGES = (0.5, 0.6, 0.7, 0.8, 0.9)


def hr_max(age: float) -> float:
    return 208.0 - 0.7 * age


def hr_reserve(hr, hr_rest: float, hr_max_: float):
    """Karvonen fraction, clamped to [0,1]. Scalar or array in, same out."""
    span = hr_max_ - hr_rest
    if span <= 0:
        return np.zeros_like(np.asarray(hr, dtype=float))
    return np.clip((np.asarray(hr, dtype=float) - hr_rest) / span, 0.0, 1.0)


def vo2max(hr_max_: float, hr_rest: float) -> float:
    if hr_rest <= 0:
        return float("nan")
    return 15.3 * hr_max_ / hr_rest


def zone_of(hrr: float) -> int:
    """0 = below Z1, 1..5 = Z1..Z5."""
    z = 0
    for e in ZONE_EDGES:
        if hrr >= e:
            z += 1
    return z


def minutes_per_zone(hrr: np.ndarray, dt_min: np.ndarray) -> dict[int, float]:
    out = {i: 0.0 for i in range(6)}
    for x, dt in zip(np.asarray(hrr, dtype=float), np.asarray(dt_min, dtype=float)):
        out[zone_of(float(x))] += float(dt)
    return out
