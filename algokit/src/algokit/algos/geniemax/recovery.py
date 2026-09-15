"""Recovery and readiness. GenieMax docs/HOW-IT-WORKS.md section 5.

    Recovery  = 100 * Phi( 0.55*z_HRV - 0.20*z_RHR - 0.10*z_RR + 0.15*z_Sleep )
    Readiness = 0.5*Recovery + 0.3*SleepScore + 0.2*TSBnorm - illnessPenalty

Phi is the standard-normal CDF. The sign convention is the point of the model:
HRV and sleep above your baseline push recovery up, resting HR and respiratory
rate above baseline push it down.
"""
from __future__ import annotations

import math

W_HRV, W_RHR, W_RR, W_SLEEP = 0.55, -0.20, -0.10, 0.15


def phi(z: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def recovery(z_hrv: float | None, z_rhr: float | None,
             z_rr: float | None, z_sleep: float | None) -> float | None:
    """Missing z-scores drop out of the sum (treated as "at baseline").
    Returns None if nothing at all is known yet."""
    terms = [(W_HRV, z_hrv), (W_RHR, z_rhr), (W_RR, z_rr), (W_SLEEP, z_sleep)]
    known = [(w, z) for w, z in terms if z is not None and math.isfinite(z)]
    if not known:
        return None
    s = sum(w * z for w, z in known)
    return 100.0 * phi(s)


def readiness(recovery_pct: float | None, sleep_score: float | None,
              tsb_norm: float | None, illness_penalty: float = 0.0) -> float | None:
    if recovery_pct is None:
        return None
    total = 0.5 * recovery_pct
    weight = 0.5
    if sleep_score is not None:
        total += 0.3 * sleep_score
        weight += 0.3
    if tsb_norm is not None:
        total += 0.2 * tsb_norm
        weight += 0.2
    # Renormalise when a component is missing, so a missing input does not
    # silently drag readiness toward zero.
    total = total / weight * 1.0 if weight > 0 else total
    return max(0.0, min(100.0, total - illness_penalty))


def illness_penalty(z_skin_temp: float | None, z_rr: float | None,
                    z_rhr: float | None, scale: float = 5.0) -> float:
    """Elevated skin temperature + respiratory rate + resting HR together are
    the classic "something is brewing" triad. Each z above +1 costs `scale`."""
    pen = 0.0
    for z in (z_skin_temp, z_rr, z_rhr):
        if z is not None and math.isfinite(z) and z > 1.0:
            pen += scale * min(z - 1.0, 2.0)
    return pen
