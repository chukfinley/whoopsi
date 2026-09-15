"""Strain and training load. GenieMax docs/HOW-IT-WORKS.md section 3.

    dTRIMP   = dt * x * 0.64*e^(1.92x)   (male)      x = HRR, dt in minutes
               dt * x * 0.86*e^(1.67x)   (female)
    strain   = 21 * (1 - e^(-TRIMP/tau))            in [0,21]
    CTL_t    = CTL_{t-1}*kc + L_t*(1-kc),  kc = e^(-1/42)
    ATL_t    = ATL_{t-1}*ka + L_t*(1-ka),  ka = e^(-1/7)
    TSB      = CTL - ATL
    ACWR     = acute(7d) / chronic(28d)
    TSBnorm  = 100 / (1 + e^(-TSB/10))

NOTE on `tau`: the upstream doc states the strain form but not the constant.
It is a free scaling parameter here (default 100.0) and is the first thing to
fit when calibrating against a reference. Everything else is a published
constant and must not be touched.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TAU_DEFAULT = 100.0
K_FITNESS = math.exp(-1.0 / 42.0)
K_FATIGUE = math.exp(-1.0 / 7.0)


def trimp_increment(hrr, dt_min, sex: str = "male"):
    """Banister TRIMP. Scalar or array."""
    x = np.asarray(hrr, dtype=float)
    dt = np.asarray(dt_min, dtype=float)
    if sex == "female":
        return dt * x * 0.86 * np.exp(1.67 * x)
    return dt * x * 0.64 * np.exp(1.92 * x)


def trimp_total(hrr: np.ndarray, dt_min: np.ndarray, sex: str = "male") -> float:
    return float(np.nansum(trimp_increment(hrr, dt_min, sex)))


def day_strain(trimp: float, tau: float = TAU_DEFAULT) -> float:
    if not math.isfinite(trimp) or trimp <= 0:
        return 0.0
    return float(21.0 * (1.0 - math.exp(-trimp / tau)))


@dataclass
class Load:
    ctl: float   # chronic training load / "fitness"
    atl: float   # acute training load / "fatigue"
    tsb: float   # training stress balance = ctl - atl
    acwr: float
    tsb_norm: float


def update_load(prev: Load | None, strain_today: float, recent: list[float]) -> Load:
    """`recent` is the strain series ending with today, oldest first."""
    ctl0 = prev.ctl if prev else strain_today
    atl0 = prev.atl if prev else strain_today
    ctl = ctl0 * K_FITNESS + strain_today * (1.0 - K_FITNESS)
    atl = atl0 * K_FATIGUE + strain_today * (1.0 - K_FATIGUE)
    tsb = ctl - atl
    acute = float(np.mean(recent[-7:])) if recent else 0.0
    chronic = float(np.mean(recent[-28:])) if recent else 0.0
    acwr = acute / chronic if chronic > 1e-9 else float("nan")
    tsb_norm = 100.0 / (1.0 + math.exp(-tsb / 10.0))
    return Load(ctl, atl, tsb, acwr, tsb_norm)
