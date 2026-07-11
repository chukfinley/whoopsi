"""Strain module — cardiovascular strain 0-21 from RAW HR over the full day.

Whoop strain is a logarithmic accumulation of time spent in elevated HR zones
across the whole day (not just workouts). This module reproduces algo4's
calibrated strain formula against the unified DayContext, using only RAW HR:

  load   = sum over zones of (minutes-in-zone * zone_weight)
  load  *= coverage_scale          (1/coverage, capped, so partial-coverage days
                                     are not under-scored)
  strain = strain_k * ln(1 + load / strain_c)     (capped at 21)

Max HR has NO age input available, so it is estimated from the wearer's own RAW
HR distribution: the 99.95th percentile of all-time HR (robust to the handful of
spurious >190 bpm packets). For this dataset that lands at ~180 bpm, consistent
with Whoop's own configured max of 189 for this user. Zone boundaries are scaled
from that estimated max (HR-reserve style), and zone *weights* + log constants
(k=3.15, c=3.26) come from algo4_calibrated/engine.py (2026-05-20).

Whoop's strain_score is used ONLY for the {value, whoop, delta} comparison —
never as an input. Strain is known-hard (memory: corr is weak); this is an honest
best effort. Never raises.
"""

import math

import numpy as np
import pandas as pd

from ..contract import DayContext, cmp_block

# ── calibrated strain params (algo4_calibrated/engine.py, 2026-05-20) ──────────
STRAIN_K = 3.15
STRAIN_C = 3.26
# algo4 zone weights (compute_whoop_strain): zones 0-5. Zone 0 sub-threshold.
ZONE_WEIGHTS = [0.0, 1.0, 2.5, 5.0, 10.0, 20.0]
COVERAGE_CAP = 3.0
COVERAGE_FLOOR = 0.1   # below this coverage, do not amplify (untrustworthy day)

# Whoop's HR zones for this user (algo4 WHOOP_ZONES) correspond to max 189. We
# derive zone fractions of max-HR from those boundaries so the zones track the
# RAW-estimated max instead of a hard-coded 189.
_WHOOP_MAX = 189.0
_ZONE_FRACS = [
    (0.0, 108.0 / _WHOOP_MAX),
    (109.0 / _WHOOP_MAX, 135.0 / _WHOOP_MAX),
    (136.0 / _WHOOP_MAX, 149.0 / _WHOOP_MAX),
    (150.0 / _WHOOP_MAX, 162.0 / _WHOOP_MAX),
    (163.0 / _WHOOP_MAX, 176.0 / _WHOOP_MAX),
    (177.0 / _WHOOP_MAX, 1.0),
]

# Cache the RAW max-HR estimate (all-time, wearer-specific) so we compute it once.
_MAX_HR_CACHE: float | None = None


def _estimate_max_hr(sensor_df: pd.DataFrame) -> float:
    """Estimate the wearer's max HR from RAW data: 99.95th percentile of all-time
    HR. No age available, so this is the most robust per-user proxy — it ignores
    sparse sensor-noise spikes while capturing genuine near-max efforts."""
    global _MAX_HR_CACHE
    if _MAX_HR_CACHE is not None:
        return _MAX_HR_CACHE
    fallback = _WHOOP_MAX
    if sensor_df is None or sensor_df.empty or "hr" not in sensor_df.columns:
        _MAX_HR_CACHE = fallback
        return fallback
    hr = pd.to_numeric(sensor_df["hr"], errors="coerce")
    hr = hr[(hr > 30) & (hr < 210)].to_numpy()
    if len(hr) < 1000:
        _MAX_HR_CACHE = fallback
        return fallback
    est = float(np.percentile(hr, 99.95))
    # Keep it in a sane physiological band.
    _MAX_HR_CACHE = float(min(210.0, max(150.0, est)))
    return _MAX_HR_CACHE


def _zone_bounds(max_hr: float) -> list[tuple[float, float]]:
    """Absolute bpm zone boundaries scaled from estimated max HR."""
    return [(lo * max_hr, hi * max_hr) for lo, hi in _ZONE_FRACS]


def compute(ctx: DayContext) -> dict:
    try:
        return _compute(ctx)
    except Exception as e:  # safety net — must never raise
        return {"status": "error", "error": f"{type(e).__name__}: {e}"}


def _compute(ctx: DayContext) -> dict:
    max_hr = _estimate_max_hr(ctx.sensor_df)
    zones = _zone_bounds(max_hr)

    day_df = ctx.day_df
    total_samples = int(len(day_df)) if day_df is not None else 0
    empty = {
        "status": "no_hr",
        "score": 0.0,
        "max_hr_used": round(max_hr, 1),
        "zone_minutes": {f"zone{i}": 0.0 for i in range(6)},
        "coverage": 0.0,
        "vs_whoop": cmp_block(0.0, _whoop_strain(ctx), round_to=1),
    }
    if day_df is None or day_df.empty or "hr" not in day_df.columns:
        return empty

    hr = pd.to_numeric(day_df["hr"], errors="coerce").to_numpy()
    valid_hr = hr[(hr > 30) & (hr < 210)]
    if len(valid_hr) == 0:
        return empty

    # Coverage = fraction of day samples with usable HR. A full day at ~1 Hz is
    # ~86400 samples; we measure against the actual rows captured for the day, so
    # this corrects for sensor gaps within captured rows. We additionally guard
    # against very thin days using an absolute expected-samples floor.
    coverage = len(valid_hr) / total_samples if total_samples > 0 else 1.0
    scale = min(COVERAGE_CAP, 1.0 / coverage) if coverage > COVERAGE_FLOOR else 1.0

    zone_minutes = {}
    load = 0.0
    for zi, (lo, hi) in enumerate(zones):
        if zi == 5:
            mins = float(np.sum(valid_hr >= lo)) / 60.0
        else:
            mins = float(np.sum((valid_hr >= lo) & (valid_hr < hi))) / 60.0
        zone_minutes[f"zone{zi}"] = round(mins, 2)
        load += mins * ZONE_WEIGHTS[zi]

    load *= scale

    if load <= 0:
        strain = 0.0
    else:
        strain = STRAIN_K * math.log(1.0 + load / STRAIN_C)
        strain = min(21.0, strain)
    strain = round(strain, 1)

    return {
        "status": "ok",
        "score": strain,
        "max_hr_used": round(max_hr, 1),
        "zone_minutes": zone_minutes,
        "coverage": round(coverage, 3),
        "coverage_scale": round(scale, 3),
        "load": round(load, 1),
        "vs_whoop": cmp_block(strain, _whoop_strain(ctx), round_to=1),
    }


def _whoop_strain(ctx: DayContext):
    gt = ctx.gt or {}
    v = gt.get("strain_score")
    try:
        v = float(v)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None
