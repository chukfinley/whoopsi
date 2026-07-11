"""
Bevel/Superset Stress Monitor — pure-Python port of the reverse-engineered formula.

Reconstructed from the arm64 Swift binary (see stress.md for addresses & confidence).
Inputs: heart rate, HRV, and per-user calibration baselines (RHR baseline + HRV
baseline distribution). Output: a 0-100 stress score, a low/medium/high band, and
daily highest/lowest/average aggregates.

All numeric constants were resolved from the binary:
  - HRV interpolation curve: table @ 0x10520e570
  - blend weights 0.4 / 0.6, /7*100, 100-pct: inline in FUN_1010e7120
  - band thresholds 34 / 67: const table [0,100,34,67] @ 0x1044cdac0 (FUN_100120114)
"""
from __future__ import annotations
from bisect import bisect_right
from statistics import mean
from typing import Optional, Sequence

# --- HRV percentile -> stress-value curve (table @ 0x10520e570) -----------------
# (percentile_key, stress_value); 1.0 -> 100 is the implicit top anchor.
_HRV_CURVE = [
    (0.00, 0.0),
    (0.10, 3.0),
    (0.40, 18.0),
    (0.50, 30.0),
    (0.75, 45.0),
    (0.90, 60.0),
    (0.97, 85.0),
    (1.00, 100.0),
]

# --- band thresholds (const table [0, 100, 34, 67] @ 0x1044cdac0) ---------------
BAND_MIN = 0.0
BAND_MAX = 100.0
LOW_CUTOFF = 34.0    # score <  34         -> low
HIGH_CUTOFF = 67.0   # 34 <= score < 67    -> medium ; score >= 67 -> high

# Blend weights (FUN_1010e7120)
W_HR = 0.4
W_HRV = 0.6


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _interp_curve(percentile: float, curve=_HRV_CURVE) -> float:
    """Piecewise-linear interpolation of the HRV-percentile -> stress curve."""
    if percentile <= curve[0][0]:
        return curve[0][1]
    if percentile >= curve[-1][0]:
        return curve[-1][1]
    keys = [k for k, _ in curve]
    i = bisect_right(keys, percentile)
    k0, v0 = curve[i - 1]
    k1, v1 = curve[i]
    t = (percentile - k0) / (k1 - k0)
    return v0 + t * (v1 - v0)


def hr_sub_score(hr: float, hr_baseline_offset: float, hr_baseline_scale: float) -> float:
    """
    HR -> stress sub-score (0..100). Higher HR relative to baseline => higher stress.
    hr_baseline_offset/scale come from the user's RHR baseline (the "30-day" calibration).
    """
    if hr_baseline_scale == 0:
        return 0.0  # fallback (binary takes a degenerate path when scale is 0)
    ratio = (hr - hr_baseline_offset) / hr_baseline_scale
    if ratio < -4.0:
        hr_raw = 0.0
    else:
        hr_raw = min(ratio, 3.0) + 4.0      # shift into domain [0, 7]
    pct = _clamp((hr_raw / 7.0) * 100.0, 0.0, 100.0)
    return 100.0 - pct                       # invert


def hrv_sub_score(hrv: float, hrv_baseline_distribution: Sequence[float]) -> float:
    """
    HRV -> stress sub-score (0..100) via percentile lookup in the user's HRV baseline
    distribution, then interpolation against the fixed curve.
    hrv_baseline_distribution: sorted ascending list of the user's historical HRV values.
    """
    dist = sorted(hrv_baseline_distribution)
    if not dist:
        return 0.0
    # percentile of `hrv` within the baseline distribution
    rank = bisect_right(dist, hrv)
    percentile = rank / len(dist)
    return _interp_curve(percentile)


def stress_score(
    hr: Optional[float],
    hrv: Optional[float],
    hr_baseline_offset: float,
    hr_baseline_scale: float,
    hrv_baseline_distribution: Sequence[float],
) -> float:
    """
    Per-sample stress score 0..100 (FUN_1010e7120).
    If HRV is missing, falls back to the HR sub-score alone.
    """
    hr_s = hr_sub_score(hr, hr_baseline_offset, hr_baseline_scale) if hr is not None else 0.0
    if hrv is None or not hrv_baseline_distribution:
        score = hr_s
    else:
        hrv_s = hrv_sub_score(hrv, hrv_baseline_distribution)
        score = hr_s * W_HR + hrv_s * W_HRV
    return max(score, 0.0)


def stress_band(score: float, undefined: bool = False) -> str:
    """
    Map a 0..100 score to a band (FUN_100120114, thresholds 34/67).
    Returns 'undefined' | 'low' | 'medium' | 'high'.
    """
    if undefined:
        return "undefined"
    if score < LOW_CUTOFF:
        return "low"
    if score < HIGH_CUTOFF:
        return "medium"
    return "high"


def _smooth(series: Sequence[float], window: int) -> list[float]:
    """Centered/trailing rolling mean, mirroring FUN_1010bc47c sliding-window smoothing."""
    if window <= 1 or len(series) < window:
        return list(series)
    out = []
    for i in range(len(series)):
        lo = max(0, i - window + 1)
        out.append(mean(series[lo:i + 1]))
    return out


def daily_metrics(scores: Sequence[float], smooth_window: int = 30):
    """
    Daily aggregates (calculateStressHistory / getStressMetrics).
    Returns {highest, lowest, average, low/medium/high minutes (band counts)}.
    `scores` = the day's per-sample stress scores (one per minute).
    """
    if not scores:
        return {"highest": None, "lowest": None, "average": None,
                "low_minutes": 0, "medium_minutes": 0, "high_minutes": 0}
    s = _smooth(scores, smooth_window)
    bands = [stress_band(v) for v in s]
    return {
        "highest": max(s),
        "lowest": min(s),
        "average": mean(s),
        "low_minutes": bands.count("low"),
        "medium_minutes": bands.count("medium"),
        "high_minutes": bands.count("high"),
    }


if __name__ == "__main__":
    # tiny self-check / demonstration
    hrv_baseline = [35, 40, 42, 45, 48, 50, 52, 55, 58, 60, 62, 65, 70]
    # resting-ish: HR near baseline, HRV mid-distribution
    print("HR sub  :", round(hr_sub_score(60, hr_baseline_offset=58, hr_baseline_scale=8), 1))
    print("HRV sub :", round(hrv_sub_score(50, hrv_baseline), 1))
    sc = stress_score(60, 50, 58, 8, hrv_baseline)
    print("score   :", round(sc, 1), "band:", stress_band(sc))
    # stressed: high HR, low HRV
    sc2 = stress_score(95, 36, 58, 8, hrv_baseline)
    print("score2  :", round(sc2, 1), "band:", stress_band(sc2))
    series = [sc, sc2, 20.0, 80.0, 45.0]
    print("daily   :", daily_metrics(series, smooth_window=2))
