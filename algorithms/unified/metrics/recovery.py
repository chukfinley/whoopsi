"""Recovery module — recovery score 0-100 from RAW-derived inputs only.

Whoop recovery is a "how ready is your body" score driven primarily by HRV and
RHR measured during sleep, compared against the wearer's *own* trailing baseline,
with sleep quality and respiratory rate as secondary contributors.

This module reproduces algo4_calibrated's calibrated recovery formula
(`compute_recovery`, with the current DE-optimized params from
algo4_calibrated/engine.py + algorithms/CLAUDE.md, 2026-05-20) against the
unified DayContext, computing every input from RAW sensor data:

  * today's HRV (RMSSD during SWS), RHR, respiratory rate  -> from ctx.extras['vitals']
    (falls back to vitals.compute_vitals over the best sleep-like frame).
  * today's sleep performance score                        -> ctx.extras['sleep']['performance_score'].
  * HRV & RHR trailing BASELINES                            -> rolling mean of each prior
    night's RAW HRV/RHR over a bounded lookback (~30 days), cached so the world is
    not recomputed every day.

Whoop's recovery_score is used ONLY for the {value, whoop, delta} comparison
block — never as an input. Never raises.
"""

import math

import numpy as np
import pandas as pd

from ..contract import DayContext, cmp_block
from . import vitals

# ── calibrated recovery params (algo4_calibrated/engine.py, 2026-05-20) ────────
# Current DE-optimized weights/params. Kept here verbatim so this module is
# self-contained and uses the SAME calibrated formula as algo4.
REC_HRV_W = 0.1302
REC_RHR_W = 0.2742
REC_SLEEP_W = 0.1446
REC_RESP_W = 0.1813
SIGMOID_SLOPE = 5.23
SIGMOID_CENTER = 0.9364
RHR_SCALE = 12.78

# Baseline lookback: Whoop uses a trailing window of recent nights. Bound it so
# the per-day baseline pass stays tractable.
_BASELINE_DAYS = 30
_BASELINE_MIN_NIGHTS = 3        # need at least this many prior nights for a baseline
_HRV_BASELINE_FALLBACK = 90.0   # algo4 default when no baseline is available
_RHR_BASELINE_FALLBACK = 55.0

# Cache of per-date RAW night vitals so the trailing baseline does not recompute
# the same nights for every target day. Keyed by date string.
_NIGHT_VITALS_CACHE: dict[str, dict] = {}


def _finite(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


# ── calibrated recovery formula (mirrors algo4_calibrated.compute_recovery) ────
def compute_recovery(hrv, rhr, sleep_score, resp_rate, hrv_baseline, rhr_baseline):
    """Whoop-calibrated recovery 0-100. Same shape/params as algo4's
    compute_recovery, using the current DE-optimized weights."""
    if hrv_baseline is None or hrv_baseline <= 0:
        hrv_baseline = _HRV_BASELINE_FALLBACK
    if hrv is None or hrv <= 0:
        # No HRV today -> center the sigmoid (neutral HRV contribution).
        hrv_ratio = SIGMOID_CENTER
    else:
        hrv_ratio = hrv / hrv_baseline
    hrv_score = 100.0 / (1.0 + math.exp(-SIGMOID_SLOPE * (hrv_ratio - SIGMOID_CENTER)))

    if rhr is None:
        rhr_score = 50.0
    elif rhr_baseline is not None and rhr_baseline > 0:
        rhr_diff = rhr_baseline - rhr  # positive = lower-than-baseline RHR = better
        rhr_score = max(0.0, min(100.0, 50.0 + rhr_diff * RHR_SCALE))
    else:
        rhr_score = max(0.0, min(100.0, 100.0 - (rhr - 45.0) * 2.0))

    resp = resp_rate if (resp_rate is not None and resp_rate > 0) else 14.0
    resp_penalty = max(0.0, (resp - 16.0) * 3.0) if resp > 16.0 else 0.0

    sleep_contrib = min(100.0, sleep_score) if sleep_score is not None else 50.0

    # Weighted blend (DE-optimized weights). Re-normalize so partial weights still
    # produce a full 0-100 range.
    wsum = REC_HRV_W + REC_RHR_W + REC_SLEEP_W + REC_RESP_W
    recovery = (
        REC_HRV_W * hrv_score
        + REC_RHR_W * rhr_score
        + REC_SLEEP_W * sleep_contrib
        + REC_RESP_W * (100.0 - resp_penalty)
    ) / wsum

    return int(max(1.0, min(99.0, round(recovery))))


# ── trailing baseline from RAW prior nights ───────────────────────────────────
def _night_vitals_for_date(ctx: DayContext, date_str: str) -> dict:
    """RAW (hrv_rmssd, rhr) for one prior night, computed over that night's
    quiet sleep-like frame. Cached. Returns {'hrv':.., 'rhr':..} (values may be
    None). Cheap proxy: reuse the same quiet-night logic vitals uses."""
    cached = _NIGHT_VITALS_CACHE.get(date_str)
    if cached is not None:
        return cached

    out = {"hrv": None, "rhr": None}
    try:
        frame = _quiet_night_frame(ctx.sensor_df, date_str)
        if frame is not None and len(frame) > 0:
            v = vitals.compute_vitals(frame)
            out["hrv"] = _finite(v.get("hrv_rmssd"))
            out["rhr"] = _finite(v.get("rhr"))
    except Exception:
        pass

    _NIGHT_VITALS_CACHE[date_str] = out
    return out


def _quiet_night_frame(sensor_df: pd.DataFrame, date_str: str) -> pd.DataFrame | None:
    """The quiet (low-HR, low-movement) portion of the night that precedes
    `date_str` morning — a cheap proxy for the asleep window without running the
    full sleep detector for every baseline night.

    Night span = prev-day 18:00 -> date 14:00 local (UTC+1), mirroring
    DayContext.night_df()."""
    if sensor_df is None or sensor_df.empty:
        return None
    try:
        ts1 = pd.Timestamp(date_str).timestamp() + 14 * 3600
        ts0 = pd.Timestamp(date_str).timestamp() - 6 * 3600
    except Exception:
        return None
    night = sensor_df[(sensor_df["timestamp"] >= ts0) & (sensor_df["timestamp"] < ts1)]
    if night.empty:
        return None
    hr = night["hr"]
    valid = hr[(hr > 30) & (hr < 200)]
    if len(valid) < 60:
        return None
    hr_thr = float(np.percentile(valid, 40))
    mask = (night["hr"] > 30) & (night["hr"] <= hr_thr)
    mv = night.get("movement")
    if mv is not None and mv.notna().any():
        mv_thr = float(np.nanpercentile(mv.values, 60))
        mask = mask & (mv.fillna(mv_thr) <= mv_thr)
    quiet = night[mask]
    if len(quiet) >= 300:
        return quiet.copy()
    relaxed = night[(night["hr"] > 30) & (night["hr"] <= hr_thr)]
    return relaxed.copy() if len(relaxed) >= 60 else night.copy()


def _trailing_baseline(ctx: DayContext) -> tuple[float | None, float | None, int]:
    """Trailing HRV & RHR baselines from the prior ~30 nights of RAW data.

    Returns (hrv_baseline, rhr_baseline, n_nights_used). Baseline = mean of each
    prior night's RAW value. Lookback bounded to _BASELINE_DAYS to stay fast."""
    try:
        target = pd.Timestamp(ctx.date).normalize()
    except Exception:
        return None, None, 0

    sensor_df = ctx.sensor_df
    if sensor_df is None or sensor_df.empty:
        return None, None, 0

    # Restrict to dates that actually have sensor coverage in the lookback window.
    lo = (target - pd.Timedelta(days=_BASELINE_DAYS)).date().isoformat()
    hi_excl = target.date().isoformat()  # strictly before the target day
    if "date_str" in sensor_df.columns:
        prior_dates = sensor_df.loc[
            (sensor_df["date_str"] >= lo) & (sensor_df["date_str"] < hi_excl),
            "date_str",
        ].unique()
    else:
        prior_dates = []
    prior_dates = sorted(str(d) for d in prior_dates)

    hrv_vals, rhr_vals = [], []
    for d in prior_dates:
        nv = _night_vitals_for_date(ctx, d)
        if nv["hrv"] is not None:
            hrv_vals.append(nv["hrv"])
        if nv["rhr"] is not None:
            rhr_vals.append(nv["rhr"])

    hrv_baseline = float(np.mean(hrv_vals)) if len(hrv_vals) >= _BASELINE_MIN_NIGHTS else None
    rhr_baseline = float(np.mean(rhr_vals)) if len(rhr_vals) >= _BASELINE_MIN_NIGHTS else None
    n_used = max(len(hrv_vals), len(rhr_vals))
    return hrv_baseline, rhr_baseline, n_used


# ── today's vitals ────────────────────────────────────────────────────────────
def _today_vitals(ctx: DayContext) -> dict:
    """Pull today's RAW vitals from the vitals module's published result; fall
    back to computing them over the best sleep-like frame."""
    v = (ctx.extras or {}).get("vitals") or {}

    def _from_block(key):
        blk = v.get(key)
        if isinstance(blk, dict):
            return _finite(blk.get("value"))
        return _finite(blk)

    hrv = _from_block("hrv_rmssd")
    rhr = _from_block("rhr")
    resp = _from_block("respiratory_rate")

    if hrv is None and rhr is None:
        # vitals missing -> recompute from raw over the sleep frame.
        sdf = getattr(ctx, "sleep_df", None)
        frame = sdf if (sdf is not None and not sdf.empty) else ctx.night_df()
        try:
            vv = vitals.compute_vitals(frame)
            hrv = hrv if hrv is not None else _finite(vv.get("hrv_rmssd"))
            rhr = rhr if rhr is not None else _finite(vv.get("rhr"))
            resp = resp if resp is not None else _finite(vv.get("resp_rate"))
        except Exception:
            pass
    return {"hrv": hrv, "rhr": rhr, "resp": resp}


def _sleep_performance(ctx: DayContext) -> float | None:
    s = (ctx.extras or {}).get("sleep") or {}
    return _finite(s.get("performance_score"))


def compute(ctx: DayContext) -> dict:
    try:
        return _compute(ctx)
    except Exception as e:  # safety net — must never raise
        return {"status": "error", "error": f"{type(e).__name__}: {e}"}


def _compute(ctx: DayContext) -> dict:
    tv = _today_vitals(ctx)
    sleep_perf = _sleep_performance(ctx)
    hrv_baseline, rhr_baseline, n_baseline = _trailing_baseline(ctx)

    score = compute_recovery(
        hrv=tv["hrv"],
        rhr=tv["rhr"],
        sleep_score=sleep_perf,
        resp_rate=tv["resp"],
        hrv_baseline=hrv_baseline,
        rhr_baseline=rhr_baseline,
    )

    gt = ctx.gt or {}
    whoop_rec = _finite(gt.get("recovery_score"))

    return {
        "status": "ok",
        "score": score,
        "inputs": {
            "hrv": round(tv["hrv"], 1) if tv["hrv"] is not None else None,
            "rhr": round(tv["rhr"], 1) if tv["rhr"] is not None else None,
            "resp": round(tv["resp"], 1) if tv["resp"] is not None else None,
            "sleep_perf": round(sleep_perf, 1) if sleep_perf is not None else None,
            "hrv_baseline": round(hrv_baseline, 1) if hrv_baseline is not None else None,
            "rhr_baseline": round(rhr_baseline, 1) if rhr_baseline is not None else None,
            "baseline_nights": n_baseline,
        },
        "vs_whoop": cmp_block(score, whoop_rec, round_to=0),
    }
