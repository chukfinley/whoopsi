"""Stress module — daytime autonomic stress monitor from RAW RR intervals.

Stress here = sympathetic/parasympathetic balance expressed as the LF/HF power
ratio of the heart-rate-variability spectrum (LF 0.04-0.15 Hz, HF 0.15-0.40 Hz),
computed by Welch PSD on the beat-to-beat RR intervals. High LF/HF ≈ sympathetic
("fight/flight") dominance ≈ higher stress; low LF/HF ≈ parasympathetic ("rest")
dominance ≈ lower stress. This is the same approach algo5_ml.compute_stress uses,
re-implemented here against the unified DayContext.

What this module produces (all RAW-derived, Whoop is comparison-only):
  - a coarse stress TIMELINE over the DAY (5-min windows), each
    {timestamp, time, stress (LF/HF), level} — focused on the awake/day portion,
    since this is a *daytime* stress monitor.
  - a daily summary: stress_avg, stress_median, max_stress, pct_time_high,
    pct_time_low, plus a normalized 0-100 stress_score.
  - a comparison block against Whoop's deep_dive `sleep_stress` ground truth when
    available. Whoop's GT is a SLEEP-window series on a ~0-3 scale, so to compare
    like-for-like we ALSO compute our LF/HF over the same sleep window and compare
    average stress + level distribution there. The daytime timeline above is the
    actual deliverable; the GT comparison is a sanity check on the overlap.

Robust to missing RR: returns a {"status": "insufficient_rr", ...} shape with
None summary values rather than raising. Never raises out of compute().
"""

import numpy as np
import pandas as pd

from ..contract import DayContext, cmp_block
from common.preprocessing import compute_lf_hf_ratio

# 5-minute coarse cadence for the stress timeline.
_WINDOW_SEC = 300
# Minimum usable beats in a window before we trust an LF/HF estimate.
_MIN_RR = 30
# LF/HF -> level thresholds (mirror algo5_ml.engine.compute_stress).
_LOW_THR = 1.5
_HIGH_THR = 3.0
# Normalization range for the 0-100 stress score. LF/HF is unbounded and skewed;
# physiologically ~0.5 (deep rest) to ~5 (high sympathetic) covers the useful
# band. We clamp+linear-map that onto 0-100.
_NORM_LO = 0.5
_NORM_HI = 5.0


def _level(lf_hf: float) -> str:
    if lf_hf < _LOW_THR:
        return "LOW"
    if lf_hf < _HIGH_THR:
        return "MEDIUM"
    return "HIGH"


def _norm_score(lf_hf: float) -> float:
    """Map an LF/HF ratio onto a 0-100 stress score (clamped linear)."""
    x = (lf_hf - _NORM_LO) / (_NORM_HI - _NORM_LO)
    return float(np.clip(x, 0.0, 1.0) * 100.0)


def _clean_rr(rr: np.ndarray) -> np.ndarray:
    rr = rr[np.isfinite(rr)]
    return rr[(rr > 200) & (rr < 2500)]


def _stress_timeline(df: pd.DataFrame, window_sec: int = _WINDOW_SEC) -> list[dict]:
    """LF/HF stress per fixed wall-clock window over `df`.

    Windows are bucketed on the real `timestamp` (epoch seconds) so gaps in the
    1 Hz stream do not silently merge far-apart beats into one window.
    """
    if df is None or len(df) == 0 or "rr1_ms" not in df.columns:
        return []
    sub = df[["timestamp", "rr1_ms"]].dropna(subset=["timestamp"])
    if sub.empty:
        return []

    ts = sub["timestamp"].to_numpy(dtype=float)
    t0 = ts.min()
    buckets = ((ts - t0) // window_sec).astype(np.int64)

    out: list[dict] = []
    for b in np.unique(buckets):
        chunk = sub[buckets == b]
        rr = _clean_rr(chunk["rr1_ms"].to_numpy(dtype=float))
        if len(rr) < _MIN_RR:
            continue
        lf_hf = compute_lf_hf_ratio(pd.DataFrame({"rr1_ms": rr}))
        if not np.isfinite(lf_hf):
            continue
        win_ts = float(t0 + b * window_sec)
        time_str = pd.Timestamp(win_ts, unit="s").strftime("%H:%M")
        out.append(
            {
                "timestamp": win_ts,
                "time": time_str,
                "stress": round(float(lf_hf), 2),
                "level": _level(lf_hf),
            }
        )
    return out


def _summary(timeline: list[dict]) -> dict:
    """Daily summary stats over a list of {stress, level} windows."""
    if not timeline:
        return {
            "stress_avg": None,
            "stress_median": None,
            "max_stress": None,
            "pct_time_high": None,
            "pct_time_low": None,
            "stress_score": None,
            "n_windows": 0,
        }
    vals = np.array([w["stress"] for w in timeline], dtype=float)
    n = len(vals)
    n_high = sum(1 for w in timeline if w["level"] == "HIGH")
    n_low = sum(1 for w in timeline if w["level"] == "LOW")
    avg = float(np.mean(vals))
    return {
        "stress_avg": round(avg, 2),
        "stress_median": round(float(np.median(vals)), 2),
        "max_stress": round(float(np.max(vals)), 2),
        "pct_time_high": round(100.0 * n_high / n, 1),
        "pct_time_low": round(100.0 * n_low / n, 1),
        "stress_score": round(_norm_score(avg), 1),
        "n_windows": int(n),
    }


def _level_dist(levels: list[str]) -> dict:
    """Fraction of windows in each level bucket (0..1)."""
    if not levels:
        return {"LOW": None, "MEDIUM": None, "HIGH": None}
    n = len(levels)
    return {
        lvl: round(sum(1 for x in levels if x == lvl) / n, 3)
        for lvl in ("LOW", "MEDIUM", "HIGH")
    }


def _day_portion(ctx: DayContext) -> pd.DataFrame:
    """Awake/day portion of the local day: day_df with the detected sleep window
    removed. Falls back to the full day if no sleep window is published."""
    df = ctx.day_df
    if df is None or df.empty:
        return df
    win = (ctx.extras or {}).get("sleep_window") or {}
    onset = win.get("onset_ts")
    offset = win.get("offset_ts")
    if onset is None or offset is None:
        return df
    awake = df[(df["timestamp"] < onset) | (df["timestamp"] >= offset)]
    # If the sleep window swallowed nearly the whole local day (e.g. day-shift
    # sleeper), fall back to the full day rather than emitting almost nothing.
    if len(awake) < 0.2 * len(df):
        return df
    return awake.copy()


def _gt_stress(ctx: DayContext):
    """Whoop deep_dive sleep_stress GT for the date: list of values (0-3 scale)
    plus its level distribution, or None when unavailable. GT comparison only."""
    try:
        from algo5_ml.features import extract_stress_timeline
        series = extract_stress_timeline(ctx.date)
    except Exception:
        return None
    if not series:
        return None
    vals = [float(v) for v in series.values() if v is not None]
    if not vals:
        return None
    # Whoop's stress scale is ~0-3; reuse the SAME LF/HF level thresholds so the
    # level distribution is computed identically on both sides.
    levels = [_level(v) for v in vals]
    return {
        "avg": float(np.mean(vals)),
        "levels": levels,
        "dist": _level_dist(levels),
        "n": len(vals),
    }


def compute(ctx: DayContext) -> dict:
    # ---- daytime stress monitor (the deliverable) ----
    day_df = _day_portion(ctx)
    has_rr = (
        day_df is not None
        and not day_df.empty
        and "rr1_ms" in day_df.columns
        and day_df["rr1_ms"].notna().any()
    )
    if not has_rr:
        return {
            "status": "insufficient_rr",
            "timeline": [],
            "stress_avg": None,
            "stress_median": None,
            "max_stress": None,
            "pct_time_high": None,
            "pct_time_low": None,
            "stress_score": None,
            "n_windows": 0,
            "stress_avg_cmp": cmp_block(None, None),
            "level_dist": {"LOW": None, "MEDIUM": None, "HIGH": None},
        }

    timeline = _stress_timeline(day_df)
    summary = _summary(timeline)

    if not timeline:
        # RR present but no window had enough clean beats to estimate a spectrum.
        return {
            "status": "insufficient_rr",
            "timeline": [],
            **summary,
            "stress_avg_cmp": cmp_block(None, None),
            "level_dist": {"LOW": None, "MEDIUM": None, "HIGH": None},
        }

    day_levels = [w["level"] for w in timeline]

    # ---- GT comparison over the SLEEP window (where Whoop GT exists) ----
    # Whoop's stress GT is a sleep-time series, so compare it against OUR LF/HF
    # computed over the same sleep window — apples to apples — rather than against
    # the daytime average above.
    gt = _gt_stress(ctx)
    sleep_avg = None
    sleep_dist = {"LOW": None, "MEDIUM": None, "HIGH": None}
    sleep_n = 0
    sdf = getattr(ctx, "sleep_df", None)
    if sdf is not None and not sdf.empty and "rr1_ms" in sdf.columns and sdf["rr1_ms"].notna().any():
        sleep_tl = _stress_timeline(sdf)
        if sleep_tl:
            sleep_avg = float(np.mean([w["stress"] for w in sleep_tl]))
            sleep_dist = _level_dist([w["level"] for w in sleep_tl])
            sleep_n = len(sleep_tl)

    if gt is not None:
        stress_avg_cmp = cmp_block(sleep_avg, gt["avg"], round_to=2)
        gt_dist = gt["dist"]
    else:
        stress_avg_cmp = cmp_block(None, None)
        gt_dist = {"LOW": None, "MEDIUM": None, "HIGH": None}

    report = {
        "status": "ok",
        # daytime monitor
        "timeline": timeline,
        "stress_avg": summary["stress_avg"],
        "stress_median": summary["stress_median"],
        "max_stress": summary["max_stress"],
        "pct_time_high": summary["pct_time_high"],
        "pct_time_low": summary["pct_time_low"],
        "stress_score": summary["stress_score"],
        "n_windows": summary["n_windows"],
        "level_dist": _level_dist(day_levels),
        # GT comparison (sleep-window, like-for-like with Whoop's sleep_stress)
        "stress_avg_cmp": stress_avg_cmp,
        "sleep_window_compare": {
            "our_sleep_avg": round(sleep_avg, 2) if sleep_avg is not None else None,
            "our_sleep_dist": sleep_dist,
            "our_sleep_n": sleep_n,
            "whoop_sleep_avg": round(gt["avg"], 2) if gt is not None else None,
            "whoop_sleep_dist": gt_dist if gt is not None else {"LOW": None, "MEDIUM": None, "HIGH": None},
            "whoop_sleep_n": gt["n"] if gt is not None else 0,
            "note": (
                "Whoop GT is a sleep-window stress series (~0-3 scale); compared "
                "against our LF/HF over the same sleep window. Daytime fields above "
                "are the primary monitor."
            ),
        },
    }
    return report
