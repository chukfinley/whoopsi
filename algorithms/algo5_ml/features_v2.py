"""V2 daily feature extractor for score regressors.

Key differences vs the old compute_daily_features + compute_sleep_features:
- Sleep window is DETECTED via SleepGate (probability > 0.5), not 20:00–12:00 hardcoded.
- RHR is sampled from "confirmed deep" candidate windows only (lowest 10% HR
  inside the detected sleep window, low movement).
- HRV (RMSSD/SDNN) is computed only inside detected deep windows.
- Sleep architecture features (deep_pct, rem_pct, light_pct, awake_pct,
  efficiency, time_in_bed, sleep_min) come from the algo5 phase model
  hypnogram on the detected window — if available.
- Day-strain features include HR-zone time integrals and an EPOC-like rolling
  excess HR area for cardio load.
"""
from __future__ import annotations

from datetime import datetime, date as date_cls, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from common.preprocessing import compute_rhr, compute_hrv_rmssd, compute_hrv_sdnn, compute_respiratory_rate


def _safe_pct(x, n):
    return float(x / n * 100) if n > 0 else 0.0


def detect_sleep_window(
    df: pd.DataFrame,
    day: date_cls,
    gate=None,
) -> Optional[tuple[int, int, np.ndarray]]:
    """Detect the night's sleep onset/offset using SleepGate.

    Search range: prev day 18:00 → curr day 14:00 (local).
    Returns (start_ts, end_ts, asleep_prob_array_over_2min_windows) or None.

    If no gate available, falls back to a simple HR/movement heuristic.
    """
    prev = day - timedelta(days=1)
    # Build local-day-start in Europe/Berlin (UTC+1 naive)
    day_start_local = datetime.combine(prev, datetime.min.time())
    search_start = (day_start_local + timedelta(hours=18)).timestamp()
    search_end = (datetime.combine(day, datetime.min.time()) + timedelta(hours=14)).timestamp()

    mask = (df["timestamp"] >= search_start) & (df["timestamp"] <= search_end)
    sub = df[mask]
    if len(sub) < 1000:
        return None

    rhr = compute_rhr(sub)
    if rhr <= 0 or rhr > 120:
        rhr = 60.0

    if gate is not None and gate.model is not None:
        try:
            preds = gate.predict_day(sub, rhr, search_start, search_end)
        except Exception:
            preds = []
        if preds:
            ts_arr = np.array([p[0] for p in preds])
            prob = np.array([p[1] for p in preds])
            # Find longest contiguous run of prob >= 0.5
            asleep = prob >= 0.5
            best_len = 0
            best_lo = best_hi = 0
            i = 0
            while i < len(asleep):
                if asleep[i]:
                    j = i
                    while j < len(asleep) and asleep[j]:
                        j += 1
                    if j - i > best_len:
                        best_len = j - i
                        best_lo, best_hi = i, j
                    i = j
                else:
                    i += 1
            if best_len >= 60:  # at least ~2 hours of sleep
                # Allow short awake gaps inside the run via dilation:
                # extend until we find a stable end
                start_ts = float(ts_arr[best_lo])
                end_ts = float(ts_arr[min(best_hi, len(ts_arr) - 1)])
                return int(start_ts), int(end_ts), prob

    # Fallback heuristic: longest run where HR < rhr + 12 and mv < 0.3
    # Resample to 2-min windows
    sub = sub.sort_values("timestamp")
    sub["bin"] = (sub["timestamp"] // 120).astype(int)
    agg = sub.groupby("bin").agg(
        hr_mean=("hr", lambda s: float(s[s > 30].mean()) if (s > 30).any() else np.nan),
        mv_mean=("movement", "mean"),
        t0=("timestamp", "min"),
    ).dropna()
    if agg.empty:
        return None
    quiet = (agg["hr_mean"] < rhr + 12) & (agg["mv_mean"] < 0.30)
    # Longest run of True
    runs = []
    i = 0
    vals = quiet.values
    while i < len(vals):
        if vals[i]:
            j = i
            while j < len(vals) and vals[j]:
                j += 1
            runs.append((i, j, j - i))
            i = j
        else:
            i += 1
    if not runs:
        return None
    runs.sort(key=lambda r: -r[2])
    i, j, _ = runs[0]
    start_ts = int(agg.iloc[i]["t0"])
    end_ts = int(agg.iloc[min(j, len(agg) - 1)]["t0"]) + 120
    return start_ts, end_ts, None


def _confirmed_deep_mask(sleep_df: pd.DataFrame, rhr: float) -> np.ndarray:
    """Heuristic mask for "confirmed deep" rows inside a detected sleep window:
    low HR (below rhr+5), low movement, no big HR swings in surrounding 60s."""
    hr = sleep_df["hr"].values
    mv = sleep_df["movement"].values
    valid = hr > 30
    # rolling 30-sample HR std and mean
    s = pd.Series(np.where(valid, hr, np.nan), index=sleep_df.index)
    roll_mean = s.rolling(60, min_periods=20).mean()
    roll_std = s.rolling(60, min_periods=20).std()
    mask = (
        valid
        & (hr < rhr + 5)
        & (mv < 0.15)
        & (roll_mean < rhr + 7)
        & (roll_std < 3.5)
    )
    return mask.values


def compute_hr_zone_minutes(day_df: pd.DataFrame, max_hr: int = 200, rhr: float = 60) -> dict:
    """Time-in-zone, with reserve-based zones for cardio load."""
    hrs = day_df["hr"].values
    valid = hrs[hrs > 30]
    if len(valid) == 0:
        return {f"z{i}_min": 0.0 for i in range(1, 6)} | {
            "hr_reserve_int": 0.0,
            "epoc_proxy": 0.0,
            "trimp_proxy": 0.0,
            "movement_int": 0.0,
            "movement_int_active": 0.0,
            "steps_proxy": 0.0,
            "burst_count": 0.0,
        }

    # Use Karvonen reserve
    hr_reserve = max(max_hr - rhr, 1)
    pct = (valid - rhr) / hr_reserve  # 0=resting, 1=max
    bounds = [0.50, 0.60, 0.70, 0.80, 0.90, 2.0]
    out = {}
    for i in range(5):
        out[f"z{i+1}_min"] = float(((pct >= bounds[i]) & (pct < bounds[i + 1])).sum() / 60.0)

    # HR-reserve integral over the day (kJ proxy)
    pct_clip = np.clip(pct, 0, 1.2)
    out["hr_reserve_int"] = float(np.sum(pct_clip) / 60.0)  # zone-minutes

    # EPOC-style: cumulative excess HR^2 above zone3 (70%)
    excess = np.maximum(pct - 0.70, 0)
    out["epoc_proxy"] = float(np.sum(excess ** 2))

    # TRIMP (Banister): pct * exp(1.92 * pct) — Edwards male form
    out["trimp_proxy"] = float(np.sum(pct_clip * np.exp(1.92 * pct_clip)) / 60.0)

    # Peak HR percentiles
    out["hr_p99"] = float(np.percentile(valid, 99))
    out["hr_p95"] = float(np.percentile(valid, 95))
    out["hr_p50"] = float(np.percentile(valid, 50))
    out["hr_mean_day"] = float(np.mean(valid))
    out["hr_std_day"] = float(np.std(valid))
    out["movement_mean_day"] = float(day_df["movement"].mean())
    out["movement_p90_day"] = float(np.percentile(day_df["movement"].values, 90))
    out["n_active_min"] = float(((pct >= 0.40)).sum() / 60.0)

    # --- Movement-derived "steps proxy" ---
    mv = day_df["movement"].values
    # Sum of all movement (integral)
    out["movement_int"] = float(np.sum(mv))
    # Sum of "active" movement (above 0.2 threshold) — closest analog to steps
    out["movement_int_active"] = float(np.sum(mv[mv > 0.2]))
    # Step proxy: count zero-crossings of movement above 0.3 (~ each "step")
    above = (mv > 0.3).astype(int)
    if len(above) > 1:
        rises = np.sum(np.diff(above) == 1)
        out["steps_proxy"] = float(rises)
        out["burst_count"] = float(rises)  # alias
    else:
        out["steps_proxy"] = 0.0
        out["burst_count"] = 0.0

    # Sustained activity bouts (≥5min above zone1)
    if len(pct) > 60:
        active = (pct > 0.50).astype(int)
        # Rolling 5-min (300 samples) sum of active
        from numpy.lib.stride_tricks import sliding_window_view
        if len(active) > 300:
            win = sliding_window_view(active, 300)
            sustained = (win.sum(axis=1) > 200).any()
            sustained_frac = float((win.sum(axis=1) > 200).mean())
            out["sustained_active_frac"] = sustained_frac
        else:
            out["sustained_active_frac"] = 0.0
    else:
        out["sustained_active_frac"] = 0.0

    return out


def compute_sleep_arch_from_engine(engine, sleep_df: pd.DataFrame, rhr: float, start_ts: int, end_ts: int) -> dict:
    """Run algo5 phase classifier on detected sleep window; return architecture."""
    out = {
        "det_sleep_min": 0.0,
        "det_total_min": 0.0,
        "det_efficiency": 0.0,
        "det_deep_pct": 0.0,
        "det_light_pct": 0.0,
        "det_rem_pct": 0.0,
        "det_awake_pct": 0.0,
        "det_deep_min": 0.0,
        "det_rem_min": 0.0,
        "det_light_min": 0.0,
        "det_awake_min": 0.0,
    }
    if engine is None or engine.phase_model is None:
        return out
    try:
        phases = engine.predict_phases(sleep_df, rhr, start_ts, end_ts)
    except Exception:
        return out
    if not phases:
        return out
    total = len(phases)
    from collections import Counter
    counts = Counter(p["phase"] for p in phases)
    sleep_count = total - counts.get("awake", 0)
    win_min = 2.0
    out["det_total_min"] = total * win_min
    out["det_sleep_min"] = sleep_count * win_min
    out["det_efficiency"] = _safe_pct(sleep_count, total)
    out["det_deep_min"] = counts.get("deep", 0) * win_min
    out["det_rem_min"] = counts.get("rem", 0) * win_min
    out["det_light_min"] = counts.get("light", 0) * win_min
    out["det_awake_min"] = counts.get("awake", 0) * win_min
    out["det_deep_pct"] = _safe_pct(counts.get("deep", 0), total)
    out["det_rem_pct"] = _safe_pct(counts.get("rem", 0), total)
    out["det_light_pct"] = _safe_pct(counts.get("light", 0), total)
    out["det_awake_pct"] = _safe_pct(counts.get("awake", 0), total)
    return out


def compute_daily_features_v2(
    df: pd.DataFrame,
    day: date_cls,
    gate=None,
    phase_engine=None,
    max_hr: int = 200,
) -> dict:
    """Detect sleep window, compute features from confirmed deep windows,
    plus day-time strain features."""
    out: dict = {"date": str(day)}

    # 1) Detect sleep
    win = detect_sleep_window(df, day, gate)
    if win is None:
        # bail out
        return out
    s_ts, e_ts, _prob = win
    out["sleep_start_ts"] = s_ts
    out["sleep_end_ts"] = e_ts
    out["sleep_window_min"] = (e_ts - s_ts) / 60.0
    out["sleep_onset_hour"] = (s_ts % 86400) / 3600.0  # local-ish hour-of-day
    out["sleep_wake_hour"] = (e_ts % 86400) / 3600.0

    sleep_mask = (df["timestamp"] >= s_ts) & (df["timestamp"] <= e_ts)
    sleep_df = df[sleep_mask]

    # 2) RHR from confirmed deep candidates
    coarse_rhr = compute_rhr(sleep_df) if not sleep_df.empty else 60.0
    deep_mask = _confirmed_deep_mask(sleep_df, coarse_rhr) if not sleep_df.empty else np.array([], bool)
    if deep_mask.any():
        deep_rows = sleep_df[deep_mask]
        rhr_deep = float(np.median(deep_rows["hr"].values[deep_rows["hr"].values > 30])) if (deep_rows["hr"] > 30).any() else coarse_rhr
        # HRV computed from RR in confirmed deep windows
        rr = deep_rows["rr1_ms"].dropna().values
        rr = rr[(rr > 300) & (rr < 1800)]
        if len(rr) > 30:
            diffs = np.diff(rr)
            clean = diffs[np.abs(diffs) < 250]
            rmssd_deep = float(np.sqrt(np.mean(clean ** 2))) if len(clean) > 5 else compute_hrv_rmssd(sleep_df)
            sdnn_deep = float(np.std(rr))
            pnn50_deep = float(np.mean(np.abs(clean) > 50) * 100) if len(clean) > 5 else 0.0
        else:
            rmssd_deep = compute_hrv_rmssd(sleep_df)
            sdnn_deep = compute_hrv_sdnn(sleep_df) if not sleep_df.empty else 0.0
            pnn50_deep = 0.0
    else:
        rhr_deep = coarse_rhr
        rmssd_deep = compute_hrv_rmssd(sleep_df) if not sleep_df.empty else 0.0
        sdnn_deep = compute_hrv_sdnn(sleep_df) if not sleep_df.empty else 0.0
        pnn50_deep = 0.0

    out["rhr_deep"] = rhr_deep
    out["rhr_sleep_p5"] = float(np.percentile(sleep_df["hr"].values[sleep_df["hr"].values > 30], 5)) if (sleep_df["hr"] > 30).any() else coarse_rhr
    out["rhr_sleep_p10"] = float(np.percentile(sleep_df["hr"].values[sleep_df["hr"].values > 30], 10)) if (sleep_df["hr"] > 30).any() else coarse_rhr
    out["hrv_rmssd_deep"] = rmssd_deep
    out["hrv_sdnn_deep"] = sdnn_deep
    out["pnn50_deep"] = pnn50_deep

    # Sleep-window vitals
    out["resp_rate"] = compute_respiratory_rate(sleep_df) if len(sleep_df) > 60 else 14.0
    sleep_hr = sleep_df["hr"].values
    sleep_hr = sleep_hr[sleep_hr > 30]
    out["sleep_hr_mean"] = float(np.mean(sleep_hr)) if len(sleep_hr) > 0 else 0.0
    out["sleep_hr_std"] = float(np.std(sleep_hr)) if len(sleep_hr) > 1 else 0.0
    out["sleep_movement_mean"] = float(sleep_df["movement"].mean()) if not sleep_df.empty else 0.0
    out["sleep_movement_p90"] = float(np.percentile(sleep_df["movement"].values, 90)) if not sleep_df.empty else 0.0

    if "spo2" in sleep_df.columns:
        spo2 = sleep_df["spo2"].dropna().values
        if len(spo2) > 0:
            out["spo2_sleep_mean"] = float(np.mean(spo2))
            out["spo2_sleep_min"] = float(np.min(spo2))
        else:
            out["spo2_sleep_mean"] = 97.0
            out["spo2_sleep_min"] = 95.0
    else:
        out["spo2_sleep_mean"] = 97.0
        out["spo2_sleep_min"] = 95.0

    if "skin_temp" in sleep_df.columns:
        t = sleep_df["skin_temp"].values
        tv = t[(t > 25) & (t < 42)]
        if len(tv) > 10:
            out["skin_temp_mean"] = float(np.mean(tv))
            out["skin_temp_std"] = float(np.std(tv))
        else:
            out["skin_temp_mean"] = 0.0
            out["skin_temp_std"] = 0.0
    else:
        out["skin_temp_mean"] = 0.0
        out["skin_temp_std"] = 0.0

    # 3) Sleep architecture from phase engine
    arch = compute_sleep_arch_from_engine(phase_engine, sleep_df, rhr_deep, s_ts, e_ts)
    out.update(arch)

    # 4) Day-time strain features (compute on full day_df)
    day_df = df[df["date"] == day]
    zones = compute_hr_zone_minutes(day_df, max_hr=max_hr, rhr=rhr_deep) if not day_df.empty else {}
    out.update(zones)

    # 5) Derived features
    sleep_need_min = 480  # 8h baseline
    out["sleep_perf_pct"] = min(100.0, (out["det_sleep_min"] / sleep_need_min) * 100) if out["det_sleep_min"] else 0.0
    out["rmssd_vs_rhr"] = rmssd_deep / max(rhr_deep, 1)
    out["sleep_consistency"] = 0.0  # filled by caller using neighbor days
    return out


def add_consistency(rows: list[dict]) -> list[dict]:
    """Compute sleep consistency as similarity of onset hour vs 7-day rolling median."""
    rows = sorted(rows, key=lambda r: r.get("date", ""))
    onsets = [r.get("sleep_onset_hour", 0) for r in rows]
    for i, r in enumerate(rows):
        lo = max(0, i - 7)
        window = [o for o in onsets[lo:i] if o]
        if not window:
            r["sleep_consistency"] = 50.0
            continue
        med = float(np.median(window))
        # If onset is within 30 min of median → 100; >2 hr off → 0
        if onsets[i] == 0:
            r["sleep_consistency"] = 50.0
        else:
            diff = abs(onsets[i] - med)
            # account for 24h wrap (e.g. 23 vs 1 = 2 not 22)
            diff = min(diff, 24 - diff)
            r["sleep_consistency"] = float(max(0, min(100, 100 - (diff / 2.0) * 100)))
    return rows
