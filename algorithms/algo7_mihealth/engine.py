"""Algorithm 7: Mi Health — Reverse-Engineered Xiaomi Sleep Pipeline.

Uses the reverse-engineered Mi Health / Xiaomi Fitness sleep algorithms
applied to Whoop sensor data. Since Whoop doesn't produce Mi Health-style
sensor logs directly, we derive synthetic sleep logs from HR dynamics:

  - Sustained low HR + low variability → SLEEPING
  - HR spikes / high variability → motion event (AWAKE)
  - Screen-interactive events → mapped from periods of high HR activity

The synthetic logs are fed into the full Mi Health pipeline:
  SleepAnalyzerBeta (5-min debounce) → stage merge → trim → report.

Additionally exposes the Mi Health wake time prediction as a utility.
"""

from datetime import timedelta
from collections import Counter

import numpy as np
import pandas as pd

from common.sleep_algorithm import (
    MiSleepStage,
    MiSleepLog,
    MiSleepAnalyzerBeta,
    MiSleepStageBlock,
    MiSleepReport,
    mi_merge_stages,
    mi_trim_stages,
    mi_analyze_sleep,
    mi_acc_gap_fill,
    mi_acc_check_collection,
    mi_predict_wake_time,
    MI_UNPROTECTED_SLEEP_MS,
    MI_DEFAULT_PREPARE_SLEEP_MS,
    MI_AWAKE_DEBOUNCE_MS,
    analyze_alpha,
    log_has_motion,
    log_has_interactive,
    log_has_activity,
)

from common.metrics import BaseAlgorithm, WhoopScores
from common.preprocessing import (
    compute_rhr,
    compute_hrv_rmssd,
    compute_respiratory_rate,
)


# Epoch size for synthetic log generation (1 minute)
LOG_EPOCH_SEC = 60


def hr_to_mi_sleep_logs(
    sleep_df: pd.DataFrame,
    rhr: float,
    epoch_sec: int = LOG_EPOCH_SEC,
) -> list[MiSleepLog]:
    """Convert Whoop HR/RR time series to synthetic Mi Health sleep logs.

    Strategy: For each 1-minute epoch, classify the HR dynamics into
    Mi Health-style events:
      - Low HR, stable → no motion, no interactive → SLEEPING
      - HR spike or high variability → motion event (desc_bool=True)
      - Very high HR or sustained activity → activity event with desc_float

    Returns a list of MiSleepLog entries suitable for mi_analyze_sleep().
    """
    ts = sleep_df["timestamp"].values.astype(float)
    hr = sleep_df["hr"].values.astype(float)

    if len(ts) == 0:
        return []

    t_start = float(ts[0])
    t_end = float(ts[-1])
    n_epochs = max(1, int((t_end - t_start) / epoch_sec))

    logs: list[MiSleepLog] = []

    for e in range(n_epochs):
        e_start = t_start + e * epoch_sec
        e_end = e_start + epoch_sec
        mask = (ts >= e_start) & (ts < e_end)
        epoch_hr = hr[mask]
        valid_hr = epoch_hr[(epoch_hr > 30) & (epoch_hr < 220)]

        ts_ms = int(e_start * 1000)
        from datetime import datetime

        hour = datetime.fromtimestamp(e_start).hour

        if len(valid_hr) < 2:
            # No data — assume sleeping (quiet)
            logs.append(
                MiSleepLog(
                    timestamp_ms=ts_ms,
                    event=3,  # activity
                    desc_bool=False,
                    desc_float=0.0,
                    hour_of_day=hour,
                )
            )
            continue

        mean_hr = float(np.mean(valid_hr))
        hr_range = float(np.max(valid_hr) - np.min(valid_hr))
        hr_std = float(np.std(valid_hr))

        # Compute deviation from RHR
        deviation = mean_hr - rhr

        # Classification thresholds
        if deviation > 20 or hr_range > 15:
            # High activity — motion event with activity level
            activity_level = deviation * 2 + hr_range
            logs.append(
                MiSleepLog(
                    timestamp_ms=ts_ms,
                    event=1,  # motion
                    desc_bool=True,
                    desc_float=activity_level,
                    hour_of_day=hour,
                )
            )
        elif deviation > 10 or hr_range > 8:
            # Moderate activity — activity event with moderate level
            activity_level = deviation + hr_range * 0.5
            logs.append(
                MiSleepLog(
                    timestamp_ms=ts_ms,
                    event=3,  # activity
                    desc_bool=False,
                    desc_float=activity_level,
                    hour_of_day=hour,
                )
            )
        else:
            # Low activity — quiet sleep period
            logs.append(
                MiSleepLog(
                    timestamp_ms=ts_ms,
                    event=3,  # activity
                    desc_bool=False,
                    desc_float=max(0.0, deviation * 0.5),
                    hour_of_day=hour,
                )
            )

    return logs


def classify_sleep_mihealth(
    sleep_df: pd.DataFrame,
    rhr: float,
    sleep_start_ts: int = None,
    sleep_end_ts: int = None,
) -> tuple:
    """Classify sleep phases using Mi Health algorithm on HR-derived logs.

    Returns (phases_list, summary_dict) matching the format of other algos.
    phases_list: [{"time": "HH:MM", "phase": str, "hr": float}, ...]
    """
    if sleep_df.empty or len(sleep_df) < 60:
        empty_summary = {
            "total_min": 0,
            "sleep_min": 0,
            "efficiency": 0,
            "deep_pct": 0,
            "light_pct": 0,
            "rem_pct": 0,
            "awake_pct": 0,
            "deep_min": 0,
            "light_min": 0,
            "rem_min": 0,
            "awake_min": 0,
        }
        return [], empty_summary

    # Step 1: Convert HR to Mi Health-style logs
    logs = hr_to_mi_sleep_logs(sleep_df, rhr)

    if len(logs) < 10:
        empty_summary = {
            "total_min": 0,
            "sleep_min": 0,
            "efficiency": 0,
            "deep_pct": 0,
            "light_pct": 0,
            "rem_pct": 0,
            "awake_pct": 0,
            "deep_min": 0,
            "light_min": 0,
            "rem_min": 0,
            "awake_min": 0,
        }
        return [], empty_summary

    # Step 2: Run Mi Health sleep analysis
    report = mi_analyze_sleep(logs, use_beta=True)

    if report is None or not report.stages:
        empty_summary = {
            "total_min": 0,
            "sleep_min": 0,
            "efficiency": 0,
            "deep_pct": 0,
            "light_pct": 0,
            "rem_pct": 0,
            "awake_pct": 0,
            "deep_min": 0,
            "light_min": 0,
            "rem_min": 0,
            "awake_min": 0,
        }
        return [], empty_summary

    # Step 3: Convert to per-window output format (2-min blocks to match algo5)
    window_sec = 120  # 2-min blocks
    ts = sleep_df["timestamp"].values.astype(float)
    hr_vals = sleep_df["hr"].values.astype(float)

    # Map Mi Health stages to standard phase names
    stage_map = {
        MiSleepStage.SLEEPING: "light",  # generic sleep → light
        MiSleepStage.LIGHT: "light",
        MiSleepStage.DEEP: "deep",
        MiSleepStage.REM: "rem",
        MiSleepStage.AWAKE: "awake",
    }

    # Build phases from report stages
    phases_list = []
    total_start_ms = report.sleep_time_ms
    total_end_ms = report.wake_time_ms
    total_duration_sec = (total_end_ms - total_start_ms) / 1000
    n_windows = max(1, int(total_duration_sec / window_sec))

    for w in range(n_windows):
        win_start_ms = total_start_ms + w * window_sec * 1000
        win_end_ms = win_start_ms + window_sec * 1000
        win_mid_ms = win_start_ms + window_sec * 500

        # Find which stage this window falls into
        phase = "light"  # default
        for block in report.stages:
            if block.begin_ms <= win_mid_ms < block.end_ms:
                phase = stage_map.get(block.stage, "light")
                break

        # Time label
        from datetime import datetime

        win_start_sec = win_start_ms / 1000
        time_str = datetime.fromtimestamp(win_start_sec).strftime("%H:%M")

        # Average HR in this window
        win_start_ts = win_start_ms / 1000
        win_end_ts = win_end_ms / 1000
        hr_mask = (ts >= win_start_ts) & (ts < win_end_ts)
        win_hr = hr_vals[hr_mask]
        win_hr = win_hr[(win_hr > 30) & (win_hr < 220)]
        avg_hr = float(np.median(win_hr)) if len(win_hr) > 0 else 0.0

        phases_list.append(
            {
                "time": time_str,
                "phase": phase,
                "hr": round(avg_hr, 1),
            }
        )

    # Summary
    total = len(phases_list)
    if total == 0:
        return [], {
            "total_min": 0,
            "sleep_min": 0,
            "efficiency": 0,
            "deep_pct": 0,
            "light_pct": 0,
            "rem_pct": 0,
            "awake_pct": 0,
            "deep_min": 0,
            "light_min": 0,
            "rem_min": 0,
            "awake_min": 0,
        }

    win_min = window_sec / 60.0
    counts = Counter(p["phase"] for p in phases_list)
    sleep_count = total - counts.get("awake", 0)

    summary = {
        "total_min": round(total * win_min, 1),
        "sleep_min": round(sleep_count * win_min, 1),
        "efficiency": round(sleep_count / total * 100, 1) if total > 0 else 0,
        "deep_min": round(counts.get("deep", 0) * win_min, 1),
        "light_min": round(counts.get("light", 0) * win_min, 1),
        "rem_min": round(counts.get("rem", 0) * win_min, 1),
        "awake_min": round(counts.get("awake", 0) * win_min, 1),
        "deep_pct": round(counts.get("deep", 0) / total * 100, 1),
        "light_pct": round(counts.get("light", 0) / total * 100, 1),
        "rem_pct": round(counts.get("rem", 0) / total * 100, 1),
        "awake_pct": round(counts.get("awake", 0) / total * 100, 1),
    }
    return phases_list, summary


class MiHealthEngine(BaseAlgorithm):
    """Mi Health (Xiaomi Fitness) reverse-engineered algorithm applied to Whoop HR data.

    Uses HR-derived synthetic sleep logs fed through the Mi Health pipeline:
    SleepAnalyzerBeta (5-min debounce) → stage merge → trim → report.

    Note: Mi Health's phone-based algorithm classifies only SLEEPING vs AWAKE
    (no deep/light/REM distinction from phone sensors alone). Deep/light
    classification requires accelerometer data from a wearable, which the
    original algorithm processes via a native .so library.
    """

    name = "algo7_mihealth"

    def __init__(self, max_hr=200):
        self.max_hr = max_hr

    def _get_sleep_window(self, df, day):
        """Get sleep window: 20:00 prev day to 12:00 current day."""
        prev = day - timedelta(days=1)
        mask = (
            (df["date"] == prev)
            & (
                df["datetime_local"].apply(
                    lambda x: x.hour if hasattr(x, "hour") else 0
                )
                >= 20
            )
        ) | (
            (df["date"] == day)
            & (
                df["datetime_local"].apply(
                    lambda x: x.hour if hasattr(x, "hour") else 12
                )
                < 12
            )
        )
        return df[mask]

    def compute(self, sensor_df: pd.DataFrame, day) -> WhoopScores:
        """Compute Whoop-compatible scores for a single day."""
        sleep_df = self._get_sleep_window(sensor_df, day)
        day_df = sensor_df[sensor_df["date"] == day]

        if day_df.empty:
            return WhoopScores(
                date=str(day),
                recovery=50,
                sleep=50,
                strain=0,
                hrv_ms=0,
                rhr_bpm=60,
                resp_rate=14,
            )

        rhr = compute_rhr(sleep_df) if not sleep_df.empty else compute_rhr(day_df)
        hrv = compute_hrv_rmssd(sleep_df, method="sws") if not sleep_df.empty else 0
        resp = (
            compute_respiratory_rate(sleep_df)
            if not sleep_df.empty and len(sleep_df) > 60
            else 14.0
        )

        _, summary = self.classify_sleep(sleep_df, rhr)

        return WhoopScores(
            date=str(day),
            recovery=50,  # Not computed by Mi Health
            sleep=round(summary["efficiency"]),
            strain=0,  # Not computed by Mi Health
            hrv_ms=round(hrv, 1),
            rhr_bpm=round(rhr, 1),
            resp_rate=round(resp, 1),
        )

    def classify_sleep(self, sleep_df, rhr, sleep_start_ts=None, sleep_end_ts=None):
        """Classify sleep phases. Returns (phases_list, summary_dict)."""
        return classify_sleep_mihealth(sleep_df, rhr, sleep_start_ts, sleep_end_ts)
