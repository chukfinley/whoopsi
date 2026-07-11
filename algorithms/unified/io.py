"""Data loading + per-day slicing for the unified pipeline.

Reuses the existing loaders:
  data.db_loader.load_from_db   -> sensor DataFrame (1 row per sensor packet)
  data.loader.load_ground_truth -> Whoop ground-truth DataFrame (1 row per day)

Run from the algorithms/ directory (so `data` package imports resolve), or rely
on the sys.path shim below.
"""

import sys
from pathlib import Path

import pandas as pd

ALGO_ROOT = Path(__file__).resolve().parent.parent
if str(ALGO_ROOT) not in sys.path:
    sys.path.insert(0, str(ALGO_ROOT))

from data.db_loader import load_from_db          # noqa: E402
from data.loader import load_ground_truth        # noqa: E402

_SENSOR_CACHE: pd.DataFrame | None = None
_GT_CACHE: pd.DataFrame | None = None


def load_sensor(force: bool = False) -> pd.DataFrame:
    """All sensor records across all dates (cached). Columns include:
    timestamp, datetime_utc, datetime_local, date, hr, rr_count, rr1_ms, rr2_ms,
    acc_x, acc_y, acc_z, movement, gyro, spo2, skin_temp, ppg_*.
    Note: `date` is a datetime.date (local, UTC+1). Use `timestamp` (epoch s) for
    time math — datetime_local is UTC+1 naive with tzinfo=UTC (see CLAUDE.md)."""
    global _SENSOR_CACHE
    if _SENSOR_CACHE is None or force:
        df = load_from_db()
        if not df.empty:
            df = df.sort_values("timestamp").reset_index(drop=True)
            df["date_str"] = df["date"].astype(str)
        _SENSOR_CACHE = df
    return _SENSOR_CACHE


def load_gt(force: bool = False) -> pd.DataFrame:
    """Whoop ground truth, one row per day. Columns: date (str), sleep_score,
    recovery_score, strain_score, hrv_ms, rhr_bpm, resp_rate, cycle_strain,
    cycle_kj, cycle_avg_hr, cycle_max_hr (some may be NaN/absent)."""
    global _GT_CACHE
    if _GT_CACHE is None or force:
        _GT_CACHE = load_ground_truth()
    return _GT_CACHE


def available_dates(min_samples: int = 5000) -> list[str]:
    """Dates (YYYY-MM-DD) that have enough sensor coverage to score a day."""
    df = load_sensor()
    if df.empty:
        return []
    counts = df.groupby("date_str").size()
    return sorted(counts[counts >= min_samples].index.tolist())


def day_slice(date_str: str) -> pd.DataFrame:
    """Sensor rows whose LOCAL calendar date == date_str."""
    df = load_sensor()
    if df.empty:
        return df
    return df[df["date_str"] == date_str].copy()


def gt_for(date_str: str) -> dict:
    """Ground-truth row for a date as a plain dict (empty if missing)."""
    gt = load_gt()
    if gt.empty:
        return {}
    row = gt[gt["date"] == date_str]
    if row.empty:
        return {}
    return {k: (None if pd.isna(v) else v) for k, v in row.iloc[0].to_dict().items()}
