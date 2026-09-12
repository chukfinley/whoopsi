"""Whoop unified-DB raw sensor → Zepp minute-resolution input buffers.

Reuses the project's existing loaders (no reinvented decoding):
  - data.db_loader.load_from_db        → per-second sensor DataFrame
  - algo5_ml.features._parse_deep_dive_sleep_bounds → Whoop ground-truth phases

Zepp algo expects (see /tmp/fitiv/ZEPP_INPUT_SPEC.md):
  - minute resolution, 1440 min/day, index 0 = LOCAL midnight
  - hr1440:       1 uint8 / min, valid 30..220, 254 = missing
  - activity1440: per-minute accel-motion 0..255 (0 = none)
  - person info:  gender/height/weight/age/goal

ACTIVITY ENCODING CHOICE (documented):
  Our per-second `movement` column is |‖accel‖ − 1g| (gravity-removed accel
  magnitude, see db_loader.decode_aa01_inner). Empirically on this DB it is NOT
  tightly gravity-normalized: in-sleep movement runs median ≈ 0.29, p90 ≈ 1.0,
  max ≈ 2.2 (measured 2026-06-19). We aggregate per minute by the 90th-percentile
  of movement within the minute (robust to single-sample spikes, still sensitive
  to real motion bursts), then map to Zepp's 0..255 byte via a fixed linear
  scale:  activity = clip(round(mv_p90 * ACT_SCALE), 0, 255).
  ACT_SCALE = 150 is calibrated to that distribution: quiet-sleep mv_p90 ≈ 0.2
  → ~30, typical-sleep median ≈ 0.62 → ~93, restless/awake p90 ≈ 1.5 → 225,
  saturating around mv_p90 ≈ 1.7. This spreads sleep vs motion across the byte
  range instead of saturating everything (which ACT_SCALE=1500 did). gyro is NOT
  used (Zepp's activity byte is accelerometer-derived). NOTE: when the real
  libzeppsleep.so lands, recheck this scale against whatever activity magnitude
  the native algo was trained on — adjust ACT_SCALE only (one constant).

NIGHT / MIDNIGHT WINDOWING:
  A sleep night spans local midnight (e.g. 23:00 → 07:00). The Zepp algo handles
  this with a prev/target/next-day ±1 window. We center the **target day** on the
  calendar date that contains the *sleep onset's following morning* — i.e. we use
  the Whoop deep-dive start/end timestamps to locate the night, then build:
    - target day = the local calendar day of the sleep MIDPOINT
    - prev day   = day before  (its evening holds pre-midnight sleep)
    - next day   = day after
  Each day buffer is filled from that day's local-midnight-aligned minutes; the
  algo stitches prev-evening + target-morning internally. For the MOCK and for
  our single-night comparison we run on a single 1440 buffer anchored so the
  whole sleep episode fits — we anchor minute 0 at the local midnight of the
  target day and place pre-midnight sleep into the *prev* buffer. The dashboard
  compares the target+prev stitched output against Whoop GT over the actual
  sleep timestamps.
"""

from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.db_loader import load_from_db  # noqa: E402
from algo5_ml.features import _parse_deep_dive_sleep_bounds  # noqa: E402

from algo_zepp.zepp_ctypes import HR_MISSING  # noqa: E402

# Real zone, NOT a fixed +1h: a fixed offset shifts every summer (CEST)
# night by 60 minutes, which showed up as the "time jump" in earlier runs.
TZ = ZoneInfo("Europe/Berlin")

# Activity encoding scale (see module docstring; calibrated to this DB's
# movement distribution: median ~0.29, p90 ~1.0).
ACT_SCALE = 150.0

# Default person info (override per-user if known).
DEFAULT_PERSON = dict(gender=1, height=178, weight=75, age=30, goal=8000)


def _local_dt(ts: int) -> datetime:
    """unix ts -> naive local wall-clock datetime (DST-correct)."""
    return datetime.fromtimestamp(ts, TZ).replace(tzinfo=None)


def _local_midnight_ts(local_dt: datetime) -> int:
    """Unix timestamp of local midnight for that day (DST-correct)."""
    return int(datetime(local_dt.year, local_dt.month, local_dt.day, tzinfo=TZ).timestamp())


def local_utc_offset_min(ts: int) -> int:
    """Minutes east of UTC in effect at `ts` (60 in CET, 120 in CEST)."""
    return int(datetime.fromtimestamp(ts, TZ).utcoffset().total_seconds() // 60)


def _minute_index(ts: int, midnight_ts: int) -> int:
    """Minute offset of ts from the given local midnight (can be <0 or >=1440)."""
    return int((ts - midnight_ts) // 60)


def build_day_buffers(df_day: pd.DataFrame, midnight_ts: int):
    """Build (hr1440, activity1440) for a single local calendar day.

    df_day: sensor rows whose minute-index falls in [0,1440) relative to
            midnight_ts. Other rows are ignored by the caller.
    """
    hr = np.full(1440, HR_MISSING, dtype=int)
    act = np.zeros(1440, dtype=int)

    if df_day.empty:
        return hr.tolist(), act.tolist()

    mins = ((df_day["timestamp"].values - midnight_ts) // 60).astype(int)
    in_range = (mins >= 0) & (mins < 1440)
    mins = mins[in_range]
    hr_vals = df_day["hr"].values[in_range]
    mv_vals = df_day["movement"].values[in_range]

    # Group by minute index
    order = np.argsort(mins)
    mins_s = mins[order]
    hr_s = hr_vals[order]
    mv_s = mv_vals[order]

    # iterate over unique minute buckets
    uniq, starts = np.unique(mins_s, return_index=True)
    starts = list(starts) + [len(mins_s)]
    for k, mi in enumerate(uniq):
        lo, hi = starts[k], starts[k + 1]
        h = hr_s[lo:hi]
        hv = h[(h > 30) & (h <= 220)]
        if len(hv) > 0:
            hr[mi] = int(round(float(np.median(hv))))
        m = mv_s[lo:hi]
        m = m[np.isfinite(m)]
        if len(m) > 0:
            mv_p90 = float(np.percentile(m, 90))
            act[mi] = int(np.clip(round(mv_p90 * ACT_SCALE), 0, 255))

    return hr.tolist(), act.tolist()


def prepare_night(df: pd.DataFrame, date_str: str):
    """Prepare Zepp input for one Whoop night.

    Returns a dict with:
      date, start_ts, end_ts (Whoop GT sleep bounds),
      target_midnight_ts,
      prev/target/next   each {hr:1440, activity:1440},
      gt_minute          {abs_minute_index_from_target_midnight: stage_str},
      person             dict.
    Returns None if no GT or no sensor data.
    """
    second_gt, start_ts, end_ts = _parse_deep_dive_sleep_bounds(date_str)
    if second_gt is None or start_ts is None or end_ts is None:
        return None

    mask = (df["timestamp"] >= start_ts - 3600) & (df["timestamp"] <= end_ts + 3600)
    s = df[mask]
    if len(s) < 30:
        return None

    # Anchor target day on the local calendar day of the sleep MIDPOINT.
    mid_ts = (start_ts + end_ts) // 2
    target_local = _local_dt(mid_ts)
    target_midnight = _local_midnight_ts(target_local)
    prev_midnight = target_midnight - 86400
    next_midnight = target_midnight + 86400

    def day_slice(midnight):
        m0, m1 = midnight, midnight + 86400
        return s[(s["timestamp"] >= m0) & (s["timestamp"] < m1)]

    prev_hr, prev_act = build_day_buffers(day_slice(prev_midnight), prev_midnight)
    tgt_hr, tgt_act = build_day_buffers(day_slice(target_midnight), target_midnight)
    nxt_hr, nxt_act = build_day_buffers(day_slice(next_midnight), next_midnight)

    # Ground-truth phases keyed by minute index relative to TARGET midnight
    # (range may be negative for pre-midnight or >=1440 for next-morning).
    gt_minute = {}
    for sec, phase in second_gt.items():
        mi = int((sec - target_midnight) // 60)
        gt_minute[mi] = phase  # later seconds overwrite — fine at minute res

    return {
        "date": date_str,
        "start_ts": start_ts,
        "end_ts": end_ts,
        "target_midnight_ts": target_midnight,
        "prev": {"hr": prev_hr, "activity": prev_act},
        "target": {"hr": tgt_hr, "activity": tgt_act},
        "next": {"hr": nxt_hr, "activity": nxt_act},
        "gt_minute": gt_minute,
        "person": dict(DEFAULT_PERSON),
        "n_sensor": int(len(s)),
    }


def _coverage_score(df, date_str):
    """How well-covered is this night (sensor samples / expected)?"""
    second_gt, start_ts, end_ts = _parse_deep_dive_sleep_bounds(date_str)
    if second_gt is None or end_ts is None:
        return None
    mask = (df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)
    n = int(mask.sum())
    if n < 30:
        return None
    dur_min = (end_ts - start_ts) / 60.0
    cov = n / max(dur_min * 30.0, 1.0)  # assume ~2s cadence
    return {"date": date_str, "n": n, "dur_min": dur_min, "cov": cov,
            "start_ts": start_ts, "end_ts": end_ts}


def select_nights(df, n_nights=10):
    """Pick ~n_nights distinct nights with best coverage AND Whoop GT.

    Dedups nights that share an identical sleep window (same start/end appearing
    under two calendar dates), mirroring build_training_data's dedup.
    """
    sensor_dates = sorted(
        set(str(d) for d in df["date"].unique()
            if hasattr(d, "year") and d.year >= 2025)
    )
    cands = []
    for ds in sensor_dates:
        c = _coverage_score(df, ds)
        if c:
            cands.append(c)
    cands.sort(key=lambda c: (-c["cov"], -c["n"]))

    chosen = []
    seen_windows = set()
    for c in cands:
        key = (c["start_ts"], c["end_ts"])
        if key in seen_windows:
            continue
        seen_windows.add(key)
        chosen.append(c["date"])
        if len(chosen) >= n_nights:
            break
    return chosen


def load_sensor_df():
    """Thin wrapper so callers don't import db_loader directly."""
    df = load_from_db()
    df = df[df["date"].apply(lambda d: hasattr(d, "year") and 2025 <= d.year <= 2027)]
    return df


if __name__ == "__main__":
    df = load_sensor_df()
    nights = select_nights(df, 10)
    print("Selected nights:", nights)
    p = prepare_night(df, nights[0])
    if p:
        from collections import Counter
        hr = np.array(p["target"]["hr"])
        act = np.array(p["target"]["activity"])
        print(f"{p['date']}: target valid HR mins={(hr!=HR_MISSING).sum()} "
              f"act>0 mins={(act>0).sum()} gt mins={len(p['gt_minute'])}")
        print("  GT stage counts:", Counter(p["gt_minute"].values()))
