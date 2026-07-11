"""Nap detection test: run algo5 across full day, report sleep fraction per hour.

Goal: validate that algo can detect "did user actually sleep" — same capability
Whoop has when validating user-marked sleep windows.

Usage:
    python3 test_nap_detection.py --date 2026-05-26
    python3 test_nap_detection.py --date 2026-05-26 --window-hour 14 --window-len 1.5
"""
import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from algo5_ml.engine import MLScoringEngine
from algo5_ml.features import WINDOW_SEC
from common.preprocessing import compute_rhr
from data.db_loader import load_from_db


def hourly_summary(phases, date_str):
    """Group 2-min phase predictions by hour, report sleep fraction."""
    from collections import defaultdict

    buckets = defaultdict(list)
    for p in phases:
        hh = int(p["time"].split(":")[0])
        buckets[hh].append(p["phase"])

    print(f"\n=== Hourly sleep fraction for {date_str} ===")
    print(f"{'Hour':>4} {'N':>3} {'Sleep%':>7} {'Phases (top)':<30}")
    for hh in sorted(buckets):
        phs = buckets[hh]
        n = len(phs)
        sleep_n = sum(1 for x in phs if x != "awake")
        sleep_pct = sleep_n / n * 100 if n else 0
        cnt = Counter(phs)
        top = ", ".join(f"{k}:{v}" for k, v in cnt.most_common())
        bar = "█" * int(sleep_pct / 5)
        print(f"{hh:>4} {n:>3} {sleep_pct:>6.1f}% {bar:<22} {top}")


def window_verdict(phases, start_hour, length_hours):
    """Check if a specific window looks like sleep."""
    start_min = int(start_hour * 60)
    end_min = int((start_hour + length_hours) * 60)
    in_window = []
    for p in phases:
        h, m = p["time"].split(":")
        tmin = int(h) * 60 + int(m)
        if start_min <= tmin < end_min:
            in_window.append(p["phase"])
    if not in_window:
        print(f"No data in window {start_hour:.1f}-{start_hour+length_hours:.1f}")
        return
    sleep_n = sum(1 for x in in_window if x != "awake")
    pct = sleep_n / len(in_window) * 100
    cnt = Counter(in_window)
    verdict = "SLEPT" if pct >= 50 else "NOT SLEPT"
    print(f"\n=== Window verdict {start_hour:.1f}-{start_hour+length_hours:.1f}h ===")
    print(f"  {len(in_window)} windows, sleep={pct:.1f}% → {verdict}")
    print(f"  Phases: {dict(cnt)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--window-hour", type=float, default=None,
                    help="Start hour of suspected sleep window (e.g. 14.5 = 14:30)")
    ap.add_argument("--window-len", type=float, default=1.0,
                    help="Length in hours")
    ap.add_argument("--start-hour", type=float, default=0.0,
                    help="Begin analysis at this hour (default 0=midnight)")
    ap.add_argument("--end-hour", type=float, default=24.0,
                    help="End analysis at this hour (default 24)")
    args = ap.parse_args()

    print(f"Loading sensor data...")
    df = load_from_db()
    if df.empty:
        print("No data")
        return
    df["date"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert(
        "Europe/Berlin"
    ).dt.date

    day = datetime.strptime(args.date, "%Y-%m-%d").date()
    day_df = df[df["date"] == day].copy()
    print(f"  {len(day_df)} records for {day}")
    if day_df.empty:
        return

    # Build start/end ts in local tz then to UTC
    tz = timezone(timedelta(hours=1))  # CET; close enough for hour buckets
    start_dt = datetime.combine(day, datetime.min.time()).replace(tzinfo=tz)
    start_ts = start_dt.timestamp() + args.start_hour * 3600
    end_ts = start_dt.timestamp() + args.end_hour * 3600

    # RHR from this day's lowest HR
    rhr = compute_rhr(day_df)
    print(f"  RHR estimate: {rhr:.1f}")

    engine = MLScoringEngine()
    engine.load()
    if engine.phase_model is None:
        print("ERROR: no trained model at algo5_ml/models/phase_model.joblib")
        return

    print(f"\nRunning algo5 on {args.start_hour:.1f}h-{args.end_hour:.1f}h...")
    phases = engine.predict_phases(day_df, rhr, start_ts, end_ts)
    print(f"  Got {len(phases)} 2-min predictions")

    if not phases:
        return

    hourly_summary(phases, args.date)

    if args.window_hour is not None:
        window_verdict(phases, args.window_hour, args.window_len)


if __name__ == "__main__":
    main()
