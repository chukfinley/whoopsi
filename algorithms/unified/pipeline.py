"""Orchestrator: for each day, run every metric module against RAW sensor data,
assemble one JSON report comparing our result to the Whoop ground truth.

  raw sensor data  ->  our algorithm (metric modules)  ->  result
                                                            + whoop value (compare only)
                                                            + delta

Whoop ground truth is NEVER an input to any module — it is only attached for
comparison in the {value, whoop, delta} blocks.

Usage:
  cd algorithms && python3 -m unified.pipeline --date 2026-05-20
  cd algorithms && python3 -m unified.pipeline --all
  cd algorithms && python3 -m unified.pipeline --all --no-hypnogram
"""

import argparse
import json
import traceback
from pathlib import Path

from . import io
from .contract import DayContext
from .metrics import sleep, vitals, stress, calories, steps, recovery, strain, trends

OUT_DIR = Path(__file__).resolve().parent / "out"

# Producers before consumers. sleep publishes window+hypnogram; vitals publishes
# hrv/rhr/resp; recovery consumes vitals. trends runs separately (cross-day).
DAY_MODULES = [
    ("sleep", sleep),
    ("vitals", vitals),
    ("stress", stress),
    ("calories", calories),
    ("steps", steps),
    ("recovery", recovery),
    ("strain", strain),
]


def run_day(date_str: str) -> dict:
    day_df = io.day_slice(date_str)
    ctx = DayContext(
        date=date_str,
        day_df=day_df,
        sensor_df=io.load_sensor(),
        gt=io.gt_for(date_str),
    )
    report = {
        "date": date_str,
        "data_quality": {
            "sensor_samples": int(len(day_df)),
            "has_rr": bool(day_df["rr1_ms"].notna().any()) if not day_df.empty else False,
        },
    }
    for name, mod in DAY_MODULES:
        try:
            result = mod.compute(ctx)
        except Exception as e:  # one module failing must not kill the day
            result = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
        ctx.extras[name] = result
        report[name] = result
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="single date YYYY-MM-DD")
    ap.add_argument("--all", action="store_true", help="all available dates")
    ap.add_argument("--min-samples", type=int, default=5000)
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)

    if args.date:
        dates = [args.date]
    elif args.all:
        dates = io.available_dates(min_samples=args.min_samples)
    else:
        ap.error("pass --date or --all")

    reports = []
    for d in dates:
        print(f"[pipeline] {d} ...", flush=True)
        rep = run_day(d)
        reports.append(rep)
        (OUT_DIR / f"{d}.json").write_text(json.dumps(rep, indent=2, default=str))

    # Cross-day trends (HRV/RHR/resp/sleep-performance over weeks/months).
    try:
        trend_report = trends.compute_all(reports)
        (OUT_DIR / "trends.json").write_text(json.dumps(trend_report, indent=2, default=str))
    except Exception as e:
        print(f"[pipeline] trends failed: {e}")

    (OUT_DIR / "all_days.json").write_text(json.dumps(reports, indent=2, default=str))
    print(f"[pipeline] wrote {len(reports)} day reports to {OUT_DIR}")


if __name__ == "__main__":
    main()
