"""Like dump_nights.py but builds FULL prev/target/next day HR+activity buffers
(not just the sleep window), so the Zepp algo's processData has the daytime HR
baseline it needs to normalize HR and discriminate Deep/REM.

  python3 algo_zepp/dump_nights_fullday.py 10  ->  /tmp/zepp_nights.json
"""
from __future__ import annotations
import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from algo_zepp.prep_whoop_to_zepp import (
    load_sensor_df, select_nights, build_day_buffers,
    _local_dt, _local_midnight_ts, DEFAULT_PERSON,
)
from algo5_ml.features import _parse_deep_dive_sleep_bounds


def prepare_fullday(df, date_str):
    second_gt, start_ts, end_ts = _parse_deep_dive_sleep_bounds(date_str)
    if second_gt is None or start_ts is None or end_ts is None:
        return None
    mid_ts = (start_ts + end_ts) // 2
    target_midnight = _local_midnight_ts(_local_dt(mid_ts))
    prev_midnight = target_midnight - 86400
    next_midnight = target_midnight + 86400

    # FULL 3-day window of sensor data (no sleep-window mask)
    s = df[(df["timestamp"] >= prev_midnight) & (df["timestamp"] < next_midnight + 86400)]
    if len(s) < 100:
        return None

    def day(m):
        return s[(s["timestamp"] >= m) & (s["timestamp"] < m + 86400)]

    pv_hr, pv_act = build_day_buffers(day(prev_midnight), prev_midnight)
    tg_hr, tg_act = build_day_buffers(day(target_midnight), target_midnight)
    nx_hr, nx_act = build_day_buffers(day(next_midnight), next_midnight)

    gt_minute = {}
    for sec, phase in second_gt.items():
        gt_minute[str(int((sec - target_midnight) // 60))] = phase

    return {
        "date": date_str, "start_ts": start_ts, "end_ts": end_ts,
        "target_midnight_ts": target_midnight,
        "prev": {"hr": pv_hr, "activity": pv_act},
        "target": {"hr": tg_hr, "activity": tg_act},
        "next": {"hr": nx_hr, "activity": nx_act},
        "gt_minute": gt_minute, "person": dict(DEFAULT_PERSON),
        "n_sensor": int(len(s)),
    }


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    df = load_sensor_df()
    dates = select_nights(df, n_nights=n)
    out = []
    for ds in dates:
        nt = prepare_fullday(df, ds)
        if nt:
            out.append(nt)
    Path("/tmp/zepp_nights.json").write_text(json.dumps(out))
    print(f"dumped {len(out)} full-day nights -> /tmp/zepp_nights.json")
    for nn in out:
        tg_valid = sum(1 for v in nn["target"]["hr"] if v != 254)
        print(f"  {nn['date']}  sensor={nn['n_sensor']}  target_validHR_min={tg_valid}  gt={len(nn['gt_minute'])}")


if __name__ == "__main__":
    main()
