"""Dump N Whoop nights' Zepp-input buffers + ground truth to JSON, so the
real libzeppsleep.so can be run on the RE server (qemu) and the resulting
stages brought back for the dashboard. Local-only (needs our DB + repo deps).

  python3 algo_zepp/dump_nights.py 10  ->  /tmp/zepp_nights.json
"""
from __future__ import annotations
import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from algo_zepp.prep_whoop_to_zepp import load_sensor_df, select_nights, prepare_night


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    df = load_sensor_df()
    dates = select_nights(df, n_nights=n)
    out = []
    for ds in dates:
        night = prepare_night(df, ds)
        if night is None:
            continue
        # JSON-safe: gt_minute keys to str
        night = dict(night)
        night["gt_minute"] = {str(k): v for k, v in night["gt_minute"].items()}
        out.append(night)
    Path("/tmp/zepp_nights.json").write_text(json.dumps(out))
    print(f"dumped {len(out)} nights -> /tmp/zepp_nights.json")
    for nn in out:
        print(f"  {nn['date']}  sensor={nn['n_sensor']}  gt_min={len(nn['gt_minute'])}")


if __name__ == "__main__":
    main()
