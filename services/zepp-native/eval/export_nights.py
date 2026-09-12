"""Export Whoop nights as the JSON the Kotlin app (apps/zepp-kt) consumes.

One JSON file, one entry per night, holding exactly what the vendor library reads:
full-day per-minute HR (previous + target day) and the 7-byte/min "algo" record,
plus the Whoop deep-dive hypnogram as ground truth and the local midnight epoch so
the phone can turn minute indices back into real clock times.

    python3 services/zepp-native/eval/export_nights.py --out data/zepp_in.json [--limit 20]

Push it with:
    adb push data/zepp_in.json /sdcard/Android/data/dev.chuk.zeppsleep/files/zepp_in.json
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user/git/whoop/algorithms")

from algo_zepp.prep_zepp_v2 import prepare_night, local_utc_offset_min  # noqa: E402
from algo_zepp.prep_whoop_to_zepp import load_sensor_df  # noqa: E402
from algo_zepp.run_zepp_hr_eval import deep_dive_dates  # noqa: E402

import pandas as pd  # noqa: E402

STAGES = ("awake", "light", "deep", "rem")


def b64(x) -> str:
    return base64.b64encode(bytes(x)).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/zepp_in.json")
    ap.add_argument("--limit", type=int, default=0, help="0 = all nights with ground truth")
    ap.add_argument("--act-scale", type=float, default=0.1,
                    help="extra factor on the activity byte (the sleep-window gate is "
                         "activity-sensitive; 0.1 reliably fires on Whoop gyro data)")
    ap.add_argument("--no-probs", action="store_true",
                    help="zero the deepProb/remProb bytes (they act as the algo switch)")
    args = ap.parse_args()

    df = load_sensor_df()
    days = pd.to_datetime(df["timestamp"], unit="s")
    have = set(days.dt.strftime("%Y-%m-%d"))
    dates = sorted(set(deep_dive_dates()) & have)
    if args.limit:
        dates = dates[-args.limit:]
    print(f"{len(dates)} candidate nights")

    nights = []
    for ds in dates:
        try:
            nt = prepare_night(df, ds, with_probs=not args.no_probs, prestage=False)
        except Exception as exc:  # noqa: BLE001
            print(f"  {ds}: prep failed ({exc})")
            continue
        if not nt:
            continue
        gt = {k: v for k, v in nt["gt_minute"].items() if v in STAGES}
        if not gt:
            continue

        ap_arr = np.asarray(nt["algo_prev"], dtype=np.uint8).reshape(1440, 7).copy()
        at_arr = np.asarray(nt["algo_target"], dtype=np.uint8).reshape(1440, 7).copy()
        # keep the UNSCALED activity too: the window-locked stager wants the raw
        # gyro byte, only the full pipeline's window gate needs the damped one.
        act_prev_raw = ap_arr[:, 1].copy()
        act_target_raw = at_arr[:, 1].copy()
        for a in (ap_arr, at_arr):
            a[:, 0] = 0
            a[:, 1] = np.clip(a[:, 1] * args.act_scale, 0, 255).astype(np.uint8)

        def hr_bytes(vals):
            return bytes(int(v) if 0 <= int(v) < 256 else 254 for v in vals)

        p = nt["person"]
        mid = int(nt["target_midnight_ts"])
        nights.append({
            "date": ds,
            "midnight_ts": mid,
            "tz_offset_min": local_utc_offset_min(mid),
            "person": [p["gender"], p["height"], p["weight"], p["age"], p["goal"]],
            "rem_flag": 1,
            "algo_prev": b64(ap_arr.reshape(-1)),
            "algo_target": b64(at_arr.reshape(-1)),
            "hr_prev": b64(hr_bytes(nt["hr_prev"])),
            "hr_target": b64(hr_bytes(nt["hr_target"])),
            "act_prev": b64(act_prev_raw),
            "act_target": b64(act_target_raw),
            "gt": gt,
            # Whoop's own sleep window — the window-locked stager (HeartRateClass::
            # sleep_stage) needs one, and the band already gives us this.
            "win_start": int(nt["onset_min_target"]),
            "win_stop": int(nt["off_min_target"]),
        })
        print(f"  {ds}: gt {len(gt)} min, onset {nt['onset_min_target']}, "
              f"offset {nt['off_min_target']}, tz +{local_utc_offset_min(mid)}min")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"nights": nights}))
    print(f"wrote {out} ({len(nights)} nights, {out.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
