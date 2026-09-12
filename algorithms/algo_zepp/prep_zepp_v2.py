"""Whoop raw sensor -> FULL Zepp algo input buffers (v2).

Improvements over prep_whoop_to_zepp / dump_nights_fullday:
  * Builds the FULL 7-byte/min "algo" array per day (not just HR+activity),
    so we can feed the band-firmware fields the native lib's Deep/REM staging
    actually reads:  byte5 = deepProb, byte6 = remProb.
  * Synthesizes deepProb / remProb per minute from OUR features
    (RR-interval HRV + HR + movement), because Whoop gives us no firmware probs.
    Deep  ~ high HRV (RMSSD), low HR (near nightly floor), very low motion.
    REM   ~ HR variability / elevated HR, low motion, later in the night.
  * Computes per-minute RMSSD/SDNN from the unified DB's rr1/rr2 beat intervals.
  * Emits FULL-day HR (prev + target) so processData's baseline normalisation
    works (the lib needs daytime HR to normalise; sleep-window-only -> 0 segs).

Output JSON (one list of night dicts) is consumed by the server harness
`zepp_server_harness.py` (runs the real lib via qemu) and by the dashboard.

Per-minute byte layout (algo array, 7 bytes, see ZEPP_INPUT_SPEC.md):
  [0]=sportMode(126 blank / 0) [1]=activity 0..255 [2]=steps [3]=retain
  [4]=sleepPostureAndProb [5]=deepProb [6]=remProb
"""
from __future__ import annotations

import sys
import json
from pathlib import Path
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo5_ml.features import _parse_deep_dive_sleep_bounds  # noqa: E402

# Real zone, NOT a fixed +1h: a fixed offset shifts every summer (CEST)
# night by 60 minutes, which showed up as the "time jump" in earlier runs.
TZ = ZoneInfo("Europe/Berlin")
HR_MISSING = 254

# Activity is derived from GYRO (rotational motion), NOT accel-`movement`.
# Diagnosis 2026-06-19: Whoop `movement = |‖accel‖-1g|` does NOT separate sleep
# from wake (sleep mean ~0.36 vs day ~0.45 — a dead end, matches the project's
# accel-actigraphy findings). GYRO does: sleep p90 ~0.016 vs day p90 ~0.13 (~8x).
# The native Zepp `useActive` sleep-detection gate needs QUIET sleep (< ~21 on the
# 0..255 byte). With accel the sleep window scored median 93 (looked MORE active
# than day) -> the lib found NO sleep and returned []. Gyro fixes it.
# ACT_SCALE=800 puts quiet sleep at median ~12 / p90 ~22 (≈85% under the gate)
# while daytime gyro stays above it. (Sweep-verified on server.)
ACT_SCALE = 800.0
ACT_SOURCE = "gyro"   # "gyro" | "movement"

DEFAULT_PERSON = dict(gender=1, height=178, weight=75, age=30, goal=8000)


def _local_dt(ts):
    """Wall-clock time in the user's timezone (DST-correct)."""
    return datetime.fromtimestamp(ts, TZ).replace(tzinfo=None)


def _local_midnight_ts(local_dt):
    """Epoch seconds of local midnight of that day (DST-correct)."""
    midnight_local = datetime(local_dt.year, local_dt.month, local_dt.day, tzinfo=TZ)
    return int(midnight_local.timestamp())


def local_utc_offset_min(ts):
    """Minutes east of UTC in effect at `ts` (60 in CET, 120 in CEST)."""
    return int(datetime.fromtimestamp(ts, TZ).utcoffset().total_seconds() // 60)


def _per_minute_features(df_day, midnight_ts):
    """Aggregate sensor rows of one calendar day into per-minute arrays.

    Returns dict of length-1440 numpy arrays:
      hr (int, 254=missing), act (int 0..255), rmssd (float nan=missing),
      sdnn (float), valid (bool), n (int sample count/min).
    """
    hr = np.full(1440, HR_MISSING, dtype=float)
    act = np.zeros(1440, dtype=float)
    rmssd = np.full(1440, np.nan)
    sdnn = np.full(1440, np.nan)
    nmin = np.zeros(1440, dtype=int)

    if df_day.empty:
        return dict(hr=hr, act=act, rmssd=rmssd, sdnn=sdnn, n=nmin)

    ts = df_day["timestamp"].values
    mins = ((ts - midnight_ts) // 60).astype(int)
    in_range = (mins >= 0) & (mins < 1440)
    mins = mins[in_range]
    hr_vals = df_day["hr"].values[in_range].astype(float)
    if ACT_SOURCE == "gyro":
        mv_vals = np.abs(df_day["gyro"].values[in_range].astype(float))
    else:
        mv_vals = df_day["movement"].values[in_range].astype(float)
    rr1 = df_day["rr1_ms"].values[in_range].astype(float)
    rr2 = df_day["rr2_ms"].values[in_range].astype(float)

    order = np.argsort(mins, kind="stable")
    mins_s = mins[order]
    hr_s = hr_vals[order]
    mv_s = mv_vals[order]
    rr1_s = rr1[order]
    rr2_s = rr2[order]

    uniq, starts = np.unique(mins_s, return_index=True)
    starts = list(starts) + [len(mins_s)]
    for k, mi in enumerate(uniq):
        lo, hi = starts[k], starts[k + 1]
        nmin[mi] = hi - lo
        h = hr_s[lo:hi]
        hv = h[(h > 30) & (h <= 220)]
        if len(hv) > 0:
            hr[mi] = float(np.median(hv))
        m = mv_s[lo:hi]
        m = m[np.isfinite(m)]
        if len(m) > 0:
            act[mi] = float(np.percentile(m, 90))
        # HRV from RR intervals within this minute (interleave rr1,rr2)
        beats = []
        for a, b in zip(rr1_s[lo:hi], rr2_s[lo:hi]):
            if np.isfinite(a) and 250 < a < 2000:
                beats.append(a)
            if np.isfinite(b) and 250 < b < 2000:
                beats.append(b)
        if len(beats) >= 4:
            beats = np.asarray(beats)
            dif = np.diff(beats)
            dif = dif[np.abs(dif) < 250]  # drop artifacts
            if len(dif) >= 3:
                rmssd[mi] = float(np.sqrt(np.mean(dif ** 2)))
            sdnn[mi] = float(np.std(beats))
    return dict(hr=hr, act=act, rmssd=rmssd, sdnn=sdnn, n=nmin)


def _act_byte(act_raw):
    return np.clip(np.round(act_raw * ACT_SCALE), 0, 255).astype(int)


def _synth_probs(hr, act_byte, rmssd, sdnn, midnight_ts, start_ts, end_ts):
    """Synthesize per-minute deepProb (byte5) and remProb (byte6) in 0..255.

    Uses nightly-relative HR and HRV (z within the sleep window) so it adapts
    to the person/night. Returns (deep_prob[1440], rem_prob[1440]) uint8.
    deep: high RMSSD + low HR + low motion.
    rem : elevated/variable HR + low motion + later night, low RMSSD.
    """
    deep = np.zeros(1440, dtype=float)
    rem = np.zeros(1440, dtype=float)

    onset_min = int((start_ts - midnight_ts) // 60)
    off_min = int((end_ts - midnight_ts) // 60)
    onset_min = max(0, min(1439, onset_min))
    off_min = max(0, min(1439, off_min))
    if off_min <= onset_min:
        return deep.astype(np.uint8), rem.astype(np.uint8)

    win = np.arange(onset_min, off_min + 1)
    valid = (hr[win] > 30) & (hr[win] <= 220)
    w = win[valid]
    if len(w) < 20:
        return deep.astype(np.uint8), rem.astype(np.uint8)

    hr_w = hr[w]
    hr_floor = np.percentile(hr_w, 10)
    hr_med = np.median(hr_w)
    hr_p90 = np.percentile(hr_w, 90)
    hr_rng = max(hr_p90 - hr_floor, 4.0)

    rm = rmssd.copy()
    finite = np.isfinite(rm[w])
    if finite.sum() >= 10:
        rm_med = np.nanmedian(rm[w])
        rm_p90 = np.nanpercentile(rm[w], 90)
    else:
        rm_med, rm_p90 = 40.0, 80.0
    rm_rng = max(rm_p90 - rm_med, 10.0)

    win_len = off_min - onset_min
    for mi in w:
        h = hr[mi]
        a = act_byte[mi]
        r = rm[mi]
        # normalised features (0..1-ish)
        hr_low = np.clip((hr_med - h) / hr_rng + 0.3, 0, 1)      # near floor -> high
        hr_high = np.clip((h - hr_med) / hr_rng + 0.2, 0, 1)     # above median -> high
        still = np.clip(1.0 - a / 60.0, 0, 1)                    # low motion -> high
        if np.isfinite(r):
            hrv_high = np.clip((r - rm_med) / rm_rng + 0.4, 0, 1)
        else:
            hrv_high = 0.4
        cyc = (mi - onset_min) / max(win_len, 1)                 # 0..1 night progress
        deep_bias = np.clip(1.2 - cyc, 0.2, 1.0)                 # deep earlier
        rem_bias = np.clip(0.3 + cyc, 0.3, 1.0)                  # rem later

        d = hr_low * 0.45 + hrv_high * 0.35 + still * 0.20
        d *= deep_bias
        re = hr_high * 0.45 + (1 - hrv_high) * 0.25 + still * 0.30
        re *= rem_bias

        deep[mi] = np.clip(d, 0, 1) * 255
        rem[mi] = np.clip(re, 0, 1) * 255

    return deep.astype(np.uint8), rem.astype(np.uint8)


def _prestage_byte0(hr, act_byte, rmssd, midnight_ts, start_ts, end_ts):
    """Coarse per-minute stage code (byte0) from OUR features, for the
    PASSTHROUGH upper-bound experiment.

    The native lib does NOT stage from HR/activity — it RLE-passes byte0. So to
    get ANY hypnogram out, we must hand it a per-minute pre-classification.
    This is a simple HRV/HR/motion rule (Deep=low HR+high HRV+still,
    REM=elevated/variable HR+still+late, Awake=motion/HR spike, else Light).
    Returns a 1440 int array with 0 outside the sleep window, stage codes inside.
    """
    out = np.zeros(1440, dtype=int)
    onset = max(0, min(1439, int((start_ts - midnight_ts) // 60)))
    off = max(0, min(1439, int((end_ts - midnight_ts) // 60)))
    if off <= onset:
        return out
    win = np.arange(onset, off + 1)
    valid = (hr[win] > 30) & (hr[win] <= 220)
    w = win[valid]
    if len(w) < 20:
        return out
    hr_w = hr[w]
    hr_floor = np.percentile(hr_w, 10)
    hr_med = np.median(hr_w)
    hr_p90 = np.percentile(hr_w, 90)
    rm_med = np.nanmedian(rmssd[w]) if np.isfinite(rmssd[w]).any() else 40.0
    win_len = off - onset
    for mi in win:
        if not ((hr[mi] > 30) and (hr[mi] <= 220)):
            out[mi] = 7  # missing HR inside window -> awake/disturbance
            continue
        h = hr[mi]; a = act_byte[mi]; r = rmssd[mi]
        cyc = (mi - onset) / max(win_len, 1)
        if a > 60 or h > hr_p90 + 6:
            out[mi] = 7  # awake
        elif h <= hr_floor + 4 and a < 30 and (np.isfinite(r) and r > rm_med) and cyc < 0.7:
            out[mi] = 5  # deep
        elif (h > hr_med or (np.isfinite(r) and r < rm_med)) and a < 40 and cyc > 0.3:
            out[mi] = 8  # rem
        else:
            out[mi] = 4  # light
    return out


def _algo_bytes(act_byte, deep_prob, rem_prob, with_probs, byte0=None):
    """Build 1440*7 algo byte array. byte0=mode (126 blank, or pre-staged code);
    activity in byte1; deep/rem prob in byte5/6 when with_probs."""
    arr = bytearray(1440 * 7)
    for i in range(1440):
        o = i * 7
        if byte0 is not None and byte0[i] in (4, 5, 7, 8):
            arr[o + 0] = int(byte0[i])
        else:
            arr[o + 0] = 126       # blank mode (no on-device staging)
        arr[o + 1] = int(act_byte[i]) & 0xFF
        if with_probs:
            arr[o + 5] = int(deep_prob[i]) & 0xFF
            arr[o + 6] = int(rem_prob[i]) & 0xFF
    return bytes(arr)


def prepare_night(df, date_str, with_probs=True, prestage=False):
    second_gt, start_ts, end_ts = _parse_deep_dive_sleep_bounds(date_str)
    if second_gt is None or start_ts is None or end_ts is None:
        return None
    mid_ts = (start_ts + end_ts) // 2
    target_midnight = _local_midnight_ts(_local_dt(mid_ts))
    prev_midnight = target_midnight - 86400
    next_midnight = target_midnight + 86400

    s = df[(df["timestamp"] >= prev_midnight) & (df["timestamp"] < next_midnight + 86400)]
    if len(s) < 100:
        return None

    def day(m):
        return s[(s["timestamp"] >= m) & (s["timestamp"] < m + 86400)]

    pv = _per_minute_features(day(prev_midnight), prev_midnight)
    tg = _per_minute_features(day(target_midnight), target_midnight)

    pv_act_b = _act_byte(pv["act"])
    tg_act_b = _act_byte(tg["act"])

    # probs only meaningful around the sleep window (on target day timeline)
    tg_deep, tg_rem = _synth_probs(tg["hr"], tg_act_b, tg["rmssd"], tg["sdnn"],
                                   target_midnight, start_ts, end_ts)
    # prev-day evening sleep tail (sleep crossing midnight): synth probs over the
    # part of the window that falls on prev day (onset before midnight).
    pv_deep = np.zeros(1440, dtype=np.uint8)
    pv_rem = np.zeros(1440, dtype=np.uint8)
    if start_ts < target_midnight:
        pv_deep, pv_rem = _synth_probs(pv["hr"], pv_act_b, pv["rmssd"], pv["sdnn"],
                                       prev_midnight, start_ts,
                                       min(end_ts, target_midnight - 60))

    tg_b0 = pv_b0 = None
    if prestage:
        tg_b0 = _prestage_byte0(tg["hr"], tg_act_b, tg["rmssd"],
                                target_midnight, start_ts, end_ts)
        if start_ts < target_midnight:
            pv_b0 = _prestage_byte0(pv["hr"], pv_act_b, pv["rmssd"],
                                    prev_midnight, start_ts,
                                    min(end_ts, target_midnight - 60))

    def hr_bytes(hr):
        out = np.where((hr > 30) & (hr <= 220), np.round(hr), HR_MISSING)
        return np.clip(out, 0, 254).astype(int).tolist()

    gt_minute = {}
    for sec, phase in second_gt.items():
        gt_minute[str(int((sec - target_midnight) // 60))] = phase

    return {
        "date": date_str,
        "start_ts": int(start_ts), "end_ts": int(end_ts),
        "target_midnight_ts": int(target_midnight),
        "hr_prev": hr_bytes(pv["hr"]),
        "hr_target": hr_bytes(tg["hr"]),
        "algo_prev": list(_algo_bytes(pv_act_b, pv_deep, pv_rem, with_probs, pv_b0)),
        "algo_target": list(_algo_bytes(tg_act_b, tg_deep, tg_rem, with_probs, tg_b0)),
        "gt_minute": gt_minute,
        "person": dict(DEFAULT_PERSON),
        "n_sensor": int(len(s)),
        # diagnostics
        "onset_min_target": int((start_ts - target_midnight) // 60),
        "off_min_target": int((end_ts - target_midnight) // 60),
    }


def main():
    from algo_zepp.prep_whoop_to_zepp import load_sensor_df, select_nights
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    with_probs = "--noprobs" not in sys.argv
    out_path = "/tmp/zepp_v2_nights.json"
    for a in sys.argv:
        if a.startswith("--out="):
            out_path = a.split("=", 1)[1]

    prestage = "--prestage" in sys.argv
    df = load_sensor_df()
    dates = select_nights(df, n_nights=n)
    out = []
    for ds in dates:
        nt = prepare_night(df, ds, with_probs=with_probs, prestage=prestage)
        if nt:
            out.append(nt)
            from collections import Counter
            gc = Counter(nt["gt_minute"].values())
            tg_valid = sum(1 for v in nt["hr_target"] if v != HR_MISSING)
            print(f"  {ds}: sensor={nt['n_sensor']} tgValidHR={tg_valid} "
                  f"onset={nt['onset_min_target']} off={nt['off_min_target']} "
                  f"GT(D{gc.get('deep',0)}/L{gc.get('light',0)}/R{gc.get('rem',0)}/A{gc.get('awake',0)})")
    Path(out_path).write_text(json.dumps(out))
    print(f"dumped {len(out)} nights -> {out_path}  (with_probs={with_probs})")


if __name__ == "__main__":
    main()
