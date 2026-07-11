"""Per-epoch feature extractor for the reverse-engineered Zepp/Amazfit FIRMWARE
sleep-staging algorithm.

We are RE-ing the *firmware* stager (not the phone `libdataProcess.so`, which is a
proven dead passthrough). The firmware algo's debug logs reveal its inputs:

    hrv_stress, hrv=%f, stress=%d, stress_sleep=%f
    hrv_stress, pos=%d, all=%d, act_l=%d, act_h=%d

i.e. its features are:
  * HRV  — derived from PPG beat-to-beat (RR) intervals  -> we HAVE real RR
  * HR   — mean heart rate
  * activity / motion — split into a low band (act_l) and a high band (act_h)

This script builds a per-epoch feature table per night from our Whoop unified DB
so the recovered firmware algorithm can later be plugged in and scored against
Whoop ground-truth (apples-to-apples with algo12's LONO harness).

Epoch handling: parameterizable. Default 60 s (the firmware works at 1 sample /
minute, see ZEPP_INPUT_SPEC.md), with `--epoch 30` also supported.

Output: one parquet (+ csv) per usable night under `algo_zepp_fw/features/`.

A night is *usable* if it has BOTH Whoop ground-truth stages (deep-dive) and at
least some valid RR intervals (the HRV signal the firmware depends on).

Run:
    cd algorithms && python3 -m algo_zepp_fw.build_features          # 60 s epochs
    cd algorithms && python3 -m algo_zepp_fw.build_features --epoch 30
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

_THIS = Path(__file__).resolve()
_ALGO_DIR = _THIS.parent.parent          # .../algorithms
sys.path.insert(0, str(_ALGO_DIR))

from data.db_loader import load_from_db                              # noqa: E402
from algo5_ml.features import (                                       # noqa: E402
    _parse_deep_dive_sleep_bounds,
    PHASE_TO_INT,
    INT_TO_PHASE,
)

FEATURES_DIR = _THIS.parent / "features"

# --- firmware-relevant constants -------------------------------------------------
# act_l / act_h split: the firmware separates "low" vs "high" motion. We use the
# gyro magnitude as the primary motion signal (on Whoop, gyro separates sleep/wake
# far better than accel magnitude — see project memory). Accel movement is kept as
# a secondary feature. These thresholds are gyro units (rad/s-ish, device native).
GYRO_LOW_THRESH = 0.02    # below = essentially still
GYRO_HIGH_THRESH = 0.10   # above = clear gross movement / wake-like

# RR validity (ms). Mirrors db_loader.
RR_MIN_MS = 300
RR_MAX_MS = 2000


# --------------------------------------------------------------------------------
def _hrv_metrics(rr_ms: np.ndarray) -> dict:
    """Time-domain HRV from beat-to-beat RR intervals (ms) within one epoch.

    Returns RMSSD, SDNN, mean_rr, pnn50, plus the count of beats used. All NaN if
    too few beats. These are the standard short-window HRV metrics; RMSSD is the
    closest analogue to the firmware's `hrv=%f` (parasympathetic / vagal tone).
    """
    rr = rr_ms[np.isfinite(rr_ms)]
    rr = rr[(rr >= RR_MIN_MS) & (rr <= RR_MAX_MS)]
    n = len(rr)
    if n < 2:
        return dict(rr_rmssd=np.nan, rr_sdnn=np.nan, rr_mean=np.nan,
                    rr_pnn50=np.nan, rr_count=n)
    diffs = np.diff(rr)
    rmssd = float(np.sqrt(np.mean(diffs ** 2)))
    sdnn = float(np.std(rr, ddof=1)) if n >= 3 else float(np.std(rr))
    mean_rr = float(np.mean(rr))
    pnn50 = float(np.mean(np.abs(diffs) > 50.0) * 100.0)  # percent
    return dict(rr_rmssd=rmssd, rr_sdnn=sdnn, rr_mean=mean_rr,
                rr_pnn50=pnn50, rr_count=n)


def _collect_rr(chunk: pd.DataFrame) -> np.ndarray:
    """Gather all beat-to-beat RR intervals present in an epoch.

    The unified DB stores up to rr1/rr2 per 1-2 s record; we pool rr1_ms and
    rr2_ms across the epoch into one RR series for HRV computation.
    """
    cols = [c for c in ("rr1_ms", "rr2_ms") if c in chunk.columns]
    if not cols:
        return np.array([])
    vals = []
    for c in cols:
        vals.append(chunk[c].to_numpy(dtype=float))
    return np.concatenate(vals) if vals else np.array([])


def _motion_metrics(chunk: pd.DataFrame) -> dict:
    """Activity-level features from gyro (primary) + accel movement (secondary).

    Mirrors the firmware's act_l / act_h low/high activity counts:
      * act_l = fraction of samples in this epoch with low (but non-zero) motion
      * act_h = fraction of samples with high / gross motion
    Primary signal is gyro magnitude (best sleep/wake separator on Whoop).
    """
    out = {}
    gyro = chunk["gyro"].to_numpy(dtype=float) if "gyro" in chunk.columns else np.array([])
    gyro = np.abs(gyro[np.isfinite(gyro)])
    if len(gyro):
        out["gyro_mean"] = float(np.mean(gyro))
        out["gyro_p90"] = float(np.percentile(gyro, 90))
        out["gyro_max"] = float(np.max(gyro))
        out["gyro_std"] = float(np.std(gyro))
        # firmware-style low/high activity *counts* (as fractions of epoch samples)
        out["act_l"] = float(np.mean((gyro > GYRO_LOW_THRESH) & (gyro <= GYRO_HIGH_THRESH)))
        out["act_h"] = float(np.mean(gyro > GYRO_HIGH_THRESH))
    else:
        out.update(gyro_mean=np.nan, gyro_p90=np.nan, gyro_max=np.nan,
                   gyro_std=np.nan, act_l=np.nan, act_h=np.nan)

    # secondary: accel movement magnitude (|accel|-1 g)
    mv = chunk["movement"].to_numpy(dtype=float) if "movement" in chunk.columns else np.array([])
    mv = mv[np.isfinite(mv)]
    if len(mv):
        out["accel_mv_mean"] = float(np.mean(mv))
        out["accel_mv_p90"] = float(np.percentile(mv, 90))
        out["accel_mv_max"] = float(np.max(mv))
    else:
        out.update(accel_mv_mean=np.nan, accel_mv_p90=np.nan, accel_mv_max=np.nan)
    return out


def _hr_metrics(chunk: pd.DataFrame) -> dict:
    hr = chunk["hr"].to_numpy(dtype=float) if "hr" in chunk.columns else np.array([])
    hr = hr[(hr > 30) & (hr < 220)]
    if len(hr) == 0:
        return dict(hr_mean=np.nan, hr_std=np.nan, hr_min=np.nan, hr_max=np.nan)
    return dict(hr_mean=float(np.mean(hr)), hr_std=float(np.std(hr)),
                hr_min=float(np.min(hr)), hr_max=float(np.max(hr)))


# --------------------------------------------------------------------------------
def build_night(date_str: str, df: pd.DataFrame, epoch_sec: int,
                min_samples_frac: float = 0.20) -> pd.DataFrame | None:
    """Build the per-epoch feature table for one night.

    Aligns each epoch to the Whoop ground-truth stage using the SAME majority-vote
    over per-second labels that algo5/algo12 use, so the labels are identical.
    Returns None if the night has no usable ground truth.
    """
    second_gt, start_ts, end_ts = _parse_deep_dive_sleep_bounds(date_str)
    if second_gt is None or len(second_gt) < 600:
        return None

    mask = (df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)
    sleep_df = df[mask]
    if len(sleep_df) < 30:
        return None

    # sample interval (1 s or 2 s capture)
    ts_arr = sleep_df["timestamp"].to_numpy()
    if len(ts_arr) > 10:
        median_interval = float(np.median(np.diff(ts_arr[:200])))
        if median_interval <= 0:
            median_interval = 1.0
    else:
        median_interval = 1.0

    rows = []
    win = int(start_ts)
    while win + epoch_sec <= int(end_ts):
        we = win + epoch_sec
        chunk = sleep_df[(sleep_df["timestamp"] >= win) & (sleep_df["timestamp"] < we)]

        min_samples = max(3, int(epoch_sec / median_interval * min_samples_frac))
        if len(chunk) < min_samples:
            win += epoch_sec
            continue

        # ground truth: majority over per-second labels (identical to algo12)
        gt = [second_gt[s] for s in range(win, we) if s in second_gt]
        if not gt:
            win += epoch_sec
            continue
        dominant = Counter(gt).most_common(1)[0][0]
        label = PHASE_TO_INT[dominant]

        feat = {
            "epoch_start_ts": win,
            "epoch_sec": epoch_sec,
            "n_samples": int(len(chunk)),
        }
        feat.update(_hr_metrics(chunk))
        feat.update(_hrv_metrics(_collect_rr(chunk)))
        feat.update(_motion_metrics(chunk))
        feat["stage_int"] = int(label)
        feat["stage"] = INT_TO_PHASE[label]
        rows.append(feat)
        win += epoch_sec

    if len(rows) < 50:  # too few epochs for a meaningful night (algo12 threshold)
        return None

    out = pd.DataFrame(rows)
    out.insert(0, "date", date_str)
    # epoch index within night
    out.insert(1, "epoch_idx", np.arange(len(out)))
    # minutes since sleep onset (firmware-style time base)
    out["t_min"] = (out["epoch_start_ts"] - start_ts) / 60.0
    return out


def main():
    ap = argparse.ArgumentParser(description="Build per-epoch Zepp-firmware feature tables.")
    ap.add_argument("--epoch", type=int, default=60, help="epoch length in seconds (60 or 30)")
    ap.add_argument("--out", default=str(FEATURES_DIR), help="output dir")
    ap.add_argument("--csv", action="store_true", help="also write CSV alongside parquet")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[build_features] epoch={args.epoch}s  out={out_dir}", flush=True)
    print("[build_features] loading unified sensor DB ...", flush=True)
    df = load_from_db()
    if df.empty:
        print("No sensor data found. Abort.")
        return

    sensor_dates = sorted(
        {str(d) for d in df["date"].unique() if hasattr(d, "year") and d.year >= 2025}
    )
    print(f"[build_features] {len(sensor_dates)} candidate sensor dates", flush=True)

    usable, skipped_nogt, skipped_norr = [], 0, 0
    summary = []
    for date_str in sensor_dates:
        night = build_night(date_str, df, args.epoch)
        if night is None:
            skipped_nogt += 1
            continue
        rr_epochs = int((night["rr_count"] >= 2).sum())
        if rr_epochs == 0:
            # no HRV signal at all -> firmware algo can't run; record but skip
            skipped_norr += 1
            continue

        stem = f"{date_str}_epoch{args.epoch}s"
        pq = out_dir / f"{stem}.parquet"
        night.to_parquet(pq, index=False)
        if args.csv:
            night.to_csv(out_dir / f"{stem}.csv", index=False)

        dist = Counter(night["stage"])
        rr_cov = rr_epochs / len(night)
        summary.append(dict(date=date_str, epochs=len(night),
                            rr_epochs=rr_epochs, rr_cov=round(rr_cov, 3),
                            awake=dist.get("awake", 0), light=dist.get("light", 0),
                            deep=dist.get("deep", 0), rem=dist.get("rem", 0)))
        usable.append(date_str)

    print("\n[build_features] DONE")
    print(f"  usable nights written : {len(usable)}")
    print(f"  skipped (no GT)       : {skipped_nogt}")
    print(f"  skipped (no RR/HRV)   : {skipped_norr}")
    if summary:
        s = pd.DataFrame(summary)
        tot = s[["epochs", "rr_epochs"]].sum()
        print(f"  total epochs          : {int(tot['epochs'])}")
        print(f"  epochs with HRV (rr>=2): {int(tot['rr_epochs'])} "
              f"({100*tot['rr_epochs']/tot['epochs']:.1f}%)")
        print(f"  mean RR coverage/night: {s['rr_cov'].mean()*100:.1f}%")
        s.to_csv(out_dir / f"_index_epoch{args.epoch}s.csv", index=False)
        print(f"  index written         : {out_dir / f'_index_epoch{args.epoch}s.csv'}")


if __name__ == "__main__":
    main()
