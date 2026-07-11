"""Window-level features for separating AWAKE from LIGHT sleep.

Built from raw per-second sensor samples (movement, HR, RR/HRV, gyro) inside a
2-minute window plus a small amount of look-back context for "time since last
movement" and positional priors.

The headline finding (see awake_findings.md) is that AWAKE windows differ from
LIGHT mainly in *movement burstiness, sustained motion, and jerk* and in their
*position within the night* (sleep-onset latency + morning wake). Mean movement
alone under-separates; the burst / jerk / sustained-fraction family is much
stronger.

Public API
----------
build_windows(df, second_gt, start_ts, end_ts, win_sec=120, step_sec=120)
    -> (X: np.ndarray, y: np.ndarray, meta: list[dict], feature_names: list[str])
    y in {0:awake, 1:light, 2:deep, 3:rem, -1:unknown}

WINDOW_FEATURE_NAMES
    canonical ordered feature-name list.
"""
from __future__ import annotations

import numpy as np

PHASE_TO_INT = {"awake": 0, "light": 1, "deep": 2, "rem": 3}

# Movement "event" threshold in |‖a‖-1| units. Tuned from awake/light separation.
MOVE_THRESH = 0.02
BURST_THRESH = 0.05   # bigger movements / clear bursts

WINDOW_FEATURE_NAMES = [
    # --- baseline movement ---
    "mv_mean", "mv_std", "mv_max", "mv_p90", "mv_median",
    # --- movement burstiness / events ---
    "mv_frac_above_thr",       # fraction of seconds with movement > MOVE_THRESH
    "mv_frac_above_burst",     # fraction with movement > BURST_THRESH
    "mv_n_events",             # # of distinct movement events (rising edges)
    "mv_event_rate",           # events per minute
    "mv_longest_burst",        # longest run (sec) of movement > MOVE_THRESH
    "mv_sustained_frac",       # fraction of sec in any burst >=3s long
    # --- stillness ---
    "still_longest_streak",    # longest run (sec) below MOVE_THRESH
    "still_frac",              # fraction of seconds still
    "time_since_last_move",    # sec since last move>thr (incl. look-back), capped
    # --- jerk / derivative of movement ---
    "jerk_mean", "jerk_std", "jerk_max",
    # --- accel component variance ---
    "acc_x_var", "acc_y_var", "acc_z_var", "acc_var_sum",
    # --- gyro ---
    "gyro_mean", "gyro_std", "gyro_max",
    # --- heart rate ---
    "hr_mean", "hr_std", "hr_min", "hr_max", "hr_range",
    "hr_delta_mean_abs",       # mean |d HR/dt|
    "hr_slope",                # linear trend over window
    # --- HRV (RR based) ---
    "rmssd", "rr_std", "sdnn",
    # --- movement->HR coupling (the memory-flagged candidate) ---
    "mv_burst_to_hr_response", # corr / response of HR to movement bursts
    "hr_rise_after_burst",     # mean HR change in 10s after a burst
    # --- positional priors ---
    "pos_frac",                # position in night [0,1]
    "min_from_start",          # minutes since sleep start (capped 120)
    "min_to_end",              # minutes to sleep end (capped 120)
    "is_first_20min",          # 1 if within first 20 min
    "is_last_20min",           # 1 if within last 20 min
]


def _runs_above(mask: np.ndarray):
    """Return list of run-lengths where mask is True."""
    if mask.size == 0:
        return []
    runs = []
    cur = 0
    for v in mask:
        if v:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return runs


def _safe(x, default=0.0):
    return float(x) if np.isfinite(x) else default


def _window_features(mv, hr, rr, gyro, ax, ay, az,
                     pos_frac, min_from_start, min_to_end,
                     time_since_last_move):
    f = {}
    n = len(mv)

    # baseline movement
    f["mv_mean"] = _safe(np.mean(mv))
    f["mv_std"] = _safe(np.std(mv))
    f["mv_max"] = _safe(np.max(mv)) if n else 0.0
    f["mv_p90"] = _safe(np.percentile(mv, 90)) if n else 0.0
    f["mv_median"] = _safe(np.median(mv)) if n else 0.0

    above = mv > MOVE_THRESH
    burst = mv > BURST_THRESH
    f["mv_frac_above_thr"] = _safe(np.mean(above)) if n else 0.0
    f["mv_frac_above_burst"] = _safe(np.mean(burst)) if n else 0.0

    # events = rising edges of `above`
    if n:
        edges = np.sum((above[1:].astype(int) - above[:-1].astype(int)) == 1)
        edges += 1 if above[0] else 0
    else:
        edges = 0
    f["mv_n_events"] = float(edges)
    f["mv_event_rate"] = float(edges) / (n / 60.0) if n else 0.0

    runs = _runs_above(above)
    f["mv_longest_burst"] = float(max(runs)) if runs else 0.0
    f["mv_sustained_frac"] = float(sum(r for r in runs if r >= 3)) / n if n else 0.0

    still_runs = _runs_above(~above)
    f["still_longest_streak"] = float(max(still_runs)) if still_runs else 0.0
    f["still_frac"] = _safe(np.mean(~above)) if n else 0.0
    f["time_since_last_move"] = float(min(time_since_last_move, 600.0))

    # jerk
    if n >= 2:
        jerk = np.abs(np.diff(mv))
        f["jerk_mean"] = _safe(np.mean(jerk))
        f["jerk_std"] = _safe(np.std(jerk))
        f["jerk_max"] = _safe(np.max(jerk))
    else:
        f["jerk_mean"] = f["jerk_std"] = f["jerk_max"] = 0.0

    # accel component variance
    f["acc_x_var"] = _safe(np.var(ax)) if n else 0.0
    f["acc_y_var"] = _safe(np.var(ay)) if n else 0.0
    f["acc_z_var"] = _safe(np.var(az)) if n else 0.0
    f["acc_var_sum"] = f["acc_x_var"] + f["acc_y_var"] + f["acc_z_var"]

    # gyro
    f["gyro_mean"] = _safe(np.mean(gyro)) if n else 0.0
    f["gyro_std"] = _safe(np.std(gyro)) if n else 0.0
    f["gyro_max"] = _safe(np.max(np.abs(gyro))) if n else 0.0

    # heart rate
    hr_valid = hr[hr > 30]
    if hr_valid.size:
        f["hr_mean"] = _safe(np.mean(hr_valid))
        f["hr_std"] = _safe(np.std(hr_valid))
        f["hr_min"] = _safe(np.min(hr_valid))
        f["hr_max"] = _safe(np.max(hr_valid))
        f["hr_range"] = f["hr_max"] - f["hr_min"]
    else:
        f["hr_mean"] = f["hr_std"] = f["hr_min"] = f["hr_max"] = f["hr_range"] = 0.0

    if hr_valid.size >= 2:
        f["hr_delta_mean_abs"] = _safe(np.mean(np.abs(np.diff(hr_valid))))
        xs = np.arange(hr_valid.size)
        f["hr_slope"] = _safe(np.polyfit(xs, hr_valid, 1)[0])
    else:
        f["hr_delta_mean_abs"] = 0.0
        f["hr_slope"] = 0.0

    # HRV (RR)
    rr_valid = rr[np.isfinite(rr)]
    rr_valid = rr_valid[(rr_valid > 300) & (rr_valid < 2000)]
    if rr_valid.size >= 2:
        f["rmssd"] = _safe(np.sqrt(np.mean(np.diff(rr_valid) ** 2)))
        f["rr_std"] = _safe(np.std(rr_valid))
        f["sdnn"] = f["rr_std"]
    else:
        f["rmssd"] = f["rr_std"] = f["sdnn"] = 0.0

    # movement -> HR coupling
    # Align mv and hr per-second; compute correlation between mv and HR change.
    if n >= 6 and hr_valid.size >= 6:
        hr_arr = hr.copy()
        # forward fill simple
        last = 0.0
        hr_ff = np.empty(n)
        for i in range(n):
            if hr[i] > 30:
                last = hr[i]
            hr_ff[i] = last
        dhr = np.diff(hr_ff)
        mv_pre = mv[:-1]
        if np.std(mv_pre) > 1e-9 and np.std(dhr) > 1e-9:
            f["mv_burst_to_hr_response"] = _safe(np.corrcoef(mv_pre, dhr)[0, 1])
        else:
            f["mv_burst_to_hr_response"] = 0.0
        # HR rise after a burst: for each burst index, mean HR over next ~10s
        rises = []
        burst_idx = np.where(burst)[0]
        for bi in burst_idx:
            pre = hr_ff[bi]
            post_end = min(bi + 11, n)
            post = hr_ff[bi + 1:post_end]
            if post.size:
                rises.append(np.max(post) - pre)
        f["hr_rise_after_burst"] = _safe(np.mean(rises)) if rises else 0.0
    else:
        f["mv_burst_to_hr_response"] = 0.0
        f["hr_rise_after_burst"] = 0.0

    # positional priors
    f["pos_frac"] = float(pos_frac)
    f["min_from_start"] = float(min(min_from_start, 120.0))
    f["min_to_end"] = float(min(min_to_end, 120.0))
    f["is_first_20min"] = 1.0 if min_from_start <= 20 else 0.0
    f["is_last_20min"] = 1.0 if min_to_end <= 20 else 0.0

    return np.array([f[name] for name in WINDOW_FEATURE_NAMES], dtype=np.float64)


def build_windows(df, second_gt, start_ts, end_ts, win_sec=120, step_sec=120):
    """Build per-window feature matrix for one night.

    df: per-second DataFrame already filtered to this night (cols: timestamp, hr,
        rr1_ms, acc_x/y/z, movement, gyro).
    second_gt: dict unix_second -> phase str.
    Returns X, y, meta(list of dict), feature_names.
    """
    if df.empty or not second_gt:
        return np.empty((0, len(WINDOW_FEATURE_NAMES))), np.empty(0, int), [], WINDOW_FEATURE_NAMES

    df = df.sort_values("timestamp")
    ts = df["timestamp"].to_numpy()
    mv_all = df["movement"].to_numpy()
    hr_all = df["hr"].to_numpy(dtype=float)
    rr_all = df["rr1_ms"].to_numpy(dtype=float)
    gyro_all = df["gyro"].to_numpy(dtype=float)
    ax_all = df["acc_x"].to_numpy(dtype=float)
    ay_all = df["acc_y"].to_numpy(dtype=float)
    az_all = df["acc_z"].to_numpy(dtype=float)

    total = max(end_ts - start_ts, 1)
    X, y, meta = [], [], []

    # Precompute "last move time" across whole night for time_since_last_move.
    move_times = ts[mv_all > MOVE_THRESH]

    w0 = start_ts
    while w0 < end_ts:
        w1 = w0 + win_sec
        m = (ts >= w0) & (ts < w1)
        if m.sum() >= 5:  # need a handful of samples
            # label = majority second_gt over window seconds
            labels = [second_gt.get(int(s)) for s in range(w0, w1)]
            labels = [l for l in labels if l]
            if labels:
                vals, counts = np.unique(labels, return_counts=True)
                phase = vals[np.argmax(counts)]
                lab = PHASE_TO_INT.get(phase, -1)
            else:
                lab = -1

            center = (w0 + w1) / 2.0
            pos_frac = (center - start_ts) / total
            min_from_start = (center - start_ts) / 60.0
            min_to_end = (end_ts - center) / 60.0

            prev_moves = move_times[move_times < w0]
            tslm = (w0 - prev_moves[-1]) if prev_moves.size else 600.0

            feats = _window_features(
                mv_all[m], hr_all[m], rr_all[m], gyro_all[m],
                ax_all[m], ay_all[m], az_all[m],
                pos_frac, min_from_start, min_to_end, tslm,
            )
            X.append(feats)
            y.append(lab)
            meta.append({"start": int(w0), "pos_frac": pos_frac})
        w0 += step_sec

    if not X:
        return np.empty((0, len(WINDOW_FEATURE_NAMES))), np.empty(0, int), [], WINDOW_FEATURE_NAMES
    return np.vstack(X), np.array(y, int), meta, WINDOW_FEATURE_NAMES
