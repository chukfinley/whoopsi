"""Steps module — daily step-count ESTIMATE from RAW accelerometer.

==============================  HONEST CAVEAT  ==============================
The strap accelerometer in our unified DB is logged at roughly 1 Hz (median
inter-sample delta 1 s, often 2 s with gaps). A human walking cadence is
~1.7-2.0 Hz (≈100-120 steps/min) and running is ~2.5-3 Hz. By the
Nyquist-Shannon theorem you need >2x the signal frequency to reconstruct it,
so at ~1 Hz the per-step oscillation is **under-sampled / aliased** — you
*cannot* count individual foot strikes by peak-picking. Anyone who claims a
true pedometer from this stream is fooling themselves.

On top of that, the per-sample accel in this DB is noisy: `movement`
(= |accel-magnitude − 1.0|) does NOT cleanly separate a known sleep window
from daytime (night movement is sometimes *higher* than day on the same band),
so absolute movement thresholds are unreliable and must be anchored to each
day's own baseline.

WHAT WE ACTUALLY DO (a defensible proxy, not a pedometer):
  1. Magnitude per sample = sqrt(ax²+ay²+az²); gravity detrended to
     `dyn = |mag − 1.0|` (this equals the DB `movement` column).
  2. Aggregate into fixed 60 s epochs; per epoch take a robust activity
     intensity (trimmed mean of `dyn` + within-epoch magnitude std, which
     cancels static posture/offset).
  3. Mark candidate-active epochs whose intensity clears an absolute walking
     floor AND a small multiple of the per-day REST baseline (low percentile of
     epoch intensity). Then require a SUSTAINED BOUT — ≥3 consecutive elevated
     epochs (≥3 min) — before counting them as walking. The bout filter is the
     key step: on this noisy band, isolated elevated epochs are just sensor
     noise (a single spike), whereas real walking holds elevation for minutes.
     Without it a sedentary day fabricates tens of thousands of phantom steps.
  4. Steps = Σ over active (bouted) epochs of (assumed cadence × epoch minutes),
     with walking ≈ 105 spm and running ≈ 160 spm. This is an ESTIMATE.

SECONDARY CROSS-CHECK (`steps_peakcount_alt`):
  Band-pass the per-second-resampled magnitude into the plausible gait band and
  count zero-up-crossings, *only inside epochs already classified as active*.
  At ~1 Hz this under-counts badly (aliasing) and is reported purely so the two
  numbers can be compared — it is NOT the headline estimate.

Whoop step count is NOT in our ground truth, so vs_whoop is always
{value, whoop=None, delta=None}. Confidence is hard-coded "low".
============================================================================
"""

import numpy as np
import pandas as pd

from ..contract import DayContext, cmp_block

# --- Epoching ---------------------------------------------------------------
EPOCH_S = 60.0              # one classification epoch
MIN_SAMPLES_PER_EPOCH = 8  # need enough ~1 Hz samples to trust an epoch's stats
MAX_GAP_S = 30.0           # cap a sample's time weight (coverage holes)

# --- Activity classification (anchored to each day's own rest baseline) -----
# Epoch intensity = trimmed-mean(dyn) blended with within-epoch magnitude std.
REST_PCTL = 25.0           # day rest baseline = this percentile of epoch intensity
# An epoch is a candidate-active epoch if its intensity exceeds BOTH:
#   (a) baseline * WALK_REL_FACTOR   (relative — robust to per-band offset), and
#   (b) WALK_ABS_FLOOR               (absolute — a dead-still day stays near 0).
# The band's per-sample movement is very noisy (median epoch intensity already
# ~0.35), so the absolute floor must sit ABOVE that noise floor (~0.6) and a
# bout filter (below) is required on top.
WALK_REL_FACTOR = 1.4
WALK_ABS_FLOOR = 0.60
# Running = clearly more vigorous than walking.
RUN_REL_FACTOR = 2.4
RUN_ABS_FLOOR = 0.90
# Minimum consecutive elevated epochs to count as a real walking/running bout.
MIN_BOUT_EPOCHS = 3        # ≥3 min sustained -> rejects isolated noise spikes

# --- Assumed cadences (steps per minute) — exposed + tunable ----------------
WALK_CADENCE_SPM = 105.0
RUN_CADENCE_SPM = 160.0

# --- Peak-count cross-check -------------------------------------------------
GAIT_LO_HZ = 0.6           # plausible gait fundamental band (heavily aliased @1Hz)
GAIT_HI_HZ = 2.4


def _epoch_frame(day_df: pd.DataFrame) -> pd.DataFrame | None:
    """Build a per-60 s-epoch table with activity intensity. None if no accel."""
    if day_df is None or len(day_df) == 0:
        return None
    have_acc = all(c in day_df.columns for c in ("acc_x", "acc_y", "acc_z"))
    cols = ["timestamp"]
    if have_acc:
        cols += ["acc_x", "acc_y", "acc_z"]
    if "movement" in day_df.columns:
        cols += ["movement"]
    df = day_df[[c for c in cols if c in day_df.columns]].copy()
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    if len(df) == 0:
        return None

    ts = df["timestamp"].to_numpy(dtype=float)
    if have_acc:
        ax = df["acc_x"].to_numpy(dtype=float)
        ay = df["acc_y"].to_numpy(dtype=float)
        az = df["acc_z"].to_numpy(dtype=float)
        mag = np.sqrt(ax * ax + ay * ay + az * az)
        dyn = np.abs(mag - 1.0)               # gravity-detrended (== movement)
    elif "movement" in df.columns:
        dyn = np.abs(df["movement"].to_numpy(dtype=float))
        mag = 1.0 + dyn                        # reconstruct magnitude proxy
    else:
        return None

    finite = np.isfinite(ts) & np.isfinite(dyn)
    ts, dyn, mag = ts[finite], dyn[finite], mag[finite]
    if ts.size == 0:
        return None

    ep = (ts // EPOCH_S).astype(np.int64)
    edf = pd.DataFrame({"ep": ep, "dyn": dyn, "mag": mag})
    g = edf.groupby("ep")

    def _trimmed_mean(x: np.ndarray) -> float:
        x = np.sort(np.asarray(x, dtype=float))
        n = x.size
        if n >= 5:
            k = max(1, int(0.1 * n))
            x = x[k:n - k] if n - 2 * k > 0 else x
        return float(np.mean(x)) if x.size else 0.0

    agg = g.agg(count=("dyn", "size"),
                dyn_tm=("dyn", _trimmed_mean),
                mag_std=("mag", "std")).reset_index()
    agg["mag_std"] = agg["mag_std"].fillna(0.0)
    agg = agg[agg["count"] >= MIN_SAMPLES_PER_EPOCH].copy()
    if len(agg) == 0:
        return None

    # Intensity = blend of detrended movement level and within-epoch variation.
    agg["intensity"] = 0.6 * agg["dyn_tm"] + 0.4 * agg["mag_std"]
    return agg


def _peakcount_alt(day_df: pd.DataFrame, active_eps: set) -> int:
    """Zero-up-crossing count of band-passed magnitude, only inside active
    epochs. Under-counts at ~1 Hz (aliasing) — cross-check only. Never raises."""
    try:
        if not active_eps or day_df is None or len(day_df) == 0:
            return 0
        if not all(c in day_df.columns for c in ("acc_x", "acc_y", "acc_z")):
            return 0
        df = day_df[["timestamp", "acc_x", "acc_y", "acc_z"]].dropna().sort_values("timestamp")
        ts = df["timestamp"].to_numpy(float)
        if ts.size < 4:
            return 0
        mag = np.sqrt(df["acc_x"].to_numpy(float) ** 2
                      + df["acc_y"].to_numpy(float) ** 2
                      + df["acc_z"].to_numpy(float) ** 2)
        # Resample to a uniform 1 Hz grid (forward-fill short gaps).
        t0, t1 = ts[0], ts[-1]
        if t1 <= t0:
            return 0
        grid = np.arange(t0, t1 + 1.0, 1.0)
        mag_u = np.interp(grid, ts, mag)
        ep = (grid // EPOCH_S).astype(np.int64)

        # Simple band-pass: subtract a long moving average (high-pass) then a
        # short moving average (low-pass) — crude but dependency-free.
        def _movavg(x, w):
            if w < 1:
                return x
            k = np.ones(w) / w
            return np.convolve(x, k, mode="same")

        fs = 1.0
        lo_w = max(1, int(round(fs / GAIT_HI_HZ)))   # short -> low-pass
        hi_w = max(2, int(round(fs / GAIT_LO_HZ)))   # long  -> high-pass baseline
        bp = _movavg(mag_u, lo_w) - _movavg(mag_u, hi_w)

        # Zero up-crossings = candidate step cycles, counted per active epoch.
        sign = np.sign(bp)
        sign[sign == 0] = 1
        ups = (sign[:-1] < 0) & (sign[1:] >= 0)
        idx = np.where(ups)[0]
        if idx.size == 0:
            return 0
        in_active = np.array([ep[i] in active_eps for i in idx])
        return int(np.sum(in_active))
    except Exception:
        return 0


def estimate_steps(day_df: pd.DataFrame) -> dict:
    """RAW-accel daily step ESTIMATE. Robust to missing/zero accel; never raises."""
    out = {
        "steps": 0,
        "steps_peakcount_alt": 0,
        "active_minutes": 0.0,
        "walk_minutes": 0.0,
        "run_minutes": 0.0,
        "epochs_total": 0,
        "rest_baseline": None,
    }
    agg = _epoch_frame(day_df)
    if agg is None or len(agg) == 0:
        return out

    inten = agg["intensity"].to_numpy(float)
    out["epochs_total"] = int(len(agg))

    # Per-day rest baseline (quiet stretches incl. sleep).
    baseline = float(np.percentile(inten, REST_PCTL))
    baseline = baseline if np.isfinite(baseline) else 0.0
    out["rest_baseline"] = round(baseline, 4)

    walk_thr = max(baseline * WALK_REL_FACTOR, WALK_ABS_FLOOR)
    run_thr = max(baseline * RUN_REL_FACTOR, RUN_ABS_FLOOR)

    eps = agg["ep"].to_numpy(np.int64)
    cand_active = inten >= walk_thr            # candidate elevated epochs

    # Bout filter: keep only epochs that belong to a run of >= MIN_BOUT_EPOCHS
    # CONTIGUOUS elevated epochs (contiguous = consecutive epoch indices, i.e.
    # adjacent in time with no coverage gap). Rejects isolated noise spikes.
    in_bout = np.zeros(len(inten), dtype=bool)
    i, n = 0, len(inten)
    while i < n:
        if not cand_active[i]:
            i += 1
            continue
        j = i + 1
        while j < n and cand_active[j] and (eps[j] - eps[j - 1] == 1):
            j += 1
        if (j - i) >= MIN_BOUT_EPOCHS:
            in_bout[i:j] = True
        i = j

    is_run = in_bout & (inten >= run_thr)
    is_walk = in_bout & (~is_run)

    # Each epoch's real covered minutes (sample count / nominal 1 Hz, capped at
    # the epoch length) so partially-covered epochs don't over-count duration.
    cnt = agg["count"].to_numpy(float)
    epoch_min = np.minimum(cnt, EPOCH_S) / 60.0

    walk_min = float(np.sum(epoch_min[is_walk]))
    run_min = float(np.sum(epoch_min[is_run]))
    active_min = walk_min + run_min

    steps = walk_min * WALK_CADENCE_SPM + run_min * RUN_CADENCE_SPM

    active_eps = set(eps[is_walk | is_run].tolist())
    out["steps"] = int(round(steps))
    out["steps_peakcount_alt"] = _peakcount_alt(day_df, active_eps)
    out["active_minutes"] = round(active_min, 1)
    out["walk_minutes"] = round(walk_min, 1)
    out["run_minutes"] = round(run_min, 1)
    return out


def compute(ctx: DayContext) -> dict:
    try:
        s = estimate_steps(ctx.day_df)
    except Exception as e:  # never raise out of a metric module
        return {
            "steps": None,
            "error": f"{type(e).__name__}: {e}",
            "confidence": "low",
            "vs_whoop": cmp_block(None, None),
        }

    note = ("sub-Nyquist accel at ~1 Hz (gait is ~2 Hz): individual foot strikes "
            "are aliased and cannot be counted; this is a cadence-based ESTIMATE "
            "from movement-intensity epochs, anchored to the day's own rest "
            "baseline. Per-sample movement is noisy (night ≈ day on this band), "
            "so treat as order-of-magnitude only.")

    method = (f"{int(EPOCH_S)}s epochs; intensity = 0.6·trimmed-mean(|mag-1|) + "
              f"0.4·within-epoch mag-std; epoch elevated if intensity > "
              f"max(rest_baseline·{WALK_REL_FACTOR}, {WALK_ABS_FLOOR}); "
              f"kept only inside sustained bouts of ≥{MIN_BOUT_EPOCHS} contiguous "
              f"elevated epochs; run if > max(rest_baseline·{RUN_REL_FACTOR}, "
              f"{RUN_ABS_FLOOR}); "
              f"steps = walk_min·{int(WALK_CADENCE_SPM)} + run_min·{int(RUN_CADENCE_SPM)}. "
              f"alt = zero-up-crossings of band-passed mag inside active epochs.")

    return {
        "steps": s["steps"],
        "steps_peakcount_alt": s["steps_peakcount_alt"],
        "active_minutes": s["active_minutes"],
        "walk_minutes": s["walk_minutes"],
        "run_minutes": s["run_minutes"],
        "epochs_total": s["epochs_total"],
        "rest_baseline": s["rest_baseline"],
        "cadence_assumed": {
            "walk_spm": WALK_CADENCE_SPM,
            "run_spm": RUN_CADENCE_SPM,
            "epoch_s": EPOCH_S,
            "walk_rel_factor": WALK_REL_FACTOR,
            "walk_abs_floor": WALK_ABS_FLOOR,
            "run_rel_factor": RUN_REL_FACTOR,
            "run_abs_floor": RUN_ABS_FLOOR,
            "gait_band_hz": [GAIT_LO_HZ, GAIT_HI_HZ],
        },
        "confidence": "low",
        "method": method,
        "note": note,
        # Whoop step count is NOT in our ground truth -> whoop is always None.
        "vs_whoop": cmp_block(s["steps"], None),
    }
