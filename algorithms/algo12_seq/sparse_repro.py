"""Reproduce the on-device sparse-coverage bug + validate the fix.

Mirrors the *Dart* ml_features.dart window-EMISSION loop (the minSamples /
"<6 recs" / "<3 samples" gates) on real Whoop nights, and on a synthetic
clustered-sparse night that matches the device's real data (~5 recs/min but
clustered into bursts). Prints how many of the N stride-windows the OLD gating
emits vs the full span count, and (with --fixed) the NEW imputing behaviour.

This is a *windowing* reproduction: it does not recompute every feature value
(those are unchanged by the fix). It counts emitted windows + coverage, which is
exactly what trips night_builder's <50% coverage guard.

Usage:
  python3 algo12_seq/sparse_repro.py            # OLD gating
  python3 algo12_seq/sparse_repro.py --fixed    # NEW (impute sparse windows)
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from algo5_ml.features import _parse_deep_dive_sleep_bounds
from data.db_loader import load_from_db

WINDOW_SEC = 120
STRIDE_SEC = 60
FIXED = "--fixed" in sys.argv


def median(xs):
    if len(xs) == 0:
        return 0.0
    return float(np.median(xs))


def emit_windows(ts_ms, hr, start_ms, end_ms, fixed):
    """Mirror MlFeatures.build's emission loop. Return (n_emitted, n_full).

    ts_ms: sorted record timestamps in ms. hr: parallel HR array.
    OLD: skip window if chunk < minSamples OR hr_v < 3.
    NEW (fixed): emit every stride window; impute when sparse.
    """
    if len(ts_ms) < 6 or end_ms <= start_ms:
        return 0, 0
    # downsample-by-2 detection (matches Dart): if median gap < 1.5s, ::2
    order = np.argsort(ts_ms)
    ts_ms = ts_ms[order]; hr = hr[order]
    if len(ts_ms) > 10:
        diffs = np.diff(ts_ms[:min(200, len(ts_ms))]) / 1000.0
        if median(diffs) < 1.5:
            ts_ms = ts_ms[::2]; hr = hr[::2]

    start_s = start_ms // 1000
    end_s = end_ms // 1000
    ts0 = np.diff(ts_ms[:min(100, len(ts_ms))]) / 1000.0
    mi = median(ts0) if len(ts0) else 1.0
    if mi <= 0:
        mi = 1.0
    min_samples = max(3, int(WINDOW_SEC / mi * 0.25))

    ts_s = (ts_ms // 1000).astype(np.int64)
    n_full = 0
    n_emit = 0
    ws = start_s
    while ws + WINDOW_SEC <= end_s:
        n_full += 1
        we = ws + WINDOW_SEC
        mask = (ts_s >= ws) & (ts_s < we)
        chunk_hr = hr[mask]
        hr_v = chunk_hr[chunk_hr > 30]
        n_in = int(mask.sum())
        if fixed:
            # NEW: always emit. Window is "real" if it has >=3 HR samples,
            # else imputed (carry-forward / defaults).
            n_emit += 1
        else:
            # OLD gates: chunk < min_samples -> skip; hr_v < 3 -> skip
            if n_in < min_samples:
                ws += STRIDE_SEC
                continue
            if len(hr_v) < 3:
                ws += STRIDE_SEC
                continue
            n_emit += 1
        ws += STRIDE_SEC
    return n_emit, n_full


def synth_clustered_night(span_min=400, recs_per_min=5.0, cluster=True, seed=1):
    """Synthesize device-like data: ~5 recs/min, clustered into ~40s bursts
    every few minutes with long empty gaps (so most stride windows are empty)."""
    rng = np.random.default_rng(seed)
    start = 1_700_000_000
    end = start + int(span_min * 60)
    ts = []
    hr = []
    if cluster:
        # bursts: 30-50s of ~1Hz data, then 3-6 min gap
        t = start
        while t < end:
            burst = rng.integers(30, 50)
            for k in range(burst):
                ts.append(t + k)
                hr.append(55 + rng.normal(0, 3))
            gap = rng.integers(180, 360)
            t += burst + gap
    else:
        total = int(span_min * recs_per_min)
        offs = np.sort(rng.integers(0, span_min * 60, total))
        for o in offs:
            ts.append(start + int(o)); hr.append(55 + rng.normal(0, 3))
    return (np.array(ts, dtype=np.int64) * 1000,
            np.array(hr, dtype=float), start * 1000, end * 1000)


def main():
    mode = "FIXED (impute sparse windows)" if FIXED else "OLD (skip sparse windows)"
    print(f"=== sparse_repro  mode={mode} ===\n")
    df = load_from_db()
    dates = sorted(set(str(d) for d in df["date"].unique()
                       if hasattr(d, "year") and d.year >= 2025))
    nights = []
    for ds in dates:
        sg, s, e = _parse_deep_dive_sleep_bounds(ds)
        if sg is None or len(sg) < 600:
            continue
        sl = df[(df["timestamp"] >= s) & (df["timestamp"] <= e)]
        if len(sl) < 300:
            continue
        nights.append((ds, s, e, len(sl)))
    # pick the SPARSEST real night + a few dense for contrast
    nights.sort(key=lambda r: r[3] / max((r[2] - r[1]) / 60.0, 1))
    sample = [nights[0]] + nights[len(nights) // 2:len(nights) // 2 + 1] + [nights[-1]]

    print(f"{'date':14} {'recs':>7} {'rec/min':>7} {'emitted':>8} {'full':>6} {'cover%':>7}")
    print("-" * 56)
    for ds, s, e, nrec in sample:
        sl = df[(df["timestamp"] >= s) & (df["timestamp"] <= e)]
        ts_ms = sl["timestamp"].values.astype(np.int64) * 1000
        hr = sl["hr"].values.astype(float)
        ne, nf = emit_windows(ts_ms, hr, s * 1000, e * 1000, FIXED)
        rpm = nrec / max((e - s) / 60.0, 1)
        cov = 100 * ne / nf if nf else 0
        print(f"{ds:14} {nrec:7d} {rpm:7.1f} {ne:8d} {nf:6d} {cov:7.1f}")

    print("\n--- SYNTHETIC device-like clustered-sparse night (~5 rec/min, bursty) ---")
    ts_ms, hr, s_ms, e_ms = synth_clustered_night()
    nrec = len(ts_ms)
    ne, nf = emit_windows(ts_ms, hr, s_ms, e_ms, FIXED)
    rpm = nrec / max((e_ms - s_ms) / 60000.0, 1)
    cov = 100 * ne / nf if nf else 0
    print(f"{'synthetic':14} {nrec:7d} {rpm:7.1f} {ne:8d} {nf:6d} {cov:7.1f}")
    guard = "PASS (>=50%)" if cov >= 50 else "FAIL -> heuristic fallback (all-Light)"
    print(f"\nnight_builder <50% coverage guard: {guard}")


if __name__ == "__main__":
    main()
