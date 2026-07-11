"""Diagnose which deep_dive nights with ground truth are rejected by
build_training_data's per-night gates, and why.

Gates (in order):
  G1: second_gt is None or len(second_gt) < 600   (GT coverage)
  G2: (start_ts,end_ts) already seen               (dedup)
  G3: len(sleep_df) < 30                            (sensor rows in window)
  G4: n_windows_this_night < 50                     (kept windows)

We additionally compute sensor coverage of the sleep window (fraction of
WINDOW_SEC bins that actually contain >=min_samples sensor rows) so we can
decide a looser threshold.
"""
import sys, json, time
from pathlib import Path
import numpy as np
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from data.db_loader import load_from_db
from algo5_ml.features import (
    extract_window_features, _parse_deep_dive_sleep_bounds, _parse_deep_dive_stress,
    _find_deep_dive_file, FEATURE_NAMES, PHASE_TO_INT, WINDOW_SEC, STRIDE_SEC,
)
from common.preprocessing import compute_rhr

HERE = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    df = load_from_db()
    print(f"loaded rows={len(df)} [{time.time()-t0:.0f}s]", flush=True)

    # ALL deep_dive dates that have GT (not just sensor_dates) — but build only
    # iterates sensor_dates, so to mirror it we use sensor dates. However a night
    # can be rejected because its sensor date string differs from GT date. We use
    # the same sensor_dates iteration build_training_data uses.
    sensor_dates = sorted(set(str(d) for d in df["date"].unique()
                              if hasattr(d, "year") and d.year >= 2025))
    print(f"sensor_dates={len(sensor_dates)}", flush=True)

    seen = set()
    rows = []
    for ds in sensor_dates:
        rec = {"date": ds}
        second_gt, start_ts, end_ts = _parse_deep_dive_sleep_bounds(ds)
        if second_gt is None:
            rec["reject"] = "G1_no_gt"; rows.append(rec); continue
        rec["gt_secs"] = len(second_gt)
        if len(second_gt) < 600:
            rec["reject"] = "G1_short_gt"; rows.append(rec); continue
        if (start_ts, end_ts) in seen:
            rec["reject"] = "G2_dup"; rows.append(rec); continue
        seen.add((start_ts, end_ts))

        win_secs = end_ts - start_ts
        rec["win_hours"] = round(win_secs / 3600.0, 2)
        sl = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)]
        rec["sensor_rows"] = len(sl)
        if len(sl) < 30:
            rec["reject"] = "G3_lt30rows"; rows.append(rec); continue

        # downsample 1s->2s like build does
        ts_arr = sl["timestamp"].values
        if len(ts_arr) > 10 and float(np.median(np.diff(ts_arr[:200]))) < 1.5:
            sl = sl.iloc[::2].reset_index(drop=True)
        timestamps = sl["timestamp"].values
        mi = np.median(np.diff(timestamps[:100])) if len(timestamps) > 10 else 1.0
        min_samples = max(3, int(WINDOW_SEC / mi * 0.25))

        # count windows that would have enough samples AND a GT label
        n_total_bins = 0
        n_have_data = 0
        n_have_gt = 0
        ws = int(start_ts)
        while ws + WINDOW_SEC <= int(end_ts):
            we = ws + WINDOW_SEC
            n_total_bins += 1
            ch = sl[(sl["timestamp"] >= ws) & (sl["timestamp"] < we)]
            if len(ch) >= min_samples:
                n_have_data += 1
                gtp = [second_gt.get(s) for s in range(ws, we) if second_gt.get(s)]
                if gtp:
                    n_have_gt += 1
            ws += STRIDE_SEC
        rec["bins_total"] = n_total_bins
        rec["bins_with_data"] = n_have_data
        rec["bins_with_data_and_gt"] = n_have_gt
        rec["coverage_pct"] = round(100.0 * n_have_data / max(1, n_total_bins), 1)
        # n_windows_this_night in build ~ n_have_gt (windows that produced a label)
        if n_have_gt < 50:
            rec["reject"] = "G4_lt50win"
        else:
            rec["reject"] = "KEPT"
        rows.append(rec)

    json.dump(rows, open(HERE / "gate_diag.json", "w"), indent=2)
    # summary
    by = Counter(r["reject"] for r in rows)
    print("\n=== rejection breakdown ===")
    for k, v in by.most_common():
        print(f"  {k}: {v}")
    kept = [r for r in rows if r["reject"] == "KEPT"]
    print(f"\nKEPT nights={len(kept)}")
    print("\n--- G4_lt50win (borderline, recoverable) ---")
    for r in rows:
        if r["reject"] == "G4_lt50win":
            print(f"  {r['date']}: win={r.get('win_hours')}h rows={r.get('sensor_rows')} "
                  f"bins={r.get('bins_total')} data={r.get('bins_with_data')} "
                  f"gt={r.get('bins_with_data_and_gt')} cov={r.get('coverage_pct')}%")
    print("\n--- G3_lt30rows ---")
    for r in rows:
        if r["reject"] == "G3_lt30rows":
            print(f"  {r['date']}: win={r.get('win_hours')}h rows={r.get('sensor_rows')}")
    print("\n--- G2_dup ---")
    for r in rows:
        if r["reject"] == "G2_dup":
            print(f"  {r['date']}")
    print(f"\n[{time.time()-t0:.0f}s] saved gate_diag.json")


if __name__ == "__main__":
    main()
