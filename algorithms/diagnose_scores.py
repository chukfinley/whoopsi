"""Diagnose current Recovery/Sleep/Strain score regressors.

Loads cached sensor parquet, deep-dive GT, runs current models, reports MAE,
bias, error histograms per-score.
"""
from __future__ import annotations

import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from algo5_ml.engine import MLScoringEngine
from algo5_ml.features import extract_deep_dive_metrics, _find_deep_dive_file

PARQUET = Path("/tmp/whoop_sensor_clean.parquet")
DEEP_DIVE_DIR = Path(__file__).resolve().parent.parent / "whoop_backup" / "deep_dive"


def load_gt() -> pd.DataFrame:
    rows = []
    for f in sorted(DEEP_DIVE_DIR.glob("*.json")):
        date_str = f.stem
        m = extract_deep_dive_metrics(date_str)
        if any(k in m for k in ("recovery_score", "sleep_score", "strain_score")):
            rows.append(m)
    return pd.DataFrame(rows)


def main():
    print("Loading sensor parquet…")
    sensor = pd.read_parquet(PARQUET)
    sensor["datetime_local"] = pd.to_datetime(sensor["datetime_local"])
    print(f"  {len(sensor):,} rows, {sensor['date'].nunique()} unique days")

    print("Loading ground truth…")
    gt = load_gt()
    print(f"  {len(gt)} GT day rows")
    # Match against sensor days
    sensor_days = set(str(d) for d in sensor["date"].unique())
    gt = gt[gt["date"].isin(sensor_days)].copy().reset_index(drop=True)
    print(f"  {len(gt)} GT rows with matching sensor data")

    print("Loading existing score models…")
    eng = MLScoringEngine()
    eng.load()
    print(f"  loaded: {list(eng.score_models.keys())}")
    print(f"  feature_names ({len(eng.score_feature_names)}): {eng.score_feature_names[:10]}…")

    print("\nRunning per-day predictions…")
    results = []
    for _, row in gt.iterrows():
        date_str = row["date"]
        try:
            day = pd.Timestamp(date_str).date()
        except Exception:
            continue
        try:
            rec, slp, strn = eng._predict_daily_scores(sensor, day)
        except Exception as e:
            print(f"  {date_str} failed: {e}")
            continue
        results.append({
            "date": date_str,
            "rec_pred": rec,
            "slp_pred": slp,
            "strn_pred": strn,
            "rec_gt": row.get("recovery_score"),
            "slp_gt": row.get("sleep_score"),
            "strn_gt": row.get("strain_score"),
        })

    res = pd.DataFrame(results).dropna(subset=["rec_pred"])
    print(f"  {len(res)} predictions")

    print("\n========== PER-SCORE DIAGNOSTICS ==========")
    for tgt, gt_col, pred_col in [
        ("Recovery", "rec_gt", "rec_pred"),
        ("Sleep", "slp_gt", "slp_pred"),
        ("Strain", "strn_gt", "strn_pred"),
    ]:
        sub = res.dropna(subset=[gt_col, pred_col]).copy()
        if sub.empty:
            print(f"\n{tgt}: no data")
            continue
        sub["err"] = sub[pred_col] - sub[gt_col]
        mae = sub["err"].abs().mean()
        bias = sub["err"].mean()
        med = sub["err"].median()
        std = sub["err"].std()
        p25, p75 = np.percentile(sub["err"], [25, 75])
        print(f"\n{tgt} (n={len(sub)})")
        print(f"  MAE      = {mae:.2f}")
        print(f"  Bias     = {bias:+.2f} (positive=overpredict)")
        print(f"  Median Δ = {med:+.2f}")
        print(f"  Std Δ    = {std:.2f}")
        print(f"  IQR      = [{p25:+.2f}, {p75:+.2f}]")

        # Bucketed analysis (low/mid/high GT)
        low = sub[sub[gt_col] < 40]
        mid = sub[(sub[gt_col] >= 40) & (sub[gt_col] < 70)]
        high = sub[sub[gt_col] >= 70]
        print(f"  Low GT (<40,  n={len(low)})  MAE={low['err'].abs().mean() if len(low) else float('nan'):.2f}  bias={low['err'].mean() if len(low) else float('nan'):+.2f}")
        print(f"  Mid GT (40-70, n={len(mid)})  MAE={mid['err'].abs().mean() if len(mid) else float('nan'):.2f}  bias={mid['err'].mean() if len(mid) else float('nan'):+.2f}")
        print(f"  Hi  GT (≥70,  n={len(high)})  MAE={high['err'].abs().mean() if len(high) else float('nan'):.2f}  bias={high['err'].mean() if len(high) else float('nan'):+.2f}")

    print("\n========== LAST 15 DAYS COMPARISON ==========")
    last = res.sort_values("date").tail(15)
    print(f"{'date':<12} {'Rec p/gt':<14} {'Slp p/gt':<14} {'Strn p/gt':<14}")
    for _, r in last.iterrows():
        rp = f"{r['rec_pred']:.0f}/{r['rec_gt']:.0f}" if pd.notna(r.get("rec_gt")) else "—"
        sp = f"{r['slp_pred']:.0f}/{r['slp_gt']:.0f}" if pd.notna(r.get("slp_gt")) else "—"
        tp = f"{r['strn_pred']:.1f}/{r['strn_gt']:.1f}" if pd.notna(r.get("strn_gt")) else "—"
        print(f"{r['date']:<12} {rp:<14} {sp:<14} {tp:<14}")

    res.to_csv("/tmp/baseline_predictions.csv", index=False)
    print("\nSaved /tmp/baseline_predictions.csv")


if __name__ == "__main__":
    main()
