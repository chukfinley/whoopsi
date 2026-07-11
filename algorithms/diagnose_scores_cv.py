"""Time-series CV diagnostic: refit current GradientBoosting on each fold and
measure holdout MAE — this exposes any overfit-on-training-set illusion.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from algo5_ml.engine import MLScoringEngine
from algo5_ml.features import extract_deep_dive_metrics
from common.preprocessing import compute_daily_features, compute_sleep_features
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit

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


def build_dataset(sensor, gt, max_hr=200):
    feats = []
    targets = {"recovery": [], "sleep": [], "strain": []}
    dates = []
    for _, row in gt.iterrows():
        try:
            day = pd.Timestamp(row["date"]).date()
        except Exception:
            continue
        day_data = sensor[sensor["date"] == day]
        if day_data.empty:
            continue
        daily = compute_daily_features(sensor, day, max_hr=max_hr)
        sleep = compute_sleep_features(sensor, day)
        f = {**daily, **sleep}
        f.pop("date", None)
        rec = row.get("recovery_score")
        slp = row.get("sleep_score")
        strn = row.get("strain_score")
        if pd.isna(rec) or pd.isna(slp) or pd.isna(strn):
            continue
        feats.append(f)
        targets["recovery"].append(float(rec))
        targets["sleep"].append(float(slp))
        targets["strain"].append(float(strn))
        dates.append(row["date"])

    df = pd.DataFrame(feats)
    nc = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df[nc].fillna(0)
    return df.values, targets, dates, nc


def main():
    print("Loading…")
    sensor = pd.read_parquet(PARQUET)
    sensor["datetime_local"] = pd.to_datetime(sensor["datetime_local"])
    gt = load_gt()
    sensor_days = set(str(d) for d in sensor["date"].unique())
    gt = gt[gt["date"].isin(sensor_days)].copy().reset_index(drop=True)
    gt = gt.sort_values("date").reset_index(drop=True)

    print("Building features…")
    X, targets, dates, names = build_dataset(sensor, gt)
    print(f"  {X.shape[0]} samples, {X.shape[1]} features")

    print("\n========== 5-FOLD TIME-SERIES CV (current GradientBoosting) ==========")
    tscv = TimeSeriesSplit(n_splits=5)
    for tgt in ("recovery", "sleep", "strain"):
        y = np.array(targets[tgt])
        fold_mae = []
        fold_bias = []
        fold_n = []
        for fi, (tr, te) in enumerate(tscv.split(X)):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model", GradientBoostingRegressor(
                    n_estimators=100,
                    max_depth=3,
                    learning_rate=0.1,
                    min_samples_leaf=2,
                    random_state=42,
                )),
            ])
            pipe.fit(X[tr], y[tr])
            yhat = pipe.predict(X[te])
            err = yhat - y[te]
            mae = float(np.mean(np.abs(err)))
            bias = float(np.mean(err))
            fold_mae.append(mae)
            fold_bias.append(bias)
            fold_n.append(len(te))
        print(f"\n{tgt:8} folds: MAE={[f'{m:.2f}' for m in fold_mae]}  mean={np.mean(fold_mae):.2f}")
        print(f"         bias={[f'{b:+.2f}' for b in fold_bias]}  mean={np.mean(fold_bias):+.2f}")
        print(f"         n   ={fold_n}")


if __name__ == "__main__":
    main()
