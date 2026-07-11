"""Compare v1 (old) vs v2 (new) score predictions on all matched days.

Uses time-series CV to get honest holdout MAE for both pipelines.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from algo5_ml.features import extract_deep_dive_metrics
from common.preprocessing import compute_daily_features, compute_sleep_features
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

import joblib

PARQUET = Path("/tmp/whoop_sensor_clean.parquet")
DEEP_DIVE_DIR = Path(__file__).resolve().parent.parent / "whoop_backup" / "deep_dive"
MODEL_DIR = Path(__file__).resolve().parent / "algo5_ml" / "models"


def load_gt():
    rows = []
    for f in sorted(DEEP_DIVE_DIR.glob("*.json")):
        m = extract_deep_dive_metrics(f.stem)
        if any(k in m for k in ("recovery_score", "sleep_score", "strain_score")):
            rows.append(m)
    return pd.DataFrame(rows)


def build_v1(sensor, gt):
    feats = []
    targets = {"recovery": [], "sleep": [], "strain": []}
    dates = []
    for _, row in gt.iterrows():
        try:
            day = pd.Timestamp(row["date"]).date()
        except Exception:
            continue
        if sensor[sensor["date"] == day].empty:
            continue
        daily = compute_daily_features(sensor, day)
        sleep = compute_sleep_features(sensor, day)
        f = {**daily, **sleep}
        f.pop("date", None)
        rec, slp, strn = row.get("recovery_score"), row.get("sleep_score"), row.get("strain_score")
        if any(pd.isna(x) for x in (rec, slp, strn)):
            continue
        feats.append(f)
        targets["recovery"].append(float(rec))
        targets["sleep"].append(float(slp))
        targets["strain"].append(float(strn))
        dates.append(row["date"])
    df = pd.DataFrame(feats)
    nc = df.select_dtypes(include=[np.number]).columns.tolist()
    return df[nc].fillna(0).values, targets, dates, nc


def cv_mae(make_model, X, y, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    maes = []
    for tr, te in tscv.split(X):
        m = make_model()
        m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        maes.append(mean_absolute_error(y[te], p))
    return np.mean(maes), maes


def main():
    print("Loading…")
    sensor = pd.read_parquet(PARQUET)
    sensor["datetime_local"] = pd.to_datetime(sensor["datetime_local"])
    gt = load_gt()
    sensor_days = set(str(d) for d in sensor["date"].unique())
    gt = gt[gt["date"].isin(sensor_days)].sort_values("date").reset_index(drop=True)
    print(f"  {len(gt)} matched GT days")

    print("\nBuilding v1 features…")
    X1, t1, d1, names1 = build_v1(sensor, gt)
    print(f"  v1: {X1.shape}")

    print("\nLoading v2 cached features…")
    v2 = pd.read_parquet("/tmp/whoop_v2_features.parquet")
    v2 = v2.dropna(subset=["recovery", "sleep", "strain"]).sort_values("date").reset_index(drop=True)
    print(f"  v2: {len(v2)} rows")
    drop = {"date", "recovery", "sleep", "strain", "sleep_start_ts", "sleep_end_ts"}
    fc2 = [c for c in v2.columns if c not in drop and pd.api.types.is_numeric_dtype(v2[c])]
    X2 = v2[fc2].fillna(0).values
    t2 = {"recovery": v2["recovery"].values.astype(float),
          "sleep": v2["sleep"].values.astype(float),
          "strain": v2["strain"].values.astype(float)}
    print(f"  v2 feats: {X2.shape}")

    def make_gbr():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("m", GradientBoostingRegressor(
                n_estimators=150, max_depth=2, learning_rate=0.05,
                min_samples_leaf=5, subsample=0.7, random_state=42,
            )),
        ])

    from sklearn.linear_model import Ridge, HuberRegressor

    def make_ridge():
        return Pipeline([("scaler", StandardScaler()), ("m", Ridge(alpha=5.0, random_state=42))])

    def make_huber():
        return Pipeline([("scaler", StandardScaler()), ("m", HuberRegressor(alpha=0.1, max_iter=800))])

    try:
        from xgboost import XGBRegressor
        def make_xgb():
            return Pipeline([("scaler", StandardScaler()), ("m", XGBRegressor(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0,
                random_state=42, n_jobs=4, verbosity=0,
            ))])
    except ImportError:
        make_xgb = None

    candidates = {"gbr": make_gbr, "ridge": make_ridge, "huber": make_huber}
    if make_xgb:
        candidates["xgb"] = make_xgb

    print("\n========== COMPARISON: V1 features vs V2 features (5-fold TS CV) ==========")
    print(f"{'metric':<10} {'model':<8} {'v1 MAE':>8} {'v2 MAE':>8} {'Δ':>8}")
    for tgt in ("recovery", "sleep", "strain"):
        y1 = np.array(t1[tgt])
        y2 = t2[tgt]
        for name, mk in candidates.items():
            v1_m, _ = cv_mae(mk, X1, y1)
            v2_m, _ = cv_mae(mk, X2, y2)
            delta = v2_m - v1_m
            marker = " ←" if v2_m < v1_m else ""
            print(f"{tgt:<10} {name:<8} {v1_m:>8.2f} {v2_m:>8.2f} {delta:>+8.2f}{marker}")


if __name__ == "__main__":
    main()
