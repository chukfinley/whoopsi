"""Train v2 daily-score regressors with detected sleep windows.

- Builds per-day v2 features (RHR/HRV from confirmed deep, detected sleep arch,
  HR-zone integrals).
- Tries 3 model classes per score: GradientBoosting, XGBoost, Ridge.
- Picks winner via 5-fold time-series CV MAE.
- Saves winning models to algo5_ml/models/score_<name>_v2.joblib.
"""
from __future__ import annotations

import sys
import os
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("OMP_NUM_THREADS", "4")

from algo5_ml.features import extract_deep_dive_metrics
from algo5_ml.features_v2 import compute_daily_features_v2, add_consistency
from algo5_ml.engine import MLScoringEngine
from algo5_ml.sleep_gate import SleepGate

from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

PARQUET = Path("/tmp/whoop_sensor_clean.parquet")
DEEP_DIVE_DIR = Path(__file__).resolve().parent.parent / "whoop_backup" / "deep_dive"
MODEL_DIR = Path(__file__).resolve().parent / "algo5_ml" / "models"
FEATURE_CACHE = Path("/tmp/whoop_v2_features.parquet")


def load_gt() -> pd.DataFrame:
    rows = []
    for f in sorted(DEEP_DIVE_DIR.glob("*.json")):
        date_str = f.stem
        m = extract_deep_dive_metrics(date_str)
        if any(k in m for k in ("recovery_score", "sleep_score", "strain_score")):
            rows.append(m)
    return pd.DataFrame(rows)


def build_features(sensor: pd.DataFrame, gt: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    if FEATURE_CACHE.exists() and not refresh:
        cached = pd.read_parquet(FEATURE_CACHE)
        print(f"  Loaded cached features: {len(cached)} rows")
        return cached

    print("  Loading SleepGate…")
    gate = SleepGate().load()

    print("  Loading phase model…")
    engine = MLScoringEngine()
    engine.load()

    print("  Computing features per day…")
    rows = []
    n_total = len(gt)
    for i, (_, row) in enumerate(gt.iterrows()):
        date_str = row["date"]
        try:
            day = pd.Timestamp(date_str).date()
        except Exception:
            continue
        day_data = sensor[sensor["date"] == day]
        if day_data.empty:
            continue
        try:
            f = compute_daily_features_v2(sensor, day, gate=gate, phase_engine=engine)
        except Exception as e:
            print(f"    {date_str}: feature error: {e}")
            continue
        f["date"] = date_str
        f["recovery"] = row.get("recovery_score")
        f["sleep"] = row.get("sleep_score")
        f["strain"] = row.get("strain_score")
        # NOTE: deliberately do NOT keep Whoop's own metrics (hrv_ms, rhr_bpm,
        # sleep_efficiency, sleep_consistency, hours_vs_needed, sleep_performance,
        # stress_pct, steps) as features — those are leakage of Whoop's internal
        # outputs and would give a trivial (unrealistic) MAE.
        rows.append(f)
        if (i + 1) % 20 == 0:
            print(f"    {i+1}/{n_total} days processed ({len(rows)} valid)")

    rows = add_consistency(rows)
    df = pd.DataFrame(rows)
    df.to_parquet(FEATURE_CACHE)
    print(f"  Saved {len(df)} feature rows → {FEATURE_CACHE}")
    return df


def evaluate_model(model_fn, X, y, dates, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_mae = []
    fold_bias = []
    all_preds = []
    all_trues = []
    for tr, te in tscv.split(X):
        m = model_fn()
        m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        fold_mae.append(mean_absolute_error(y[te], p))
        fold_bias.append(float(np.mean(p - y[te])))
        all_preds.extend(p.tolist())
        all_trues.extend(y[te].tolist())
    return {
        "fold_mae": fold_mae,
        "mean_mae": float(np.mean(fold_mae)),
        "fold_bias": fold_bias,
        "mean_bias": float(np.mean(fold_bias)),
        "all_preds": all_preds,
        "all_trues": all_trues,
    }


def main(refresh: bool = False):
    print("Loading sensor parquet…")
    sensor = pd.read_parquet(PARQUET)
    sensor["datetime_local"] = pd.to_datetime(sensor["datetime_local"])

    print("Loading GT…")
    gt = load_gt()
    sensor_days = set(str(d) for d in sensor["date"].unique())
    gt = gt[gt["date"].isin(sensor_days)].copy()
    gt = gt.sort_values("date").reset_index(drop=True)
    print(f"  {len(gt)} matched GT days")

    print("\nBuilding features…")
    feats = build_features(sensor, gt, refresh=refresh)
    feats = feats.dropna(subset=["recovery", "sleep", "strain"]).sort_values("date").reset_index(drop=True)
    print(f"  {len(feats)} fully-labelled samples")

    # Feature columns: numeric only, exclude targets + identifiers
    drop_cols = {"date", "recovery", "sleep", "strain", "sleep_start_ts", "sleep_end_ts"}
    feat_cols = [c for c in feats.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(feats[c])]
    print(f"  {len(feat_cols)} feature columns")

    X = feats[feat_cols].fillna(0).values
    dates = feats["date"].tolist()

    targets = {
        "recovery": feats["recovery"].values.astype(float),
        "sleep": feats["sleep"].values.astype(float),
        "strain": feats["strain"].values.astype(float),
    }

    def make_gbr():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("m", GradientBoostingRegressor(
                n_estimators=150, max_depth=2, learning_rate=0.05,
                min_samples_leaf=5, subsample=0.7, random_state=42,
            )),
        ])

    def make_hgbr():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("m", HistGradientBoostingRegressor(
                max_iter=200, max_depth=3, learning_rate=0.05,
                min_samples_leaf=5, l2_regularization=2.0, random_state=42,
            )),
        ])

    def make_xgb():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("m", XGBRegressor(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0,
                random_state=42, n_jobs=4, verbosity=0,
            )),
        ]) if HAS_XGB else None

    def make_ridge():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("m", Ridge(alpha=5.0, random_state=42)),
        ])

    def make_huber():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("m", HuberRegressor(alpha=0.1, max_iter=800)),
        ])

    candidates = {
        "gbr": make_gbr,
        "hgbr": make_hgbr,
        "ridge": make_ridge,
        "huber": make_huber,
    }
    if HAS_XGB:
        candidates["xgb"] = make_xgb

    print(f"\n========== 5-FOLD TIME-SERIES CV (v2 features, {len(feat_cols)} feats, {X.shape[0]} samples) ==========")
    winners = {}
    cv_summary = {}
    for tgt, y in targets.items():
        print(f"\n--- {tgt.upper()} ---")
        best_mae = float("inf")
        best_name = None
        best_results = None
        for name, fn in candidates.items():
            if fn is None:
                continue
            try:
                r = evaluate_model(fn, X, y, dates)
                print(f"  {name:6} MAE folds={[f'{m:.2f}' for m in r['fold_mae']]} mean={r['mean_mae']:.2f} bias={r['mean_bias']:+.2f}")
                if r["mean_mae"] < best_mae:
                    best_mae = r["mean_mae"]
                    best_name = name
                    best_results = r
            except Exception as e:
                print(f"  {name}: ERROR {e}")
        winners[tgt] = best_name
        cv_summary[tgt] = {"winner": best_name, "mae": best_mae, "results": {k: v for k, v in best_results.items() if k != "all_preds" and k != "all_trues"}}
        print(f"  → winner: {best_name} (MAE={best_mae:.2f})")

    # Refit winners on ALL data and save
    print("\n========== REFITTING WINNERS ON FULL DATA ==========")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for tgt, name in winners.items():
        model = candidates[name]()
        model.fit(X, targets[tgt])
        out_path = MODEL_DIR / f"score_{tgt}_v2.joblib"
        joblib.dump(model, out_path)
        print(f"  saved {tgt} ({name}) → {out_path}")

        # Importance (if tree-based)
        try:
            if name in ("gbr", "hgbr"):
                m = model.named_steps["m"]
                if hasattr(m, "feature_importances_"):
                    imp = m.feature_importances_
                    ranked = sorted(zip(feat_cols, imp), key=lambda kv: -kv[1])[:8]
                    print(f"    top features: {[(n, round(float(v), 3)) for n, v in ranked]}")
            elif name == "xgb":
                m = model.named_steps["m"]
                imp = m.feature_importances_
                ranked = sorted(zip(feat_cols, imp), key=lambda kv: -kv[1])[:8]
                print(f"    top features: {[(n, round(float(v), 3)) for n, v in ranked]}")
            elif name in ("ridge", "huber"):
                m = model.named_steps["m"]
                coefs = m.coef_
                ranked = sorted(zip(feat_cols, coefs), key=lambda kv: -abs(kv[1]))[:8]
                print(f"    top |coef|: {[(n, round(float(v), 3)) for n, v in ranked]}")
        except Exception as e:
            print(f"    importance err: {e}")

    # Save feature names so engine can match column order at inference
    joblib.dump(feat_cols, MODEL_DIR / "score_feature_names_v2.joblib")
    print(f"  saved feature_names → {MODEL_DIR / 'score_feature_names_v2.joblib'}")

    # Save CV summary
    summary_path = MODEL_DIR / "score_cv_summary_v2.json"
    json.dump({
        "winners": winners,
        "n_samples": int(X.shape[0]),
        "n_features": len(feat_cols),
        "feature_cols": feat_cols,
        "cv": {k: {"winner": v["winner"], "mae": v["mae"], "fold_mae": v["results"]["fold_mae"], "mean_bias": v["results"]["mean_bias"]} for k, v in cv_summary.items()},
    }, open(summary_path, "w"), indent=2)
    print(f"  saved CV summary → {summary_path}")

    return winners, cv_summary, feats


if __name__ == "__main__":
    refresh = "--refresh" in sys.argv
    main(refresh=refresh)
