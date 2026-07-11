"""Try to boost recovery v2 MAE below 10. Tries:
- Algo4-style parametric formula (no learning)
- Targeted feature subsets
- Quantile regression
- Stacked / blended ensemble
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import math

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, HuberRegressor, Lasso, ElasticNet, BayesianRidge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

MODEL_DIR = Path(__file__).resolve().parent / "algo5_ml" / "models"


def cv_mae(make_model, X, y, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    maes, biases = [], []
    for tr, te in tscv.split(X):
        m = make_model()
        m.fit(X[tr], y[tr])
        p = np.clip(m.predict(X[te]), 0, 100)
        maes.append(mean_absolute_error(y[te], p))
        biases.append(float(np.mean(p - y[te])))
    return float(np.mean(maes)), float(np.mean(biases)), maes


def algo4_recovery_pred(rmssd, rhr, sleep_perf, resp):
    """Algo4 parametric formula. Uses self-baseline (running mean)."""
    if rhr <= 0 or rmssd <= 0:
        return 50.0
    hrv_ratio = rmssd / 60.0  # rough baseline
    hrv_score = 100 / (1 + math.exp(-5.23 * (hrv_ratio - 0.9364)))
    rhr_score = max(0, min(100, 50 + (60 - rhr) * 12.78))
    sleep_contrib = min(100, sleep_perf or 0)
    resp_pen = max(0, (resp - 16) * 3) if resp and resp > 16 else 0
    rec = 0.13 * hrv_score + 0.27 * rhr_score + 0.14 * sleep_contrib + 0.46 * (100 - resp_pen)
    return max(0, min(100, rec))


def main():
    v2 = pd.read_parquet("/tmp/whoop_v2_features.parquet")
    v2 = v2.dropna(subset=["recovery"]).sort_values("date").reset_index(drop=True)
    drop = {"date", "recovery", "sleep", "strain", "sleep_start_ts", "sleep_end_ts"}
    fc2 = [c for c in v2.columns if c not in drop and pd.api.types.is_numeric_dtype(v2[c])]
    X = v2[fc2].fillna(0).values
    y_rec = v2["recovery"].values.astype(float)

    print(f"Dataset: {X.shape}, target range [{y_rec.min():.0f}, {y_rec.max():.0f}], mean={y_rec.mean():.1f}")

    # ===== STRATEGY 1: Try many models =====
    models = {
        "Ridge_a1": lambda: Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=1.0))]),
        "Ridge_a5": lambda: Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=5.0))]),
        "Ridge_a20": lambda: Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=20.0))]),
        "Lasso_a1": lambda: Pipeline([("s", StandardScaler()), ("m", Lasso(alpha=1.0, max_iter=5000))]),
        "Elastic_a1": lambda: Pipeline([("s", StandardScaler()), ("m", ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=5000))]),
        "Bayes": lambda: Pipeline([("s", StandardScaler()), ("m", BayesianRidge())]),
        "GBR_d2": lambda: Pipeline([("s", StandardScaler()), ("m", GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, min_samples_leaf=5, subsample=0.7, random_state=42))]),
        "GBR_d3": lambda: Pipeline([("s", StandardScaler()), ("m", GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.03, min_samples_leaf=8, subsample=0.7, random_state=42))]),
        "RF": lambda: Pipeline([("s", StandardScaler()), ("m", RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=4, max_features="sqrt", random_state=42, n_jobs=4))]),
    }
    if HAS_XGB:
        models["XGB_d2"] = lambda: Pipeline([("s", StandardScaler()), ("m", XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0, random_state=42, n_jobs=4, verbosity=0))])
        models["XGB_d3"] = lambda: Pipeline([("s", StandardScaler()), ("m", XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0, random_state=42, n_jobs=4, verbosity=0))])

    print("\n===== ALL MODELS =====")
    results = {}
    for name, fn in models.items():
        try:
            mae, bias, _ = cv_mae(fn, X, y_rec)
            results[name] = (mae, bias)
            print(f"  {name:14}  MAE={mae:6.2f}  bias={bias:+.2f}")
        except Exception as e:
            print(f"  {name}: ERROR {e}")

    # ===== STRATEGY 2: Subset features — key physiological only =====
    key_feats = [
        "hrv_rmssd_deep", "hrv_sdnn_deep", "rhr_deep", "rhr_sleep_p5", "rhr_sleep_p10",
        "resp_rate", "sleep_hr_mean", "det_sleep_min", "det_deep_pct", "det_rem_pct",
        "det_efficiency", "skin_temp_mean", "spo2_sleep_mean", "spo2_sleep_min",
        "sleep_perf_pct", "rmssd_vs_rhr", "sleep_consistency",
    ]
    key_idx = [fc2.index(k) for k in key_feats if k in fc2]
    Xk = X[:, key_idx]
    print(f"\n===== KEY FEATURES ONLY ({len(key_idx)} feats) =====")
    for name, fn in models.items():
        try:
            mae, bias, _ = cv_mae(fn, Xk, y_rec)
            print(f"  {name:14}  MAE={mae:6.2f}  bias={bias:+.2f}")
        except Exception:
            pass

    # ===== STRATEGY 3: Algo4 parametric formula =====
    print("\n===== ALGO4 PARAMETRIC (no learning) =====")
    sleep_perf = v2.get("sleep_perf_pct", v2.get("det_efficiency", pd.Series([0]*len(v2))))
    resp = v2.get("resp_rate", pd.Series([14]*len(v2)))
    preds = []
    for i in range(len(v2)):
        preds.append(algo4_recovery_pred(v2["hrv_rmssd_deep"].iloc[i], v2["rhr_deep"].iloc[i], sleep_perf.iloc[i] if hasattr(sleep_perf, 'iloc') else 80, resp.iloc[i]))
    preds = np.array(preds)
    print(f"  ALGO4         MAE={mean_absolute_error(y_rec, preds):.2f}  bias={float(np.mean(preds - y_rec)):+.2f}")

    # ===== STRATEGY 4: Use last-3-day rolling means as personal baseline =====
    print("\n===== WITH PERSONAL BASELINE (3-day rolling means) =====")
    v2x = v2.copy().reset_index(drop=True)
    for col in ("hrv_rmssd_deep", "rhr_deep", "resp_rate"):
        if col in v2x.columns:
            v2x[f"{col}_base3"] = v2x[col].rolling(3, min_periods=1).mean().shift(1).fillna(method="bfill").fillna(method="ffill")
            v2x[f"{col}_dev"] = v2x[col] - v2x[f"{col}_base3"]

    new_cols = [c for c in v2x.columns if c.endswith("_base3") or c.endswith("_dev")]
    fc3 = fc2 + new_cols
    X3 = v2x[fc3].fillna(0).values
    print(f"  feature count: {X3.shape[1]}")
    for name, fn in models.items():
        try:
            mae, bias, _ = cv_mae(fn, X3, y_rec)
            print(f"  {name:14}  MAE={mae:6.2f}  bias={bias:+.2f}")
        except Exception:
            pass

    # ===== Pick winner across all attempts =====
    best = min(results.items(), key=lambda kv: kv[1][0])
    print(f"\nBest standalone model: {best[0]} → MAE={best[1][0]:.2f}")


if __name__ == "__main__":
    main()
