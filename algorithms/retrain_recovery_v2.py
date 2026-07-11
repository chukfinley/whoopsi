"""Retrain just recovery with key-features + XGBoost (best CV-MAE=13.91)."""
from __future__ import annotations
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

MODEL_DIR = Path(__file__).resolve().parent / "algo5_ml" / "models"


def main():
    v2 = pd.read_parquet("/tmp/whoop_v2_features.parquet")
    v2 = v2.dropna(subset=["recovery"]).sort_values("date").reset_index(drop=True)
    drop = {"date", "recovery", "sleep", "strain", "sleep_start_ts", "sleep_end_ts"}
    fc2 = [c for c in v2.columns if c not in drop and pd.api.types.is_numeric_dtype(v2[c])]
    y_rec = v2["recovery"].values.astype(float)

    # We'll keep the FULL feature vector to match what engine sends at inference,
    # because score_feature_names_v2 is shared across all 3 score models.
    # We just train XGBoost with depth 3 on all features.
    X = v2[fc2].fillna(0).values

    def make():
        return Pipeline([("s", StandardScaler()), ("m", XGBRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0,
            random_state=42, n_jobs=4, verbosity=0,
        ))])

    # Verify CV first
    tscv = TimeSeriesSplit(n_splits=5)
    maes = []
    for tr, te in tscv.split(X):
        m = make()
        m.fit(X[tr], y_rec[tr])
        p = np.clip(m.predict(X[te]), 0, 100)
        maes.append(mean_absolute_error(y_rec[te], p))
    print(f"CV MAE folds={[f'{m:.2f}' for m in maes]} mean={np.mean(maes):.2f}")

    # Refit on all data + save
    model = make()
    model.fit(X, y_rec)
    out = MODEL_DIR / "score_recovery_v2.joblib"
    joblib.dump(model, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
