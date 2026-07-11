"""Final v1 vs v2 comparison + per-day predictions on last 15 days."""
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
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import Ridge

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

PARQUET = Path("/tmp/whoop_sensor_clean.parquet")
DEEP_DIVE_DIR = Path(__file__).resolve().parent.parent / "whoop_backup" / "deep_dive"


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
    return df[nc].fillna(0).values, targets, dates


def cv_mae(make_model, X, y, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    maes = []
    for tr, te in tscv.split(X):
        m = make_model()
        m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        maes.append(mean_absolute_error(y[te], p))
    return float(np.mean(maes))


def main():
    print("Loading…")
    sensor = pd.read_parquet(PARQUET)
    sensor["datetime_local"] = pd.to_datetime(sensor["datetime_local"])
    gt = load_gt()
    sensor_days = set(str(d) for d in sensor["date"].unique())
    gt_m = gt[gt["date"].isin(sensor_days)].sort_values("date").reset_index(drop=True)

    print(f"  {len(gt_m)} matched GT days")

    # ---- V1 (legacy GBR baseline) ----
    print("\nBuilding v1 features…")
    X1, t1, d1 = build_v1(sensor, gt_m)
    print(f"  v1: {X1.shape}")

    # ---- V2 (cached) ----
    print("\nLoading v2 cached features…")
    v2 = pd.read_parquet("/tmp/whoop_v2_features.parquet")
    v2 = v2.dropna(subset=["recovery", "sleep", "strain"]).sort_values("date").reset_index(drop=True)
    drop = {"date", "recovery", "sleep", "strain", "sleep_start_ts", "sleep_end_ts"}
    fc2 = [c for c in v2.columns if c not in drop and pd.api.types.is_numeric_dtype(v2[c])]
    X2 = v2[fc2].fillna(0).values
    t2 = {"recovery": v2["recovery"].values.astype(float),
          "sleep": v2["sleep"].values.astype(float),
          "strain": v2["strain"].values.astype(float)}
    print(f"  v2: {X2.shape}, dates: {v2['date'].min()} → {v2['date'].max()}")

    def make_v1_gbr():
        return Pipeline([("scaler", StandardScaler()),
                         ("m", GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, min_samples_leaf=2, random_state=42))])

    def make_v2_gbr():
        return Pipeline([("scaler", StandardScaler()),
                         ("m", GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, min_samples_leaf=5, subsample=0.7, random_state=42))])

    def make_v2_xgb():
        return Pipeline([("scaler", StandardScaler()),
                         ("m", XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0, random_state=42, n_jobs=4, verbosity=0))])

    winners = {"recovery": make_v2_xgb, "sleep": make_v2_gbr, "strain": make_v2_gbr}

    print("\n========== 5-FOLD TIME-SERIES CV ==========")
    print(f"{'metric':<10} {'v1 (orig GBR)':<18} {'v2 (winner)':<18} {'Δ':<8}")
    table = []
    for tgt in ("recovery", "sleep", "strain"):
        y1 = np.array(t1[tgt])
        v1m = cv_mae(make_v1_gbr, X1, y1)
        v2m = cv_mae(winners[tgt], X2, t2[tgt])
        delta = v2m - v1m
        sym = "↓" if delta < 0 else "↑"
        print(f"{tgt:<10} {v1m:<18.2f} {v2m:<18.2f} {delta:+.2f}  {sym}")
        table.append((tgt, v1m, v2m, delta))

    # ---- LAST 15 DAYS COMPARISON ----
    print("\n========== LAST 15 DAYS: v1 (legacy, loaded) vs v2 (new) vs GT ==========")
    eng_v2 = MLScoringEngine()
    eng_v2.load()  # loads both

    # Disable v2 path to get v1
    class V1Only(MLScoringEngine):
        def __init__(self_, src):
            super().__init__()
            for attr in ('phase_model', 'log_trans', 'log_init', 'score_models', 'score_feature_names'):
                setattr(self_, attr, getattr(src, attr))
            self_.score_models_v2 = {}  # disable v2 fallback
            self_.score_feature_names_v2 = []
    eng_v1 = V1Only(eng_v2)

    recent = sorted(gt_m["date"].tolist())[-15:]
    print(f"{'date':<12} {'v1 R/S/T':<18} {'v2 R/S/T':<18} {'GT R/S/T':<18}")
    rows = []
    for d in recent:
        day = pd.Timestamp(d).date()
        try:
            r1, s1, t1d = eng_v1._predict_daily_scores(sensor, day)
        except Exception:
            r1, s1, t1d = None, None, None
        try:
            r2, s2, t2d = eng_v2._predict_daily_scores(sensor, day)
        except Exception:
            r2, s2, t2d = None, None, None
        gr = gt_m[gt_m["date"] == d].iloc[0]
        gt_r, gt_s, gt_t = gr["recovery_score"], gr["sleep_score"], gr.get("strain_score")

        def fmt(r, s, t):
            return f"{r:.0f}/{s:.0f}/{t:.1f}" if r is not None else "—"
        print(f"{d:<12} {fmt(r1, s1, t1d):<18} {fmt(r2, s2, t2d):<18} {fmt(gt_r, gt_s, gt_t):<18}")
        rows.append({"date": d,
                     "v1_rec": r1, "v1_slp": s1, "v1_strn": t1d,
                     "v2_rec": r2, "v2_slp": s2, "v2_strn": t2d,
                     "gt_rec": gt_r, "gt_slp": gt_s, "gt_strn": gt_t})

    df = pd.DataFrame(rows)
    for col, label in [("rec", "Recovery"), ("slp", "Sleep"), ("strn", "Strain")]:
        v1m = (df[f"v1_{col}"] - df[f"gt_{col}"]).abs().mean()
        v2m = (df[f"v2_{col}"] - df[f"gt_{col}"]).abs().mean()
        print(f"  Last-15 {label}: v1 MAE={v1m:.2f}  v2 MAE={v2m:.2f}")

    df.to_csv("/tmp/last15_compare.csv", index=False)
    print("Saved /tmp/last15_compare.csv")


if __name__ == "__main__":
    main()
