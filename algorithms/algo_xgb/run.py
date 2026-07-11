"""algo_xgb — sanity-check ML model: raw sensor features -> Whoop daily scores.

Trains XGBoost (and a small MLP for comparison) per target:
  - recovery_score  (0..100)
  - sleep_score     (0..100)
  - day_strain      (0..21)

Goals:
  1) Tell us whether the data is deterministic enough for an ML model
     to recover Whoop's published score from raw inputs.
  2) Surface feature-importance: which raw inputs Whoop's algorithm
     actually relies on.

This is intentionally a broad, fast experiment — no fancy time-series
cross validation. 5-fold CV (shuffled) per target, KFold seed=42.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import sys
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

import joblib
import xgboost as xgb

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]
ALGO_DIR = Path(__file__).resolve().parent
SENSOR_DB = ROOT / "algorithms" / "data" / "raw" / "whoop_unified.db"
DEEP_DIVE_DIR = ROOT / "whoop_backup" / "deep_dive"
MODELS_DIR = ALGO_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Import preprocessing helpers from common
sys.path.insert(0, str(ROOT / "algorithms"))
from common.preprocessing import (  # noqa: E402
    compute_rhr,
    compute_hrv_rmssd,
    compute_hrv_sdnn,
    compute_pnn50,
    compute_lf_hf_ratio,
    compute_respiratory_rate,
)


# =============================================================================
# Deep-dive parsing (Whoop ground truth scores + reported sub-metrics)
# =============================================================================

def _find_tile(node, tile_id):
    if isinstance(node, dict):
        if node.get("id") == tile_id:
            return node
        for v in node.values():
            r = _find_tile(v, tile_id)
            if r is not None:
                return r
    elif isinstance(node, list):
        for v in node:
            r = _find_tile(v, tile_id)
            if r is not None:
                return r
    return None


def _safe_num(s, default=np.nan):
    if s is None:
        return default
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).strip().replace(",", "").rstrip("%")
    try:
        return float(s)
    except ValueError:
        return default


def _hms_to_min(s):
    if s is None:
        return np.nan
    m = re.match(r"^(\d+):(\d+)(?::(\d+))?$", str(s).strip())
    if not m:
        return np.nan
    h = int(m.group(1))
    mn = int(m.group(2))
    sec = int(m.group(3)) if m.group(3) else 0
    return h * 60 + mn + sec / 60.0


def parse_deep_dive(path: Path) -> dict | None:
    """Pull scores + Whoop-reported metrics from a deep-dive JSON.

    Returns None if the file has no data (score is "--").
    """
    try:
        with open(path) as fh:
            d = json.load(fh)
    except Exception:
        return None

    out = {"date": path.stem}

    # Scores
    sleep_gauge = _find_tile(d.get("sleep", {}), "SLEEP_SCORE_GAUGE")
    rec_gauge = _find_tile(d.get("recovery", {}), "RECOVERY_SCORE_GAUGE")
    strain_gauge = _find_tile(d.get("strain", {}), "STRAIN_SCORE_GAUGE")

    out["sleep_score"] = _safe_num(sleep_gauge.get("score_display") if sleep_gauge else None)
    out["recovery_score"] = _safe_num(rec_gauge.get("score_display") if rec_gauge else None)
    out["day_strain"] = _safe_num(strain_gauge.get("score_display") if strain_gauge else None)

    # Recovery contributors -> reported HRV / RHR / resp_rate
    rec_tile = _find_tile(d.get("recovery", {}), "RECOVERY_CONTRIBUTORS_TILE")
    if rec_tile:
        for m in rec_tile.get("metrics", []) or []:
            mid = m.get("id", "")
            val = _safe_num(m.get("status"))
            if mid == "CONTRIBUTORS_TILE_HRV":
                out["whoop_hrv"] = val
            elif mid == "CONTRIBUTORS_TILE_RHR":
                out["whoop_rhr"] = val
            elif mid == "CONTRIBUTORS_TILE_RESPIRATORY_RATE":
                out["whoop_resp_rate"] = val
            elif mid == "CONTRIBUTORS_TILE_SLEEP_PERFORMANCE":
                out["whoop_sleep_pct"] = val  # often = sleep_score
    # Sleep contributors -> sleep efficiency, hours-vs-needed pct, consistency, stress
    sl_tile = _find_tile(d.get("sleep", {}), "SLEEP_CONTRIBUTORS_TILE")
    if sl_tile:
        for m in sl_tile.get("metrics", []) or []:
            mid = m.get("id", "")
            val = _safe_num(m.get("status"))
            if mid == "CONTRIBUTORS_TILE_HOURS_V_NEEDED":
                out["whoop_hours_vs_needed_pct"] = val
            elif mid == "CONTRIBUTORS_TILE_SLEEP_CONSISTENCY":
                out["whoop_sleep_consistency"] = val
            elif mid == "CONTRIBUTORS_TILE_IN_SLEEP_EFFICIENCY":
                out["whoop_sleep_efficiency"] = val
            elif mid == "CONTRIBUTORS_TILE_HIGH_STRESS_SLEEP_DURATION":
                out["whoop_high_stress_pct"] = val
    # Strain contributors -> minutes in zones (status is HH:MM), steps
    st_tile = _find_tile(d.get("strain", {}), "STRAIN_CONTRIBUTORS_TILE")
    if st_tile:
        for m in st_tile.get("metrics", []) or []:
            mid = m.get("id", "")
            status = m.get("status")
            if mid == "CONTRIBUTORS_TILE_HR_ZONES_1_3":
                out["whoop_zones_1_3_min"] = _hms_to_min(status)
            elif mid == "CONTRIBUTORS_TILE_HR_ZONES_4_5":
                out["whoop_zones_4_5_min"] = _hms_to_min(status)
            elif mid == "CONTRIBUTORS_TILE_STRENGTH_TRAINING_TIME":
                out["whoop_strength_min"] = _hms_to_min(status)
            elif mid == "CONTRIBUTORS_TILE_STEPS":
                out["whoop_steps"] = _safe_num(status)

    return out


def load_all_deep_dive() -> pd.DataFrame:
    rows = []
    for f in sorted(DEEP_DIVE_DIR.glob("*.json")):
        rec = parse_deep_dive(f)
        if rec is None:
            continue
        # Drop days with all-missing scores
        if (
            np.isnan(rec.get("sleep_score", np.nan))
            and np.isnan(rec.get("recovery_score", np.nan))
            and np.isnan(rec.get("day_strain", np.nan))
        ):
            continue
        rows.append(rec)
    df = pd.DataFrame(rows)
    return df


# =============================================================================
# Sensor DB load + per-day feature engineering
# =============================================================================

BERLIN = timedelta(hours=1)


def load_sensor_df(min_ts: int, max_ts: int) -> pd.DataFrame:
    """Load raw sensor records from unified DB."""
    if not SENSOR_DB.exists():
        raise FileNotFoundError(SENSOR_DB)
    conn = sqlite3.connect(str(SENSOR_DB))
    q = """
        SELECT timestamp, heartRate, rrCount, rr1Ms, rr2Ms, rr3Ms,
               accelX, accelY, accelZ, gyro, spo2Percent, byte66, skin_temp
        FROM sensor_records
        WHERE timestamp BETWEEN ? AND ?
          AND heartRate > 30
        ORDER BY timestamp
    """
    df = pd.read_sql(q, conn, params=(min_ts, max_ts))
    conn.close()
    df["dt_local"] = pd.to_datetime(df["timestamp"], unit="s", utc=True) + BERLIN
    df["date"] = df["dt_local"].dt.date
    df = df.rename(columns={
        "heartRate": "hr",
        "rr1Ms": "rr1_ms",
        "rr2Ms": "rr2_ms",
        "spo2Percent": "spo2",
        "accelX": "acc_x",
        "accelY": "acc_y",
        "accelZ": "acc_z",
    })
    # Sanitize accel/gyro: BLE float-overflow garbage shows up as 1e36+. Replace with NaN.
    for col in ("acc_x", "acc_y", "acc_z", "gyro"):
        bad = ~np.isfinite(df[col]) | (df[col].abs() > 20)
        df.loc[bad, col] = np.nan
    # Movement = |‖a‖ - 1|; NaN-safe (fall back to 0 only when all-NaN)
    a = np.sqrt(df["acc_x"].fillna(0) ** 2 + df["acc_y"].fillna(0) ** 2 + df["acc_z"].fillna(0) ** 2)
    mv = np.abs(a - 1.0)
    has_accel = df[["acc_x", "acc_y", "acc_z"]].notna().any(axis=1)
    mv = mv.where(has_accel, np.nan)
    df["movement"] = mv
    # skin_temp fallback from byte66 (raw is /100 °C)
    bad = df["skin_temp"].fillna(0) <= 25
    if bad.any():
        df.loc[bad, "skin_temp"] = np.where(
            df.loc[bad, "byte66"].fillna(0).between(2500, 4200),
            df.loc[bad, "byte66"] / 100.0,
            np.nan,
        )
    return df


def _safe_pct(v, lo, hi):
    if not np.isfinite(v):
        return np.nan
    return float(np.clip(v, lo, hi))


def extract_day_features(day_df: pd.DataFrame, sleep_df: pd.DataFrame) -> dict:
    """Compute a broad feature set for one day.

    day_df: all sensor records for the calendar day (~24h).
    sleep_df: subset 20:00 prev-day .. 12:00 this-day (best-effort sleep window).
    """
    f = {}

    # ----- Day-level HR stats -----
    hr = day_df["hr"].values
    valid_hr = hr[hr > 30]
    f["n_samples"] = float(len(day_df))
    f["coverage_frac"] = float(len(day_df) / 86400.0)
    f["n_valid_hr"] = float(len(valid_hr))
    if len(valid_hr) > 5:
        f["hr_mean"] = float(np.mean(valid_hr))
        f["hr_std"] = float(np.std(valid_hr))
        f["hr_min"] = float(np.min(valid_hr))
        f["hr_max"] = float(np.max(valid_hr))
        f["hr_p5"] = float(np.percentile(valid_hr, 5))
        f["hr_p25"] = float(np.percentile(valid_hr, 25))
        f["hr_p50"] = float(np.percentile(valid_hr, 50))
        f["hr_p75"] = float(np.percentile(valid_hr, 75))
        f["hr_p95"] = float(np.percentile(valid_hr, 95))
        # Time in HR zones (Whoop's zones for this user)
        zones = [(0, 108), (109, 135), (136, 149), (150, 162), (163, 176), (177, 250)]
        for zi, (lo, hi) in enumerate(zones):
            mins = float(np.sum((valid_hr >= lo) & (valid_hr <= hi)) / 60.0)
            f[f"zone{zi}_min"] = mins
        # Above-RHR proxy
        rhr_proxy = float(np.percentile(valid_hr, 5))
        f["hr_above_rhr_mean"] = float(np.mean(valid_hr) - rhr_proxy)
        f["hr_above_rhr_p95"] = float(np.percentile(valid_hr, 95) - rhr_proxy)
        # Total "load" (Whoop-style strain proxy)
        zone_w = [0, 1.0, 3.0, 7.0, 15.0, 35.0]
        load = sum(f[f"zone{i}_min"] * zone_w[i] for i in range(6))
        f["zone_load"] = load

    # ----- Movement / accelerometer -----
    mv = day_df["movement"].dropna().values
    if len(mv) > 0:
        f["mv_mean"] = float(np.mean(mv))
        f["mv_std"] = float(np.std(mv))
        f["mv_p90"] = float(np.percentile(mv, 90))
        f["mv_p95"] = float(np.percentile(mv, 95))
        f["mv_max"] = float(np.max(mv))
        f["mv_active_frac"] = float(np.mean(mv > 0.5))
    ax = day_df["acc_x"].dropna().values
    ay = day_df["acc_y"].dropna().values
    az = day_df["acc_z"].dropna().values
    if len(ax):
        f["acc_x_std"] = float(np.std(ax))
    if len(ay):
        f["acc_y_std"] = float(np.std(ay))
    if len(az):
        f["acc_z_std"] = float(np.std(az))
    g = day_df["gyro"].dropna().values
    if len(g):
        f["gyro_mean"] = float(np.mean(np.abs(g)))
        f["gyro_std"] = float(np.std(g))

    # ----- SpO2 -----
    spo2 = day_df["spo2"].dropna()
    spo2 = spo2[(spo2 >= 70) & (spo2 <= 100)]
    if len(spo2) > 5:
        f["spo2_mean"] = float(np.mean(spo2))
        f["spo2_min"] = float(np.min(spo2))
        f["spo2_p5"] = float(np.percentile(spo2, 5))
    else:
        f["spo2_mean"] = np.nan
        f["spo2_min"] = np.nan
        f["spo2_p5"] = np.nan

    # ----- Skin temp -----
    st = day_df["skin_temp"].dropna()
    st = st[(st >= 25) & (st <= 42)]
    if len(st) > 5:
        f["skin_temp_mean"] = float(np.mean(st))
        f["skin_temp_min"] = float(np.min(st))
        f["skin_temp_max"] = float(np.max(st))
        f["skin_temp_std"] = float(np.std(st))

    # ----- HRV / RR (24h) -----
    f["hrv_rmssd_day"] = compute_hrv_rmssd(day_df, method="all")
    f["hrv_sdnn_day"] = compute_hrv_sdnn(day_df)
    f["pnn50_day"] = compute_pnn50(day_df)

    # ----- Sleep window features -----
    if sleep_df is not None and len(sleep_df) > 60:
        s_hr = sleep_df["hr"].values
        s_hr = s_hr[s_hr > 30]
        f["sleep_n_samples"] = float(len(sleep_df))
        f["sleep_duration_h"] = float(len(sleep_df) / 3600.0)  # rough — depends on capture rate
        if len(s_hr) > 30:
            f["sleep_hr_mean"] = float(np.mean(s_hr))
            f["sleep_hr_min"] = float(np.min(s_hr))
            f["sleep_hr_p5"] = float(np.percentile(s_hr, 5))
            f["sleep_hr_p25"] = float(np.percentile(s_hr, 25))
            f["sleep_hr_p50"] = float(np.percentile(s_hr, 50))
            f["sleep_hr_std"] = float(np.std(s_hr))
        # SWS-style RHR / HRV / resp rate (Whoop-style)
        f["sleep_rhr"] = compute_rhr(sleep_df)
        f["sleep_hrv_rmssd"] = compute_hrv_rmssd(sleep_df, method="sws")
        f["sleep_hrv_sdnn"] = compute_hrv_sdnn(sleep_df)
        f["sleep_pnn50"] = compute_pnn50(sleep_df)
        try:
            f["sleep_lf_hf"] = compute_lf_hf_ratio(sleep_df)
        except Exception:
            f["sleep_lf_hf"] = np.nan
        try:
            f["sleep_resp_rate"] = compute_respiratory_rate(sleep_df)
        except Exception:
            f["sleep_resp_rate"] = np.nan
        # Movement during sleep -> efficiency proxy
        s_mv = sleep_df["movement"].dropna().values
        if len(s_mv):
            f["sleep_mv_mean"] = float(np.mean(s_mv))
            f["sleep_mv_std"] = float(np.std(s_mv))
            f["sleep_mv_p90"] = float(np.percentile(s_mv, 90))
            # "Awake fraction" proxy: fraction of seconds with movement > 0.5
            f["sleep_awake_frac"] = float(np.mean(s_mv > 0.5))
            f["sleep_eff_proxy"] = 1.0 - f["sleep_awake_frac"]
        # SpO2 during sleep
        s_spo2 = sleep_df["spo2"].dropna()
        s_spo2 = s_spo2[(s_spo2 >= 70) & (s_spo2 <= 100)]
        if len(s_spo2) > 5:
            f["sleep_spo2_mean"] = float(np.mean(s_spo2))
            f["sleep_spo2_min"] = float(np.min(s_spo2))
        # Skin temp during sleep
        s_st = sleep_df["skin_temp"].dropna()
        s_st = s_st[(s_st >= 25) & (s_st <= 42)]
        if len(s_st) > 5:
            f["sleep_skin_temp_mean"] = float(np.mean(s_st))
            f["sleep_skin_temp_min"] = float(np.min(s_st))

    return f


def build_dataset(min_records_per_day: int = 8000) -> pd.DataFrame:
    """Join sensor features + Whoop scores per day. Returns a DataFrame indexed by date."""
    print("[*] Loading deep-dive ground truth ...")
    gt = load_all_deep_dive()
    print(f"    {len(gt)} deep-dive records (with at least one non-NaN score)")
    # Keep only days with at least one valid score
    gt = gt.dropna(subset=["recovery_score", "sleep_score", "day_strain"], how="all")
    print(f"    {len(gt)} after dropping all-missing rows")

    if gt.empty:
        return pd.DataFrame()

    gt["date"] = pd.to_datetime(gt["date"]).dt.date

    # Pull a wide sensor window covering all GT dates
    min_date = min(gt["date"])
    max_date = max(gt["date"])
    # Pad +/- 2 days to capture sleep windows
    min_dt = datetime.combine(min_date, datetime.min.time(), tzinfo=timezone.utc) - timedelta(days=2)
    max_dt = datetime.combine(max_date, datetime.max.time(), tzinfo=timezone.utc) + timedelta(days=2)
    min_ts = int(min_dt.timestamp())
    max_ts = int(max_dt.timestamp())

    print(f"[*] Loading sensor records {min_dt.date()} .. {max_dt.date()} ...")
    df = load_sensor_df(min_ts, max_ts)
    print(f"    {len(df):,} records, {df['date'].nunique()} distinct local days")

    # Group by local date for day_df, and by previous-day-20:00 .. day-12:00 for sleep_df.
    rows = []
    grouped = {d: g for d, g in df.groupby("date")}
    print("[*] Building daily features ...")
    skipped = 0
    for _, gt_row in gt.iterrows():
        d = gt_row["date"]
        day_df = grouped.get(d)
        if day_df is None or len(day_df) < min_records_per_day:
            skipped += 1
            continue
        prev_d = d - timedelta(days=1)
        prev_df = grouped.get(prev_d)
        # Sleep window: prev day 20:00 .. this day 12:00
        sleep_parts = []
        if prev_df is not None:
            mask = prev_df["dt_local"].dt.hour >= 20
            sleep_parts.append(prev_df.loc[mask])
        if day_df is not None:
            mask = day_df["dt_local"].dt.hour < 12
            sleep_parts.append(day_df.loc[mask])
        sleep_df = pd.concat(sleep_parts) if sleep_parts else None

        f = extract_day_features(day_df, sleep_df)
        f["date"] = d
        # Targets
        f["recovery_score"] = gt_row.get("recovery_score", np.nan)
        f["sleep_score"] = gt_row.get("sleep_score", np.nan)
        f["day_strain"] = gt_row.get("day_strain", np.nan)
        rows.append(f)

    print(f"    {len(rows)} aligned days, {skipped} skipped (no sensor coverage)")
    return pd.DataFrame(rows).set_index("date")


# =============================================================================
# Modeling
# =============================================================================

TARGETS = ["recovery_score", "sleep_score", "day_strain"]


def feature_columns(df: pd.DataFrame) -> list[str]:
    drop = set(TARGETS)
    return [c for c in df.columns if c not in drop]


def cv_train_xgb(X: np.ndarray, y: np.ndarray, feat_names: list[str], target: str, n_splits=5):
    """5-fold CV; returns per-fold MAE/R2, importances (averaged), and final model trained on all data."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_mae, fold_r2 = [], []
    fold_baseline_mae = []  # mean predictor baseline
    importances = np.zeros(X.shape[1])
    n_folds_done = 0

    for fi, (tr, te) in enumerate(kf.split(X)):
        if len(tr) < 5 or len(te) < 1:
            continue
        model = xgb.XGBRegressor(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=2,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        mae = mean_absolute_error(y[te], pred)
        # R² requires variance in test set
        try:
            r2 = r2_score(y[te], pred) if np.std(y[te]) > 1e-6 else float("nan")
        except Exception:
            r2 = float("nan")
        # Baseline: predict train mean
        base_pred = np.full_like(y[te], np.mean(y[tr]), dtype=float)
        base_mae = mean_absolute_error(y[te], base_pred)

        fold_mae.append(mae)
        fold_r2.append(r2)
        fold_baseline_mae.append(base_mae)
        importances += model.feature_importances_
        n_folds_done += 1

    importances /= max(1, n_folds_done)

    # Final model on full data
    final = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=2,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    final.fit(X, y)

    return {
        "fold_mae": fold_mae,
        "fold_r2": fold_r2,
        "fold_baseline_mae": fold_baseline_mae,
        "importances": importances,
        "model": final,
    }


def cv_train_mlp(X: np.ndarray, y: np.ndarray, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_mae, fold_r2 = [], []
    for tr, te in kf.split(X):
        if len(tr) < 5 or len(te) < 1:
            continue
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("mlp", MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=1e-3,
                learning_rate_init=1e-3,
                max_iter=500,
                random_state=42,
                early_stopping=True,
                n_iter_no_change=20,
            )),
        ])
        # MLP needs no NaNs handled by the pipeline; XGB tolerates NaN natively.
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        fold_mae.append(mean_absolute_error(y[te], pred))
        try:
            fold_r2.append(r2_score(y[te], pred) if np.std(y[te]) > 1e-6 else float("nan"))
        except Exception:
            fold_r2.append(float("nan"))
    return fold_mae, fold_r2


def plot_importances(feat_names, importances, target, path: Path, top_n=15):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    order = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(8, 0.35 * top_n + 1))
    y_pos = np.arange(len(order))
    ax.barh(y_pos, importances[order][::-1])
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feat_names[i] for i in order][::-1])
    ax.set_title(f"Top {top_n} feature importance — {target}")
    ax.set_xlabel("XGB gain importance (avg over folds)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


# =============================================================================
# Main
# =============================================================================

def main():
    t0 = time.time()
    df = build_dataset()
    if df.empty:
        print("[!] No aligned (features, scores) data.")
        return

    # Save the assembled dataset for reproducibility
    df.to_csv(ALGO_DIR / "dataset.csv")

    feat_names = feature_columns(df)
    print(f"\n[*] Dataset: n={len(df)} days, p={len(feat_names)} features")
    # Drop rows missing all targets
    print(f"    target counts: " + ", ".join(
        f"{t}={int(df[t].notna().sum())}" for t in TARGETS
    ))

    summary = {}
    for target in TARGETS:
        sub = df.dropna(subset=[target])
        if len(sub) < 10:
            print(f"\n[skip] {target}: only {len(sub)} rows with target")
            continue
        X = sub[feat_names].values.astype(float)
        # Replace inf / -inf with NaN; clip absurd magnitudes from corrupted accel.
        X[~np.isfinite(X)] = np.nan
        # Anything still > 1e9 must be garbage for these signals.
        X = np.where(np.abs(X) > 1e9, np.nan, X)
        y = sub[target].values.astype(float)

        print(f"\n========== {target}  (n={len(sub)}) ==========")
        print(f"  y: mean={np.mean(y):.2f}, std={np.std(y):.2f}, "
              f"min={np.min(y):.1f}, max={np.max(y):.1f}")

        # XGB
        res = cv_train_xgb(X, y, feat_names, target)
        mae_mean = float(np.mean(res["fold_mae"]))
        mae_std = float(np.std(res["fold_mae"]))
        r2_mean = float(np.nanmean(res["fold_r2"]))
        baseline_mae = float(np.mean(res["fold_baseline_mae"]))
        print(f"  XGB  fold MAE: " + ", ".join(f"{m:.2f}" for m in res["fold_mae"]))
        print(f"  XGB  fold R²:  " + ", ".join(f"{r:.2f}" for r in res["fold_r2"]))
        print(f"  XGB  overall MAE: {mae_mean:.2f} ± {mae_std:.2f}, "
              f"R²={r2_mean:.2f}  (baseline_mean_MAE={baseline_mae:.2f})")

        # MLP for comparison (on imputed/scaled features)
        mlp_mae, mlp_r2 = cv_train_mlp(X, y)
        mlp_mae_mean = float(np.mean(mlp_mae)) if mlp_mae else float("nan")
        mlp_r2_mean = float(np.nanmean(mlp_r2)) if mlp_r2 else float("nan")
        print(f"  MLP  overall MAE: {mlp_mae_mean:.2f}, R²={mlp_r2_mean:.2f}")

        # Top importances
        order = np.argsort(res["importances"])[::-1]
        print(f"  Top 15 features (XGB gain):")
        top15 = []
        for rank, i in enumerate(order[:15], 1):
            print(f"    {rank:2d}. {feat_names[i]:<28s}  {res['importances'][i]:.3f}")
            top15.append((feat_names[i], float(res["importances"][i])))

        # Save model + plot
        joblib.dump(res["model"], MODELS_DIR / f"xgb_{target}.joblib")
        plot_importances(feat_names, res["importances"], target,
                         ALGO_DIR / f"importance_{target}.png")

        summary[target] = {
            "n": int(len(sub)),
            "y_mean": float(np.mean(y)),
            "y_std": float(np.std(y)),
            "xgb_mae_mean": mae_mean,
            "xgb_mae_std": mae_std,
            "xgb_r2_mean": r2_mean,
            "baseline_mae": baseline_mae,
            "mlp_mae_mean": mlp_mae_mean,
            "mlp_r2_mean": mlp_r2_mean,
            "fold_mae": res["fold_mae"],
            "fold_r2": res["fold_r2"],
            "top15": top15,
        }

    # Write a JSON summary so we can build the report
    with open(ALGO_DIR / "summary.json", "w") as fh:
        json.dump({"features": feat_names, "results": summary}, fh, indent=2,
                  default=lambda o: float(o) if isinstance(o, (np.floating,)) else str(o))

    print(f"\n[done] in {time.time()-t0:.1f}s")
    print(f"  models -> {MODELS_DIR}")
    print(f"  importance plots -> {ALGO_DIR}/importance_*.png")
    print(f"  summary -> {ALGO_DIR}/summary.json")
    print(f"  dataset -> {ALGO_DIR}/dataset.csv")


if __name__ == "__main__":
    main()
