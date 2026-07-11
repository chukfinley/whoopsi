"""Binary sleep/wake gate.

Predicts P(asleep) for any 2-min window in any time of day.
Trained on Whoop sleep + nap activity windows as positives,
daytime windows outside any sleep window as negatives.

Output of this gate runs BEFORE phase classifier:
  if P(asleep) >= 0.5  →  run phase model (light/deep/rem)
  else                 →  awake
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import defaultdict

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

from algo5_ml.features import extract_window_features, WINDOW_SEC, FEATURE_NAMES
from common.preprocessing import compute_rhr

MODEL_DIR = Path(__file__).resolve().parent / "models"
GATE_MODEL_PATH = MODEL_DIR / "sleep_gate.joblib"
GATE_FEATURE_PATH = MODEL_DIR / "sleep_gate_features.joblib"

# Extra features added on top of FEATURE_NAMES for the gate
GATE_EXTRA = [
    "hour_sin",
    "hour_cos",
    "minutes_since_midnight",
    "hr_above_rhr_log",
]


def _add_extras(feats: dict, ts: float, rhr: float) -> dict:
    # Use proper Europe/Berlin (DST-aware)
    try:
        from zoneinfo import ZoneInfo
        dt = datetime.fromtimestamp(ts, tz=ZoneInfo("Europe/Berlin"))
    except Exception:
        dt = datetime.fromtimestamp(ts, tz=timezone(timedelta(hours=2)))
    hour = dt.hour + dt.minute / 60
    feats = dict(feats)
    feats["hour_sin"] = float(np.sin(2 * np.pi * hour / 24))
    feats["hour_cos"] = float(np.cos(2 * np.pi * hour / 24))
    feats["minutes_since_midnight"] = float(hour * 60)
    feats["hr_above_rhr_log"] = float(np.log1p(max(feats.get("hr_mean", rhr) - rhr, 0)))
    return feats


def load_sleep_windows(csv_path: Path = Path("/tmp/sleep_windows.csv")) -> dict[str, list[tuple[float, float]]]:
    """Load sleep windows grouped by date (local).

    Returns dict: date_str → list of (start_ts, end_ts) tuples for that day.
    A nap straddling midnight gets attributed to the date of its start.
    """
    tz = timezone(timedelta(hours=1))
    out: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with open(csv_path) as fh:
        r = csv.DictReader(fh)
        for row in r:
            s = row["start"].replace("Z", "")
            e = row["end"].replace("Z", "")
            try:
                sdt = datetime.fromisoformat(s).replace(tzinfo=timezone.utc).astimezone(tz)
                edt = datetime.fromisoformat(e).replace(tzinfo=timezone.utc).astimezone(tz)
            except Exception:
                continue
            # Attribute to the local date of start
            day_key = sdt.date().isoformat()
            out[day_key].append((sdt.timestamp(), edt.timestamp()))
            # Also attribute to end date if window crosses midnight
            if sdt.date() != edt.date():
                out[edt.date().isoformat()].append((sdt.timestamp(), edt.timestamp()))
    return out


def _is_inside(ts: float, windows: list[tuple[float, float]]) -> bool:
    for s, e in windows:
        if s <= ts < e:
            return True
    return False


def build_day_features(
    day_df: pd.DataFrame,
    rhr: float,
    sleep_windows: list[tuple[float, float]] | None,
    day_start_ts: float,
    day_end_ts: float,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Slide 2-min windows across the day. Return (X, y, ts_list).

    If sleep_windows is None, returns y filled with -1 (prediction mode).
    """
    ts_col = day_df["timestamp"].values
    rows_X = []
    rows_y = []
    rows_ts = []
    prev_feats = None
    history: list[dict] = []
    t = int(day_start_ts)
    t_end = int(day_end_ts)
    while t + WINDOW_SEC <= t_end:
        mask = (ts_col >= t) & (ts_col < t + WINDOW_SEC)
        chunk = day_df[mask]
        if len(chunk) < 30:
            t += WINDOW_SEC
            prev_feats = None
            continue
        feats = extract_window_features(
            chunk, rhr,
            sleep_start_ts=day_start_ts,
            sleep_end_ts=day_end_ts,
            prev_features=prev_feats,
            history=history,
        )
        if feats is None:
            t += WINDOW_SEC
            continue
        feats = _add_extras(feats, t, rhr)
        rows_X.append(feats)
        rows_ts.append(float(t))
        if sleep_windows is None:
            rows_y.append(-1)
        else:
            center = t + WINDOW_SEC / 2
            rows_y.append(1 if _is_inside(center, sleep_windows) else 0)
        prev_feats = feats
        history.append(feats)
        t += WINDOW_SEC

    if not rows_X:
        return np.empty((0, 0)), np.array([]), []

    feature_names = FEATURE_NAMES + GATE_EXTRA
    X = np.array([[r.get(n, 0.0) for n in feature_names] for r in rows_X])
    y = np.array(rows_y)
    return X, y, rows_ts


def train_sleep_gate(
    db_path: Path | None = None,
    sleep_windows_csv: Path = Path("/tmp/sleep_windows.csv"),
    out_path: Path = GATE_MODEL_PATH,
    test_split: float = 0.2,
):
    """Train binary sleep/wake gate. Returns (model, metrics)."""
    from data.db_loader import load_from_db
    print("Loading sensor data...")
    df = load_from_db()
    df["date"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert(
        "Europe/Berlin"
    ).dt.date

    print("Loading sleep windows from GT...")
    gt = load_sleep_windows(sleep_windows_csv)
    print(f"  GT dates: {len(gt)}")

    tz = timezone(timedelta(hours=1))
    Xs, ys, dates = [], [], []
    feature_names = FEATURE_NAMES + GATE_EXTRA

    sensor_dates = sorted(df["date"].unique())
    print(f"  Sensor dates: {len(sensor_dates)}")

    try:
        from zoneinfo import ZoneInfo
        local_tz = ZoneInfo("Europe/Berlin")
    except Exception:
        local_tz = timezone(timedelta(hours=2))

    train_days = []
    for day in sensor_dates:
        day_str = day.isoformat() if hasattr(day, "isoformat") else str(day)
        if day_str not in gt:
            continue
        day_df = df[df["date"] == day]
        if len(day_df) < 5000:
            continue
        rhr = compute_rhr(day_df)
        day_start = datetime.combine(day, datetime.min.time()).replace(tzinfo=local_tz).timestamp()
        day_end = day_start + 24 * 3600
        X, y, _ts = build_day_features(day_df, rhr, gt[day_str], day_start, day_end)
        if X.size == 0:
            continue
        Xs.append(X)
        ys.append(y)
        dates.append(day_str)
        train_days.append(day_str)

    X_all = np.vstack(Xs)
    y_all = np.concatenate(ys)
    print(f"\n  Total windows: {len(X_all)}")
    print(f"  Positives (asleep): {int(y_all.sum())} ({y_all.mean()*100:.1f}%)")
    print(f"  Negatives (awake):  {len(y_all) - int(y_all.sum())} ({(1-y_all.mean())*100:.1f}%)")
    print(f"  Trainable days: {len(train_days)}")

    # Time-based split: hold out last 20% of days for test
    cutoff = int(len(dates) * (1 - test_split))
    train_dates = set(dates[:cutoff])
    test_dates = set(dates[cutoff:])

    train_mask = np.zeros(len(X_all), dtype=bool)
    test_mask = np.zeros(len(X_all), dtype=bool)
    idx = 0
    for d, X in zip(dates, Xs):
        n = len(X)
        if d in train_dates:
            train_mask[idx:idx+n] = True
        else:
            test_mask[idx:idx+n] = True
        idx += n

    X_tr, y_tr = X_all[train_mask], y_all[train_mask]
    X_te, y_te = X_all[test_mask], y_all[test_mask]

    print(f"\n  Train: {len(X_tr)} ({y_tr.mean()*100:.1f}% pos), Test: {len(X_te)} ({y_te.mean()*100:.1f}% pos)")
    print(f"  Train days: {len(train_dates)}, Test days: {len(test_dates)}")

    print("\nTraining HistGradientBoostingClassifier...")
    model = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.05,
        max_depth=6,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
    )
    model.fit(X_tr, y_tr)

    # Eval
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    print("\n=== Test set classification report ===")
    print(classification_report(y_te, y_pred, target_names=["awake", "asleep"]))
    cm = confusion_matrix(y_te, y_pred)
    print("Confusion matrix (rows=true, cols=pred):")
    print(f"  Awake : pred awake={cm[0,0]} | pred sleep={cm[0,1]}")
    print(f"  Sleep : pred awake={cm[1,0]} | pred sleep={cm[1,1]}")

    # Per-day accuracy
    print("\n=== Per-day eval (test days) ===")
    idx = 0
    test_metrics = []
    for d, X in zip(dates, Xs):
        n = len(X)
        if d in test_dates:
            yt = y_all[idx:idx+n]
            yp = model.predict(X)
            acc = (yt == yp).mean()
            pos_recall = (yp[yt == 1] == 1).mean() if yt.sum() > 0 else float("nan")
            neg_recall = (yp[yt == 0] == 0).mean() if (yt == 0).sum() > 0 else float("nan")
            test_metrics.append((d, acc, pos_recall, neg_recall, int(yt.sum())))
            print(f"  {d}: acc={acc:.3f}  sleep_recall={pos_recall:.3f}  awake_recall={neg_recall:.3f}  GT_sleep_win={yt.sum()}")
        idx += n

    out_path.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump(model, out_path)
    joblib.dump(feature_names, GATE_FEATURE_PATH)
    print(f"\nSaved model → {out_path}")
    print(f"Saved feature names → {GATE_FEATURE_PATH}")

    return model, {
        "test_acc": float((y_te == y_pred).mean()),
        "test_days": list(test_dates),
        "per_day": test_metrics,
    }


class SleepGate:
    """Inference wrapper."""

    def __init__(self):
        self.model = None
        self.feature_names = None

    def load(self):
        if GATE_MODEL_PATH.exists():
            self.model = joblib.load(GATE_MODEL_PATH)
            self.feature_names = joblib.load(GATE_FEATURE_PATH)
        return self

    def predict_day(self, day_df: pd.DataFrame, rhr: float, day_start_ts: float, day_end_ts: float):
        """Return list of (timestamp, prob_asleep)."""
        if self.model is None:
            raise RuntimeError("Gate model not loaded")
        X, _, ts = build_day_features(day_df, rhr, None, day_start_ts, day_end_ts)
        if X.size == 0:
            return []
        prob = self.model.predict_proba(X)[:, 1]
        return list(zip(ts, prob.tolist()))


if __name__ == "__main__":
    train_sleep_gate()
