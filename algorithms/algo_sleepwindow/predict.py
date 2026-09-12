"""Sleep-WINDOW detector — trainable + deployable.

Champion config (from the 30-idea sweep, 2026-07-13):
  base 19 features + 4 respiration-stability features (idea #5)
  HistGBT binary sleep/wake, longest-bout decoder (thr=0.3 bridge=20 min_run=30)
  LONO: 54/77 (70%) @±30min, 62/77 (81%) @±60min, median onset err 8min.

Two uses:
  train:  python3 algo_sleepwindow/predict.py train
          -> fits on ALL cached nights, saves models/window_model.joblib
  detect: python3 algo_sleepwindow/predict.py detect --db <sensor.db> --date 2026-05-20
          -> prints onset / offset / duration for that night (any donor DB with
             the same sensor_records schema)
  batch:  python3 algo_sleepwindow/predict.py detect --db <sensor.db> --date all
"""
import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from algo_sleepwindow import detect as D
from algo_sleepwindow import lib as L
from algo_sleepwindow.variants.idea_5 import build_features as feats_champ

MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "window_model.joblib"
THR, BRIDGE, MIN_RUN = 0.3, 20, 30


def train():
    import joblib
    cache = L.load_cache()
    dates = sorted(cache)
    Xall, yall = [], []
    for d in dates:
        X, idxs, names = feats_champ(cache[d])
        y = L.labels_for(cache[d], idxs)
        Xall.append(X)
        yall.append(y)
    X = np.vstack(Xall)
    y = np.concatenate(yall)
    clf = L.default_model()
    clf.fit(X, y)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": clf, "names": names,
                 "thr": THR, "bridge": BRIDGE, "min_run": MIN_RUN}, MODEL_PATH)
    print(f"trained on {len(dates)} nights, {X.shape[0]} epochs, "
          f"{X.shape[1]} features -> {MODEL_PATH}")


def detect_night(bundle, R, date_str):
    """Return dict with onset/offset/duration for one night, or None."""
    nb = D.build_night(date_str, R)
    if nb is None:
        return None
    X, idxs, names = feats_champ(nb)
    if len(X) < 20:
        return None
    prob = bundle["model"].predict_proba(X)[:, 1]
    win = L.extract_window(nb, idxs, prob, bundle["thr"],
                           bundle["bridge"], bundle["min_run"])
    if win is None:
        return None
    on, off = win
    dur_min = (off - on) / 60.0
    return {
        "date": date_str,
        "onset_ts": on, "offset_ts": off,
        "onset_local": datetime.fromtimestamp(on, D.TZ).strftime("%Y-%m-%d %H:%M"),
        "offset_local": datetime.fromtimestamp(off, D.TZ).strftime("%Y-%m-%d %H:%M"),
        "duration_h": round(dur_min / 60.0, 2),
    }


def detect(db_path, date_arg):
    import joblib
    bundle = joblib.load(MODEL_PATH)
    # figure out date list + time band to load
    if date_arg == "all":
        # load everything, detect every calendar day present
        R = D.load_records(db_path)
        if len(R["ts"]) == 0:
            print("no records")
            return
        t0 = int(R["ts"][0]); t1 = int(R["ts"][-1])
        d0 = datetime.fromtimestamp(t0, D.TZ).date()
        d1 = datetime.fromtimestamp(t1, D.TZ).date()
        dates = []
        d = d0
        while d <= d1 + timedelta(days=1):
            dates.append(d.strftime("%Y-%m-%d"))
            d += timedelta(days=1)
    else:
        dates = [date_arg]
        d = datetime.strptime(date_arg, "%Y-%m-%d")
        lo = (d - timedelta(days=1)).replace(hour=10).timestamp()
        hi = d.replace(hour=16).timestamp()
        R = D.load_records(db_path, int(lo), int(hi))

    print(f"{'date':12} {'onset':>16} {'offset':>16} {'dur(h)':>7}")
    print("-" * 56)
    for ds in dates:
        r = detect_night(bundle, R, ds)
        if r is None:
            continue
        print(f"{r['date']:12} {r['onset_local']:>16} {r['offset_local']:>16} "
              f"{r['duration_h']:>7.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    dp = sub.add_parser("detect")
    dp.add_argument("--db", required=True)
    dp.add_argument("--date", required=True, help="YYYY-MM-DD or 'all'")
    args = ap.parse_args()
    if args.cmd == "train":
        train()
    else:
        detect(args.db, args.date)
