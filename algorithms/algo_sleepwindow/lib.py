"""Shared harness for sleep-WINDOW detector idea experiments.

An idea only needs to supply:
  - build_features(night) -> (X: 2D array, idxs: 1D int array, names: list[str])
      X[k] is the feature vector for valid epoch idxs[k].
  - optionally model_fn() -> sklearn-like classifier (default: HistGBT)
  - optionally postproc params (thr, bridge, min_run) or let evaluate() sweep.

Then call evaluate(...) which does LONO CV + post-proc + returns a metrics dict.

The night dict (from night_cache.pkl) has:
  night["ep_ts"]  : np.array epoch-center seconds (len N)
  night["feats"]  : list len N of per-epoch feature dict OR None (invalid epoch)
  night["y"]      : list len N of 1/0/None (asleep label, None=invalid)
  night["gt"]     : (start_ts, end_ts) Whoop official window
  night["w"]      : (w0, w1) analysis window bounds

Per-epoch feature dict keys available in cache:
  hr_mean hr_min hr_std hr_z hr_below_med hr_z_roll hr_z_roll_lg
  mov_mean mov_std mov_max mov_roll gy_mean gy_std spo tmp rmssd rr_mean
  hod_sin hod_cos cnt
"""

import math
import pickle
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parent
TZ = ZoneInfo("Europe/Berlin")
CACHE = ROOT / "night_cache.pkl"


def load_cache():
    with open(CACHE, "rb") as fh:
        c = pickle.load(fh)
    # keep only nights with both classes present
    out = {}
    for d, n in c.items():
        yv = [v for v in n["y"] if v is not None]
        if sum(yv) >= 20 and (len(yv) - sum(yv)) >= 10 and len(yv) >= 30:
            out[d] = n
    return out


def default_model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_depth=5,
        l2_regularization=1.0, random_state=0)


# ---- default feature builder (baseline; ideas can replace) ----
BASE_KEYS = [
    "hr_mean", "hr_min", "hr_std", "hr_z", "hr_below_med", "hr_z_roll",
    "hr_z_roll_lg", "mov_mean", "mov_std", "mov_max", "mov_roll",
    "gy_mean", "gy_std", "spo", "tmp", "rmssd", "rr_mean",
    "hod_sin", "hod_cos",
]


def build_features_base(night, keys=BASE_KEYS):
    rows, idxs = [], []
    for e, f in enumerate(night["feats"]):
        if f is None:
            continue
        rows.append([f.get(k, 0.0) for k in keys])
        idxs.append(e)
    return np.array(rows, dtype=float), np.array(idxs), list(keys)


def labels_for(night, idxs):
    return np.array([night["y"][e] for e in idxs])


# ---- post-processing: probability -> single main sleep bout ----
def extract_window(night, idxs, prob, thr=0.4, bridge=15, min_run=30):
    n = len(night["feats"])
    p = np.full(n, -1.0)
    for k, e in enumerate(idxs):
        p[e] = prob[k]
    asleep = p >= thr
    runs = []
    e = 0
    while e < n:
        if asleep[e]:
            j = e
            while j < n:
                if asleep[j]:
                    j += 1
                else:
                    k = j
                    while k < n and not asleep[k]:
                        k += 1
                    if k - j <= bridge and k < n:
                        j = k
                    else:
                        break
            runs.append((e, j))
            e = j
        else:
            e += 1
    best, best_score = None, -1
    for (a, b) in runs:
        length = b - a
        if length < min_run:
            continue
        night_frac = 0.0
        for e in range(a, b):
            h = datetime.fromtimestamp(night["ep_ts"][e], TZ).hour
            if h >= 22 or h < 10:
                night_frac += 1
        night_frac /= max(length, 1)
        score = length * (0.5 + night_frac)
        if score > best_score:
            best_score, best = score, (a, b)
    if best is None:
        return None
    a, b = best
    return night["ep_ts"][a], night["ep_ts"][b - 1]


def _metrics(cache, dates, oof, thr, bridge, min_run, tol):
    ok = det = 0
    on_e, off_e, dur_e = [], [], []
    for d in dates:
        n = cache[d]
        win = extract_window(n, oof[d]["idxs"], oof[d]["prob"], thr, bridge, min_run)
        if win is None:
            continue
        det += 1
        gt = n["gt"]
        oe = abs(win[0] - gt[0]) / 60.0
        fe = abs(win[1] - gt[1]) / 60.0
        on_e.append(oe); off_e.append(fe)
        dur_e.append(abs((win[1] - win[0]) - (gt[1] - gt[0])) / 60.0)
        if oe <= tol and fe <= tol:
            ok += 1
    return ok, det, on_e, off_e, dur_e


def evaluate(build_features=build_features_base, model_fn=default_model,
             tol=30, sweep=True, thr=0.4, bridge=15, min_run=30, label="idea"):
    """Full LONO eval. Returns metrics dict. Prints a one-line summary."""
    cache = load_cache()
    dates = sorted(cache)
    # build per-night matrices
    mats = {}
    for d in dates:
        X, idxs, names = build_features(cache[d])
        y = labels_for(cache[d], idxs)
        mats[d] = (X, idxs, y)
    # LONO out-of-fold probabilities
    oof = {}
    for td in dates:
        Xtr = np.vstack([mats[d][0] for d in dates if d != td])
        ytr = np.concatenate([mats[d][2] for d in dates if d != td])
        clf = model_fn()
        clf.fit(Xtr, ytr)
        Xte = mats[td][0]
        try:
            prob = clf.predict_proba(Xte)[:, 1]
        except Exception:
            prob = clf.predict(Xte).astype(float)
        oof[td] = {"idxs": mats[td][1], "prob": prob}
    # post-proc (sweep or fixed)
    best = None
    if sweep:
        grid = [(t, b, m) for t in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)
                for b in (10, 15, 20, 30, 45) for m in (30, 45, 60, 90)]
    else:
        grid = [(thr, bridge, min_run)]
    for (t, b, m) in grid:
        ok, det, on_e, off_e, dur_e = _metrics(cache, dates, oof, t, b, m, tol)
        if best is None or ok > best["correct"]:
            ok60, _, _, _, _ = _metrics(cache, dates, oof, t, b, m, 60)
            best = {
                "label": label, "n": len(dates), "correct": ok, "correct60": ok60,
                "detected": det, "thr": t, "bridge": b, "min_run": m,
                "median_onset_err": float(np.median(on_e)) if on_e else None,
                "median_wake_err": float(np.median(off_e)) if off_e else None,
                "median_dur_err": float(np.median(dur_e)) if dur_e else None,
                "n_features": mats[dates[0]][0].shape[1],
            }
    pct = 100 * best["correct"] / best["n"]
    pct60 = 100 * best["correct60"] / best["n"]
    print(f"[{label}] correct@{tol}={best['correct']}/{best['n']} ({pct:.0f}%) "
          f"| @60={best['correct60']}/{best['n']} ({pct60:.0f}%) "
          f"| onErr={best['median_onset_err']:.0f} wakeErr={best['median_wake_err']:.0f} "
          f"| thr={best['thr']} bridge={best['bridge']} min_run={best['min_run']} "
          f"| feats={best['n_features']}")
    return best


# convenience for building richer per-epoch feature vectors with extra derived
def epoch_series(night, key):
    """Return array over ALL epochs (nan where invalid) of a feature key."""
    out = np.full(len(night["feats"]), np.nan)
    for e, f in enumerate(night["feats"]):
        if f is not None:
            out[e] = f.get(key, np.nan)
    return out
