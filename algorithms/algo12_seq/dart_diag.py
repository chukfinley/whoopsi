"""Diagnostic harness: compare the on-device Dart heuristic (replicated in Python)
vs the real algo12_v3 model vs Whoop ground truth, per night.

Replicates app/lib/engine/features.dart::extractWindows + sleep_staging.dart::stageNight
faithfully so we can see WHERE Deep/REM collapse to Light.

Usage: python3 algo12_seq/dart_diag.py [N_nights]
"""
import sys, math
from pathlib import Path
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from algo5_ml.features import _parse_deep_dive_sleep_bounds, PHASE_TO_INT
from data.db_loader import load_from_db

WIN_MS = 120000


def gt_per_window(second_gt, starts_ms):
    """Majority GT label per 2-min window (window start in ms)."""
    out = []
    for sm in starts_ms:
        s = sm // 1000
        seg = [second_gt.get(x) for x in range(s, s + 120) if second_gt.get(x)]
        if seg:
            out.append(PHASE_TO_INT[Counter(seg).most_common(1)[0][0]])
        else:
            out.append(-1)
    return np.array(out)


# ---------- Dart feature extraction (faithful port) ----------
def dart_extract_windows(df):
    """Replicate extractWindows: non-overlapping 120s windows aligned to epoch ms."""
    ts = df["timestamp"].values.astype(np.int64) * 1000  # DB is seconds -> ms
    hr = df["hr"].values.astype(float)
    gyro = df["gyro"].values.astype(float)
    # movement in Dart = sqrt(ax^2+ay^2+az^2)-1
    ax = df["acc_x"].values.astype(float)
    ay = df["acc_y"].values.astype(float)
    az = df["acc_z"].values.astype(float)
    mag = np.sqrt(ax * ax + ay * ay + az * az)
    mov = np.where(mag > 0, mag - 1.0, 0.0)
    rr1 = df["rr1_ms"].values.astype(float)
    rr2 = df["rr2_ms"].values.astype(float)
    rr3 = (df["rr3_ms"].values.astype(float) if "rr3_ms" in df.columns
           else np.zeros(len(df)))

    buckets = {}
    for i in range(len(ts)):
        if ts[i] <= 0:
            continue
        start = (ts[i] // WIN_MS) * WIN_MS
        buckets.setdefault(start, []).append(i)

    feats = []
    for start in sorted(buckets):
        idx = buckets[start]
        h = hr[idx]; h = h[h > 0]
        g = gyro[idx]
        m = mov[idx]
        rr = []
        for j in idx:
            if rr1[j] > 0: rr.append(rr1[j])
            if rr2[j] > 0: rr.append(rr2[j])
            if rr3[j] > 0: rr.append(rr3[j])
        rr = np.array(rr)
        hrMean = float(np.mean(h)) if len(h) else 0.0
        hrStd = float(np.std(h)) if len(h) > 1 else 0.0
        rmssd = 0.0
        if len(rr) >= 2:
            d = np.diff(rr)
            rmssd = float(np.sqrt(np.mean(d * d)))
        feats.append({
            "start": int(start),
            "hrMean": hrMean, "hrStd": hrStd,
            "hrMin": float(np.min(h)) if len(h) else 0.0,
            "rmssd": rmssd,
            "gyroStd": float(np.std(g)) if len(g) > 1 else 0.0,
            "movementMean": float(np.mean(m)) if len(m) else 0.0,
        })
    return feats


def _z(x, mu, sd):
    return (x - mu) / sd if sd > 1e-9 else 0.0


def dart_stage_night(windows):
    """Replicate sleep_staging.dart::stageNight (no in-builder _sleepWindows trim;
    we feed already-bounded night)."""
    if len(windows) < 3:
        return []
    # trim-to-inbed
    span = _trim_inbed(windows)
    if len(span) < 3:
        return []
    n = len(span)
    hrMean = np.array([w["hrMean"] for w in span])
    hrStd = np.array([w["hrStd"] for w in span])
    rmssd = np.array([w["rmssd"] for w in span])
    gyroStd = np.array([w["gyroStd"] for w in span])
    mov = np.array([w["movementMean"] for w in span])

    def stats(a):
        return float(a.mean()), float(a.std())
    hmM, hmS = stats(hrMean); hsM, hsS = stats(hrStd)
    rmM, rmS = stats(rmssd); gyM, gyS = stats(gyroStd); mvM, mvS = stats(mov)

    stages = []
    for i in range(n):
        zHrMean = _z(hrMean[i], hmM, hmS)
        zHrStd = _z(hrStd[i], hsM, hsS)
        zRmssd = _z(rmssd[i], rmM, rmS)
        zGyro = _z(gyroStd[i], gyM, gyS)
        zMov = _z(mov[i], mvM, mvS)
        pos = i / (n - 1) if n > 1 else 0.0
        if zMov > 1.0 or zGyro > 1.2 or zHrMean > 1.3:
            stages.append(0); continue
        remEv = 1.0 if (zHrStd > 0.6 and zRmssd < 0.2) else 0.0
        if remEv * pos > 0.45:
            stages.append(3); continue
        deepEv = 1.0 if (zHrMean < -0.5 and zMov < 0.0) else 0.0
        if deepEv * (1.0 - pos) > 0.45:
            stages.append(2); continue
        stages.append(1)
    return [s["start"] for s in span], stages


def _trim_inbed(windows):
    n = len(windows)
    if n < 5:
        return windows
    hr = np.array([w["hrMean"] for w in windows])
    mv = np.array([w["movementMean"] for w in windows])
    hrM, hrS = float(hr.mean()), float(hr.std())
    mvM, mvS = float(mv.mean()), float(mv.std())

    def awake(i):
        zhr = _z(hr[i], hrM, hrS); zmv = _z(mv[i], mvM, mvS)
        return (zmv > 0.8 and zhr > 0.5) or zhr > 1.3 or zmv > 1.5
    lo = 0
    while lo < n and awake(lo): lo += 1
    hi = n - 1
    while hi > lo and awake(hi): hi -= 1
    maxTrim = int(n * 0.25)
    if lo > maxTrim: lo = maxTrim
    if hi < n - 1 - maxTrim: hi = n - 1 - maxTrim
    if hi - lo + 1 < 3:
        return windows
    return windows[lo:hi + 1]


def dist(arr):
    c = Counter(arr.tolist())
    tot = len(arr)
    return {k: round(100 * c.get(k, 0) / tot, 1) for k in [0, 1, 2, 3]}


def main():
    n_nights = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    df = load_from_db()
    dates = sorted(set(str(d) for d in df["date"].unique()
                       if hasattr(d, "year") and d.year >= 2025))
    nights = []
    for ds in dates:
        sg, s, e = _parse_deep_dive_sleep_bounds(ds)
        if sg is None or len(sg) < 600:
            continue
        sl = df[(df["timestamp"] >= s) & (df["timestamp"] <= e)]
        if len(sl) < 300:
            continue
        nights.append((ds, sg, s, e))
    # spread across the dataset
    step = max(1, len(nights) // n_nights)
    nights = nights[::step][:n_nights]

    from predict_v3 import CascadeModelV3
    model = CascadeModelV3()

    print(f"{'date':12} | {'DART  A/L/D/R%':28} | {'V3    A/L/D/R%':28} | "
          f"{'GT    A/L/D/R%':28} | dartAcc v3Acc")
    print("-" * 130)
    dart_accs, v3_accs = [], []
    agg = {"dart": [], "v3": [], "gt": []}
    for ds, sg, s, e in nights:
        sl = df[(df["timestamp"] >= s) & (df["timestamp"] <= e)]
        # --- Dart path ---
        wins = dart_extract_windows(sl)
        res = dart_stage_night(wins)
        if not res:
            continue
        starts_ms, dstages = res
        starts_ms = np.array(starts_ms)
        dstages = np.array(dstages)
        gtw = gt_per_window(sg, starts_ms)
        m = gtw >= 0
        dart_acc = float((dstages[m] == gtw[m]).mean()) * 100 if m.sum() else 0
        # --- v3 path ---
        v3_ts, v3_ph = model.predict(sl, s, e)
        gt_v3 = []
        for t in v3_ts:
            seg = [sg.get(x) for x in range(int(t), int(t) + 120) if sg.get(x)]
            gt_v3.append(PHASE_TO_INT[Counter(seg).most_common(1)[0][0]] if seg else -1)
        gt_v3 = np.array(gt_v3); mv3 = gt_v3 >= 0
        v3_acc = float((v3_ph[mv3] == gt_v3[mv3]).mean()) * 100 if mv3.sum() else 0

        dd = dist(dstages[m]); vd = dist(v3_ph[mv3]); gd = dist(gtw[m])
        f = lambda d: f"{d[0]:4.0f}/{d[1]:4.0f}/{d[2]:4.0f}/{d[3]:4.0f}"
        print(f"{ds:12} | {f(dd):28} | {f(vd):28} | {f(gd):28} | "
              f"{dart_acc:6.1f} {v3_acc:6.1f}")
        dart_accs.append(dart_acc); v3_accs.append(v3_acc)
        agg["dart"].append(dstages[m]); agg["v3"].append(v3_ph[mv3]); agg["gt"].append(gtw[m])

    print("-" * 130)
    print(f"MEAN dart acc {np.mean(dart_accs):.1f}%   v3 acc {np.mean(v3_accs):.1f}%   "
          f"(n={len(dart_accs)} nights)")
    # pooled distributions
    da = np.concatenate(agg["dart"]); va = np.concatenate(agg["v3"]); ga = np.concatenate(agg["gt"])
    print("POOLED dart dist:", dist(da))
    print("POOLED v3   dist:", dist(va))
    print("POOLED gt   dist:", dist(ga))
    # all-light baseline
    base = float((ga == 1).mean()) * 100
    print(f"ALL-LIGHT baseline acc: {base:.1f}%")


if __name__ == "__main__":
    main()
