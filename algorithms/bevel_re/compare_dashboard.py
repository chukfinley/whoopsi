#!/usr/bin/env python3
"""
Bevel-vs-Whoop-vs-algo12 comparison dashboard.

Per night it shows, side by side:
  * Sleep staging hypnogram: WHOOP official (ground-truth labels `y`) vs our algo12 prediction.
  * Daily score cards: WHOOP official Recovery/Strain/Sleep (daily_scores.json) vs the NEW
    reverse-engineered BEVEL formulas (sleep.py / recovery_strain.py) fed with inputs derived
    from the night's own data.

Data: algo12_seq/dataset.npz (timestamps, night_ids, dates, y, X) + hybrid_pred.npy (algo12)
      + algo12_seq/daily_scores.json (Whoop official scores).
Output: bevel_compare.html
"""
import json, sys
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np

HERE = Path(__file__).resolve().parent
ALG = HERE.parent
SEQ = ALG / "algo12_seq"
sys.path.insert(0, str(HERE))
import sleep as bevel_sleep
import recovery_strain as bevel_rs

BERLIN = timezone(timedelta(hours=1))
STAGE = {0: "Awake", 1: "Light", 2: "Deep", 3: "REM"}
USER_AGE = 30  # adjust if known; drives Bevel sleep HR-dip / deep targets

# ---------- load aligned data ----------
d = np.load(SEQ / "dataset.npz", allow_pickle=True)
ts = d["timestamps"].astype(np.int64)
nid = d["night_ids"].astype(int)
dates = list(d["dates"])
y = d["y"].astype(int)
X = d["X"]
fn = list(d["feature_names"])
algo12 = np.load(SEQ / "hybrid_pred.npy").astype(int)
F = {n: i for i, n in enumerate(fn)}

ds = {r["date"]: r for r in json.load(open(SEQ / "daily_scores.json"))}

# ---------- helpers ----------
def stage_segments(labels, times):
    """compress consecutive same-stage windows into [{stage,start,end,minutes}]."""
    segs = []
    for lab, t in zip(labels, times):
        if segs and segs[-1]["s"] == int(lab):
            segs[-1]["e"] = int(t) + 60
        else:
            segs.append({"s": int(lab), "b": int(t), "e": int(t) + 60})
    for s in segs:
        s["min"] = (s["e"] - s["b"]) / 60.0
    return segs

def sleep_ratios(labels):
    """derive the 6 Bevel sleep components from a 1-min-per-window hypnogram."""
    n = len(labels)
    awake = int(np.sum(labels == 0)); light = int(np.sum(labels == 1))
    deep = int(np.sum(labels == 2)); rem = int(np.sum(labels == 3))
    asleep = light + deep + rem
    tib = n  # time in bed = all windows
    if asleep == 0:
        return None
    # asleep_ratio vs an 8h need (480 min); efficiency = asleep/in-bed
    SLEEP_NEED_MIN = 480.0
    asleep_ratio = asleep / SLEEP_NEED_MIN
    rem_ratio = rem / asleep
    deep_ratio = deep / asleep
    efficiency = asleep / tib if tib else 0.0
    # continuity: fraction of asleep time in the single longest unbroken sleep bout
    longest = cur = 0
    for l in labels:
        if l != 0:
            cur += 1; longest = max(longest, cur)
        else:
            cur = 0
    continuity = longest / asleep if asleep else 0.0
    return dict(asleep_ratio=asleep_ratio, rem_ratio=rem_ratio, deep_ratio=deep_ratio,
                efficiency=efficiency, continuity=continuity,
                mins=dict(awake=awake, light=light, deep=deep, rem=rem, asleep=asleep))

def night_hrv_rhr(mask):
    """per-night HRV (median rmssd) and RHR proxy (5th-pct HR) from window features."""
    hrv = X[mask, F["rmssd"]]
    hr = X[mask, F["hr_median"]]
    hrv = hrv[np.isfinite(hrv) & (hrv > 0)]
    hr = hr[np.isfinite(hr) & (hr > 0)]
    hrv_v = float(np.median(hrv)) if len(hrv) else None
    rhr_v = float(np.percentile(hr, 5)) if len(hr) else None
    return hrv_v, rhr_v

# ---------- per night ----------
nights = []
order = sorted(set(nid))
# precompute per-night hrv/rhr for rolling baselines
hrv_series, rhr_series, date_series = [], [], []
for i in order:
    m = nid == i
    hv, rv = night_hrv_rhr(m)
    hrv_series.append(hv); rhr_series.append(rv); date_series.append(dates[i])

def rolling_baseline(series, idx, k=14):
    past = [v for v in series[max(0, idx - k):idx] if v is not None]
    return float(np.mean(past)) if past else (series[idx] if series[idx] is not None else None)

for pos, i in enumerate(order):
    m = nid == i
    t = ts[m]; o = np.argsort(t); t = t[o]
    yw = y[m][o]; ya = algo12[m][o]
    date = dates[i]
    whoop = ds.get(date, {}).get("whoop", {})

    rw = sleep_ratios(yw)       # Bevel sleep inputs from WHOOP staging
    ra = sleep_ratios(ya)       # Bevel sleep inputs from algo12 staging
    if rw is None:
        continue

    def bevel_sleep_from(r):
        # HR dip proxy not reliably available per-stage here -> pass None (skipped)
        return bevel_sleep.sleep_score(
            asleep_ratio=r["asleep_ratio"], heart_rate_dip=None,
            rem_sleep_ratio=r["rem_ratio"], deep_sleep_ratio=r["deep_ratio"],
            sleep_efficiency=r["efficiency"], sleep_continuity=r["continuity"],
            age=USER_AGE)

    bevel_sleep_whoop = bevel_sleep_from(rw)
    bevel_sleep_algo12 = bevel_sleep_from(ra) if ra else None

    # ---- Bevel recovery from this night's HRV/RHR vs rolling baseline ----
    hv, rv = hrv_series[pos], rhr_series[pos]
    hv_base = rolling_baseline(hrv_series, pos)
    rv_base = rolling_baseline(rhr_series, pos)
    bevel_rec = None
    if hv and hv_base and rv and rv_base:
        bevel_rec = bevel_rs.recovery_score(
            hrv=hv, hrv_baseline=hv_base, rhr=rv, rhr_baseline=rv_base,
            sleep_score=bevel_sleep_whoop if bevel_sleep_whoop is not None else 50.0,
            respiratory_rate=None, respiratory_baseline=None)

    nights.append(dict(
        date=date,
        start=int(t[0]), end=int(t[-1]),
        whoop_hyp=stage_segments(yw, t), algo12_hyp=stage_segments(ya, t),
        whoop=whoop,
        bevel=dict(sleep_whoopstg=bevel_sleep_whoop, sleep_algo12stg=bevel_sleep_algo12,
                   recovery=bevel_rec),
        mins_whoop=rw["mins"], mins_algo12=(ra["mins"] if ra else None),
        agree=float(np.mean(yw == ya)) * 100,
    ))

print(f"built {len(nights)} nights")
json.dump(nights, open(HERE / "compare_data.json", "w"))
