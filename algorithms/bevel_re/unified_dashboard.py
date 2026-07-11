#!/usr/bin/env python3
"""
Unified Whoop comparison dashboard — redesigned.

Per night, side by side:
  * SLEEP STAGING hypnograms with a clock axis:
        WHOOP official (ground truth) · algo12 · algo5 · hybrid
  * DAILY SCORES:
        WHOOP official  vs  BEVEL (reverse-engineered, this repo)  vs  algo4 (our calibrated)
    Bevel sleep score is shown on BOTH stagings (Whoop's and algo12's), since Bevel only
    *scores* staging, it does not produce its own hypnogram.

Sources: algo12_seq/dataset.npz, algo12_seq/preds/*.npy, algo12_seq/daily_scores.json,
and the extracted formulas sleep.py / recovery_strain.py.
Output: unified_dashboard.html
"""
import json, sys
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np

HERE = Path(__file__).resolve().parent
SEQ = HERE.parent / "algo12_seq"
sys.path.insert(0, str(HERE))
import sleep as bevel_sleep
import recovery_strain as bevel_rs
import stress as bevel_stress
import temp_baseline as bevel_temp
import energy_bank as bevel_energy
import fitness as bevel_fitness
import tdee as bevel_tdee

BERLIN = timezone(timedelta(hours=1))
USER_AGE = 30
# Assumed body profile (no body-comp data in the sleep-sensor DB; stated, not measured).
USER_WEIGHT_KG = 80.0
USER_HEIGHT_CM = 183.0
USER_IS_FEMALE = False
USER_SEX = bevel_temp.BiologicalSex.MALE
COL = {0: "#e2574c", 1: "#5b8def", 2: "#1f3a93", 3: "#9b59b6"}
NAME = {0: "Awake", 1: "Light", 2: "Deep", 3: "REM"}

d = np.load(SEQ / "dataset.npz", allow_pickle=True)
ts = d["timestamps"].astype(np.int64); nid = d["night_ids"].astype(int)
dates = list(d["dates"]); y = d["y"].astype(int); X = d["X"]; fn = list(d["feature_names"])
F = {n: i for i, n in enumerate(fn)}

# staging predictions (aligned to dataset row order)
PRED = {"Whoop official": y}
for nm, fnpy in [("algo12", "preds/algo12.npy"), ("algo5", "preds/algo5.npy"),
                 ("hybrid", "preds/hybrid.npy")]:
    p = SEQ / fnpy
    if p.exists():
        PRED[nm] = np.load(p).astype(int)
STAGERS = list(PRED.keys())  # Whoop first, then algos

ds = {r["date"]: r for r in json.load(open(SEQ / "daily_scores.json"))}

def segs(labels, times):
    out = []
    for l, t in zip(labels, times):
        if out and out[-1]["s"] == int(l): out[-1]["e"] = int(t) + 60
        else: out.append({"s": int(l), "b": int(t), "e": int(t) + 60})
    for s in out: s["min"] = (s["e"] - s["b"]) / 60.0
    return out

def ratios(labels):
    a = int((labels == 0).sum()); li = int((labels == 1).sum())
    dp = int((labels == 2).sum()); r = int((labels == 3).sum())
    asleep = li + dp + r
    if not asleep: return None
    longest = cur = 0
    for l in labels:
        if l != 0: cur += 1; longest = max(longest, cur)
        else: cur = 0
    return dict(asleep_ratio=asleep / 480.0, rem_ratio=r / asleep, deep_ratio=dp / asleep,
                efficiency=asleep / len(labels), continuity=longest / asleep,
                mins=dict(awake=a, light=li, deep=dp, rem=r, asleep=asleep))

def bevel_sleep_of(r):
    if not r: return None
    return bevel_sleep.sleep_score(r["asleep_ratio"], None, r["rem_ratio"], r["deep_ratio"],
                                   r["efficiency"], r["continuity"], age=USER_AGE)

# per-night vital aggregates. HRV metric = SDNN (what Apple Watch reports, which is
# Bevel's real input source) instead of RMSSD. RHR, mean HR, skin temp (°C).
order = sorted(set(nid))
hrv_s, rhr_s, hrm_s, temp_s = [], [], [], []
for i in order:
    m = nid == i
    hv = X[m, F["sdnn"]]; hr = X[m, F["hr_median"]]; tp = X[m, F["temp_mean"]]
    hv = hv[np.isfinite(hv) & (hv > 0)]; hr = hr[np.isfinite(hr) & (hr > 0)]
    tp = tp[np.isfinite(tp) & (tp > 20)]   # plausible skin temp °C
    hrv_s.append(float(np.median(hv)) if len(hv) else None)
    rhr_s.append(float(np.percentile(hr, 5)) if len(hr) else None)
    hrm_s.append(float(np.median(hr)) if len(hr) else None)
    temp_s.append(float(np.mean(tp)) if len(tp) else None)

def base(series, idx, k=14):
    past = [v for v in series[max(0, idx - k):idx] if v is not None]
    return float(np.mean(past)) if past else series[idx]

# Bevel's deviation scale is loaded from the user's history struct at runtime — i.e. the
# user's OWN spread, not a fixed 50. We reproduce that: scale = rolling std of recent
# nights (global-std fallback for the first nights), floored to avoid divide-by-tiny.
# (today - baseline)/scale is then a true z-score against your own history — which also
# makes it robust to the absolute level of our HRV metric.
def _gstd(series, floor):
    vals = [v for v in series if v is not None]
    return max(float(np.std(vals)), floor) if len(vals) >= 2 else floor

GSTD_HRV = _gstd(hrv_s, 5.0)
GSTD_RHR = _gstd(rhr_s, 2.0)

def scale(series, idx, gstd, floor, k=14):
    past = [v for v in series[max(0, idx - k):idx] if v is not None]
    if len(past) >= 3:
        return max(float(np.std(past)), floor)
    return gstd

# personal skin-temp baseline (°C): mean of all valid nights (real, data-driven)
_tp_all = [v for v in temp_s if v is not None]
TEMP_BASE_C = float(np.mean(_tp_all)) if _tp_all else None
# Bevel's own static baseline (°F) for reference
TEMP_BASE_F_BEVEL = bevel_temp.default_temperature_baseline_f(USER_SEX, days_since_last_reading=1.0)
# TDEE from assumed profile (no macro logging → Bevel returns BMR*1.4 branch)
TDEE = bevel_tdee.compute_tdee(USER_WEIGHT_KG, USER_HEIGHT_CM, USER_AGE, USER_IS_FEMALE)

# staging accuracy per algo (vs Whoop), over all windows
acc = {}
for nm in STAGERS[1:]:
    acc[nm] = float((PRED[nm] == y).mean()) * 100

# ---- pass 1: per-night Bevel scores + vitals ----
rows = []
for pos, i in enumerate(order):
    m = nid == i; t = ts[m]; o = np.argsort(t); t = t[o]
    date = dates[i]; w = ds.get(date, {}).get("whoop", {}); ours = ds.get(date, {}).get("ours", {})
    rw = ratios(y[m][o])
    if not rw: continue
    bs_w = bevel_sleep_of(rw)
    ra = ratios(PRED["algo12"][m][o]) if "algo12" in PRED else None
    bs_a = bevel_sleep_of(ra)
    hv, rv, hm, tc = hrv_s[pos], rhr_s[pos], hrm_s[pos], temp_s[pos]
    sc_hrv = scale(hrv_s, pos, GSTD_HRV, 5.0)
    sc_rhr = scale(rhr_s, pos, GSTD_RHR, 2.0)
    bev_rec = None
    if hv and rv:
        bev_rec = bevel_rs.recovery_score(hv, base(hrv_s, pos), rv, base(rhr_s, pos),
                                          sleep_score=bs_w or 50.0,
                                          hrv_scale=sc_hrv, rhr_scale=sc_rhr)
    # nocturnal stress (RE'd Bevel formula): mean HR vs RHR baseline + HRV percentile.
    # hr_baseline_scale = user's own RHR spread (rolling std), like the binary.
    stress = stress_band = None
    if hm and rv:
        hist = [v for v in hrv_s[max(0, pos - 30):pos] if v is not None]
        stress = bevel_stress.stress_score(hm, hv, hr_baseline_offset=rv,
                                           hr_baseline_scale=sc_rhr,
                                           hrv_baseline_distribution=hist)
        stress_band = bevel_stress.stress_band(stress)
    # skin-temp deviation vs personal baseline (°C and °F)
    temp_dev_c = (tc - TEMP_BASE_C) if (tc is not None and TEMP_BASE_C is not None) else None
    temp_dev_f = (temp_dev_c * 9.0 / 5.0) if temp_dev_c is not None else None
    hyps = {nm: segs(PRED[nm][m][o], t) for nm in STAGERS}
    rows.append(dict(date=date, start=int(t[0]), end=int(t[-1]), hyps=hyps, mins=rw["mins"],
                     whoop=w, ours=ours,
                     bevel=dict(sleep_w=bs_w, sleep_a=bs_a, recovery=bev_rec,
                                stress=stress, stress_band=stress_band,
                                hrv=hv, rhr=rv, hr_mean=hm,
                                temp_c=tc, temp_dev_c=temp_dev_c, temp_dev_f=temp_dev_f,
                                tdee=TDEE),
                     agree={nm: float((PRED[nm][m][o] == y[m][o]).mean()) * 100 for nm in STAGERS[1:]}))

# ---- pass 2: Energy Bank + Cardio Load (need chronological series) ----
rec_series = [r["bevel"]["recovery"] for r in rows]
# daily training load: Whoop strain (real), fallback our algo4 strain
load_series = [(r["whoop"].get("strain") if r["whoop"].get("strain") is not None
                else r["ours"].get("strain")) for r in rows]
# energy: charge from recovery (rec/100*20/day), drain from strain (load*2/day)
charge = [(v / 100.0 * 20.0) if v is not None else 8.0 for v in rec_series]
drain = [(v * 2.0) if v is not None else 16.0 for v in load_series]
typ = [70.0] * len(rows)
energy = bevel_energy.simulate_energy_series(typ, charge, drain, start_value=70.0)
for j, r in enumerate(rows):
    r["bevel"]["energy"] = round(energy[j], 1)
    past_load = [v for v in load_series[:j + 1] if v is not None]
    if len(past_load) >= 3:
        cl = bevel_fitness.cardio_load(past_load)
        r["bevel"]["cardio"] = dict(atl=round(cl["atl"], 1), ctl=round(cl["ctl"], 1),
                                    ratio=round(cl["ratio"], 2), status=cl["status"])
    else:
        r["bevel"]["cardio"] = None

nights = rows
out = dict(stagers=STAGERS, acc=acc, nights=nights,
           meta=dict(tdee=TDEE, temp_base_c=TEMP_BASE_C, temp_base_f_bevel=TEMP_BASE_F_BEVEL,
                     profile=f"{USER_WEIGHT_KG:.0f}kg/{USER_HEIGHT_CM:.0f}cm/{'F' if USER_IS_FEMALE else 'M'}/{USER_AGE}y"))
json.dump(out, open(HERE / "unified_data.json", "w"))
print(f"built {len(nights)} nights, stagers={STAGERS}, acc={ {k:round(v,1) for k,v in acc.items()} }")
