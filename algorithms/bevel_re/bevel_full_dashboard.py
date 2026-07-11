#!/usr/bin/env python3
"""
WHOOP official  vs  BEVEL (reverse-engineered) — ONLY these two. Complete Bevel algorithm.

Part A (per night): Whoop official sleep hypnogram + Whoop-official daily scores vs every
                    Bevel score we can compute from this data (Sleep, Recovery).
Part B (reference): the COMPLETE extracted Bevel algorithm — all 6 formulas with the exact
                    binary-resolved constants (Sleep, Recovery, Strain, TDEE, Temp, EnergyBank),
                    each with a worked example. (Strain/TDEE need step/body inputs not in the
                    Whoop sleep-sensor DB, so they are shown as formula + example, not per-night.)

NOTE (verified from the binary): Bevel does NOT compute sleep stages itself — it imports
Light/Deep/REM from Apple Watch (HealthKit) / Oura / Garmin and only SCORES them. So there is
no "Bevel hypnogram"; the staging line shown is Whoop's own sensor staging.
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
import workout_strain as bevel_strain
import tdee as bevel_tdee
import temp_baseline as bevel_temp
import energy_bank as bevel_energy

BERLIN = timezone(timedelta(hours=1))
USER_AGE = 30
COL = {0: "#e2574c", 1: "#5b8def", 2: "#1f3a93", 3: "#9b59b6"}
NAME = {0: "Awake", 1: "Light", 2: "Deep", 3: "REM"}
hhmm = lambda t: datetime.fromtimestamp(t, BERLIN).strftime("%H:%M")

d = np.load(SEQ / "dataset.npz", allow_pickle=True)
ts = d["timestamps"].astype(np.int64); nid = d["night_ids"].astype(int)
dates = list(d["dates"]); y = d["y"].astype(int); X = d["X"]; fn = list(d["feature_names"])
F = {n: i for i, n in enumerate(fn)}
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

order = sorted(set(nid))
hrv_s, rhr_s = [], []
for i in order:
    m = nid == i
    hv = X[m, F["rmssd"]]; hr = X[m, F["hr_median"]]
    hv = hv[np.isfinite(hv) & (hv > 0)]; hr = hr[np.isfinite(hr) & (hr > 0)]
    hrv_s.append(float(np.median(hv)) if len(hv) else None)
    rhr_s.append(float(np.percentile(hr, 5)) if len(hr) else None)

def base(series, idx, k=14):
    past = [v for v in series[max(0, idx - k):idx] if v is not None]
    return float(np.mean(past)) if past else series[idx]

nights = []
for pos, i in enumerate(order):
    m = nid == i; t = ts[m]; o = np.argsort(t); t = t[o]
    date = dates[i]; w = ds.get(date, {}).get("whoop", {})
    r = ratios(y[m][o])
    if not r: continue
    bs = bevel_sleep.sleep_score(r["asleep_ratio"], None, r["rem_ratio"], r["deep_ratio"],
                                 r["efficiency"], r["continuity"], age=USER_AGE)
    hv, rv = hrv_s[pos], rhr_s[pos]
    br = bevel_rs.recovery_score(hv, base(hrv_s, pos), rv, base(rhr_s, pos),
                                 sleep_score=bs or 50.0) if hv and rv else None
    nights.append(dict(date=date, start=int(t[0]), end=int(t[-1]),
                       hyp=segs(y[m][o], t), mins=r["mins"], ratios={k: r[k] for k in
                       ["asleep_ratio", "rem_ratio", "deep_ratio", "efficiency", "continuity"]},
                       hrv=hv, rhr=rv, hrv_base=base(hrv_s, pos), rhr_base=base(rhr_s, pos),
                       whoop=w, bevel=dict(sleep=bs, recovery=br)))

# correlations
def cm(a, b):
    p = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(p) < 3: return None, None
    x = np.array([q[0] for q in p]); y = np.array([q[1] for q in p])
    return float(np.corrcoef(x, y)[0, 1]), float(np.mean(np.abs(x - y)))
sc = cm([n["whoop"].get("sleep_score") for n in nights], [n["bevel"]["sleep"] for n in nights])
rc = cm([n["whoop"].get("recovery") for n in nights], [n["bevel"]["recovery"] for n in nights])

# worked examples for the formula-only algorithms
ex_strain = bevel_strain.day_strain_score(total_steps=9000, muscular_units=[], cardio_units=[40.0])
ex_tdee = bevel_tdee.compute_tdee(weight_kg=78, height_cm=182, age_years=30, sex="male",
                                  protein_g=[110], carbs_g=[230], fat_g=[80])
ex_temp_m = bevel_temp.default_temperature_baseline_f("male")
ex_temp_f = bevel_temp.default_temperature_baseline_f("female")

json.dump(dict(nights=nights, sc=sc, rc=rc,
               ex=dict(strain=ex_strain, tdee=ex_tdee, temp_m=ex_temp_m, temp_f=ex_temp_f)),
          open(HERE / "bevel_full_data.json", "w"), default=float)
print(f"built {len(nights)} nights; sleep corr={sc[0]:.2f} rec corr={rc[0]:.2f}")
print(f"examples: strain(9000 steps,1 workout TRIMP40)={ex_strain:.1f}  TDEE(78kg/182/30/m)={ex_tdee:.0f}kcal  temp m/f={ex_temp_m}/{ex_temp_f}F")
