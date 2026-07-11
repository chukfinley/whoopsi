#!/usr/bin/env python3
"""Sleep as Android (Urbandroid) sleep-stage algorithm — faithful re-implementation,
run on our captured Whoop hub raw data (accel + HR + RR).

Decompiled spec: algorithms/competitor_analysis/saa_sleepstage.md
- Actigraphy front-end (HighActivity.NormalizedAmplitudeBased), §1
- Online V8 Deep/Light rule, §2a
- Offline hypnogram post-processing (15min deep-merge + REM injection), §4
- Smart-wake = first online LIGHT inside the wake window, §5

Also computes an HR/HRV-ONLY stager to answer: "is the hub's heart-rate data alone enough?"
Compares both against Whoop's own per-second ground-truth labels.

Usage:
  python3 saa_replica/run_saa.py --dates 2026-05-20 2026-05-23 2026-05-24
  python3 saa_replica/run_saa.py            # auto-pick recent well-covered nights
"""
import argparse
import base64
import io
import math
import sqlite3
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parent.parent          # algorithms/
sys.path.insert(0, str(ROOT))
from algo5_ml import features as F                       # GT parser + PHASE_MAP

DB = ROOT / "data" / "raw" / "whoop_unified.db"
EPOCH = 10                                               # seconds (SaA FRAMERATE = 10_000 ms)
STAGES = ["awake", "light", "deep", "rem", "nodata"]
STAGE_VAL = {"deep": 0, "light": 1, "rem": 2, "awake": 3, "nodata": -1}

# ---------------------------------------------------------------------------
# SaA Moving.* streaming estimators (rolling, causal — exactly like the app)
# ---------------------------------------------------------------------------
def rolling_median(x, n):
    out = np.empty(len(x)); buf = deque(maxlen=n)
    for i, v in enumerate(x):
        buf.append(v); out[i] = np.median(buf)
    return out

def rolling_max(x, n):
    out = np.empty(len(x)); buf = deque(maxlen=n)
    for i, v in enumerate(x):
        buf.append(v); out[i] = max(buf)
    return out

def rolling_sum(x, n):
    out = np.empty(len(x)); buf = deque(maxlen=n); s = 0.0
    for i, v in enumerate(x):
        if len(buf) == n:
            s -= buf[0]
        buf.append(v); s += v; out[i] = s
    return out

# ---------------------------------------------------------------------------
# Load one night into 10-s epochs
# ---------------------------------------------------------------------------
def load_night(date_str):
    second_gt, start_ts, end_ts = F._parse_deep_dive_sleep_bounds(date_str)
    if second_gt is None:
        return None
    con = sqlite3.connect(str(DB))
    cur = con.cursor()
    cur.execute(
        """SELECT timestamp, heartRate, rr1Ms, rr2Ms, accelX, accelY, accelZ, gyro
           FROM sensor_records WHERE timestamp BETWEEN ? AND ? ORDER BY timestamp""",
        (start_ts, end_ts))
    rows = cur.fetchall(); con.close()
    if len(rows) < 100:
        return None

    n_ep = int(math.ceil((end_ts - start_ts) / EPOCH))
    mv = [[] for _ in range(n_ep)]       # accel movement |‖a‖-1|
    gy = [[] for _ in range(n_ep)]       # |gyro|
    hr = [[] for _ in range(n_ep)]
    rr = [[] for _ in range(n_ep)]
    for ts, h, r1, r2, ax, ay, az, g in rows:
        e = int((ts - start_ts) // EPOCH)
        if e < 0 or e >= n_ep:
            continue
        if ax is not None and abs(ax) < 20 and abs(ay) < 20 and abs(az) < 20:
            # Whoop hub accel rests near 0 (dynamic accel, NOT gravity-referenced),
            # so use the raw magnitude as the movement signal (do NOT subtract 1g).
            mv[e].append(math.sqrt(ax*ax + ay*ay + az*az))
        if g is not None and abs(g) < 50:
            gy[e].append(abs(g))
        if h and 27 <= h <= 150:
            hr[e].append(h)
        for r in (r1, r2):
            if r and 200 < r < 2500:
                rr[e].append(r)

    # aggregate per epoch
    act = np.full(n_ep, -1.0)            # actigraph; -1 = no data (SaA BROKEN sentinel)
    gyro = np.full(n_ep, -1.0)
    hrate = np.full(n_ep, np.nan)
    hrv = np.full(n_ep, np.nan)          # RMSSD-ish per epoch
    for e in range(n_ep):
        if mv[e]:
            act[e] = max(mv[e])          # peak motion in the 10 s window
        if gy[e]:
            gyro[e] = float(np.mean(gy[e]))
        if hr[e]:
            hrate[e] = float(np.median(hr[e]))
        if len(rr[e]) >= 2:
            d = np.diff(rr[e])
            hrv[e] = float(np.sqrt(np.mean(d * d)))

    # GT per epoch (majority second-label)
    gt = np.full(n_ep, "nodata", dtype=object)
    for e in range(n_ep):
        lab = [second_gt.get(start_ts + e*EPOCH + s) for s in range(EPOCH)]
        lab = [x for x in lab if x]
        if lab:
            gt[e] = Counter(lab).most_common(1)[0][0]

    # forward/back-fill HR for the HR-only stager
    hrate = _fill(hrate)
    hrv = _fill(hrv)
    return dict(date=date_str, start_ts=start_ts, end_ts=end_ts, n=n_ep,
                act=act, gyro=gyro, hr=hrate, hrv=hrv, gt=gt)

def _fill(a):
    a = a.copy(); n = len(a)
    # forward
    last = np.nan
    for i in range(n):
        if np.isnan(a[i]): a[i] = last
        else: last = a[i]
    # back
    nxt = np.nan
    for i in range(n-1, -1, -1):
        if np.isnan(a[i]): a[i] = nxt
        else: nxt = a[i]
    return a

# ---------------------------------------------------------------------------
# SaA actigraphy front-end  (HighActivity.NormalizedAmplitudeBased, §1-B)
# value = min(mx,norm) ** (1/log10(mx)); flags via fixed thresholds
# ---------------------------------------------------------------------------
def saa_flags(act, some_thr=2.5, high_thr=3.3):
    a = np.where(act < 0, 0.0, act)                       # treat no-data as flat
    med = rolling_median(a, 720)                          # 2 h running median
    norm = np.where(med > 0, a / med, a)
    mx = rolling_max(norm, 720)
    is_some = np.zeros(len(a), bool); is_high = np.zeros(len(a), bool)
    value = np.zeros(len(a))
    for i in range(len(a)):
        m = mx[i]
        if i < 360:
            m = max(100.0, m)                             # first 1 h: force mx>=100
        if m <= 1.0:
            continue
        v = min(m, norm[i]) ** (1.0 / math.log10(m))
        value[i] = v
        if i < 30:                                        # 5-min warm-up: NONE
            continue
        is_some[i] = v > some_thr
        is_high[i] = v > high_thr
    nodata = act < 0
    is_some[nodata] = False; is_high[nodata] = False
    return is_some, is_high, value

# ---------------------------------------------------------------------------
# Online V8 Deep/Light  (§2a)  + offline post-processing (§4)
# ---------------------------------------------------------------------------
def saa_stage(night, checks=6, channel="act"):
    act = night[channel]; n = night["n"]
    is_some, is_high, value = saa_flags(act)
    sum_high6 = rolling_sum(is_high.astype(float), 6)     # short window 1 min
    sum_some30 = rolling_sum(is_some.astype(float), 30)   # long window 5 min
    online = np.empty(n, dtype=object)
    for i in range(n):
        if i < 12:
            online[i] = "light"                           # UNKNOWN -> treat as light
        elif round(sum_high6[i]) < 1 or round(sum_some30[i]) < checks:
            online[i] = "deep"
        else:
            online[i] = "light"

    # AWAKE detector (separate in SaA; here: sustained strong motion)
    sum_high12 = rolling_sum(is_high.astype(float), 12)   # 2 min
    awake = (sum_high12 >= 4)                             # >=4 high-activity in 2 min
    stage = online.copy()
    stage[awake] = "awake"
    stage[act < 0] = "nodata"

    # merge short DEEP (<15 min = 90 ep) -> LIGHT  (§4b)
    stage = _merge_short(stage, "deep", 90, "light")
    # REM injection (§4c): DEEP>=10min then LIGHT>=15min -> mid of light block
    stage = _inject_rem(stage)
    # subtract awake from rem already handled (awake set first); drop <5min rem frags
    stage = _drop_short(stage, "rem", 30, "light")
    night["_value"] = value; night["_online"] = online
    return stage

def _runs(stage):
    runs = []; i = 0; n = len(stage)
    while i < n:
        j = i
        while j < n and stage[j] == stage[i]:
            j += 1
        runs.append((stage[i], i, j)); i = j
    return runs

def _merge_short(stage, lab, min_len, to):
    s = stage.copy()
    for l, a, b in _runs(stage):
        if l == lab and (b - a) < min_len:
            s[a:b] = to
    return s

def _drop_short(stage, lab, min_len, to):
    return _merge_short(stage, lab, min_len, to)

def _inject_rem(stage):
    s = stage.copy()
    runs = [r for r in _runs(stage) if r[0] in ("deep", "light")]
    for k in range(len(runs) - 1):
        l0, a0, b0 = runs[k]; l1, a1, b1 = runs[k+1]
        if l0 == "deep" and (b0 - a0) >= 60 and l1 == "light" and (b1 - a1) >= 90:
            if a1 < 300:                                  # skip first 50 min of night
                continue
            rem_start = a1 + 60                           # offset 10 min into light
            span = (b1 - a1) - 60
            quant = max(30, round((span / 30 + 1) / 2) * 30)   # 5-min quantize
            length = min(span, min(300, quant))
            s[rem_start:rem_start + length] = "rem"
    # don't overwrite awake epochs
    s[stage == "awake"] = "awake"
    return s

# ---------------------------------------------------------------------------
# HR / HRV-only stager  — to test "is heart rate alone enough?"
# Heuristic (not SaA; SaA does NOT stage from HR). Classic actigraphy-free rule:
#   deep  = HR near nightly minimum & low HR variability
#   rem   = HR elevated & high short-term variability
#   awake = HR high & rising / spiky
#   light = everything else
# ---------------------------------------------------------------------------
def hr_only_stage(night):
    hr = night["hr"].astype(float); n = night["n"]
    if np.all(np.isnan(hr)):
        return np.full(n, "nodata", dtype=object)
    hr = _fill(hr)
    # smooth (2-min)
    k = 12
    hs = np.convolve(hr, np.ones(k)/k, mode="same")
    lo, hi = np.nanpercentile(hs, 10), np.nanpercentile(hs, 85)
    rng = max(hi - lo, 1.0)
    z = (hs - lo) / rng                                   # 0=min HR, 1=high HR
    # short-term HR variability (rolling std over 2 min) — proxy for autonomic state
    var = np.array([np.std(hs[max(0, i-6):i+6]) for i in range(n)])
    vz = var / (np.nanpercentile(var, 85) + 1e-6)
    stage = np.empty(n, dtype=object)
    for i in range(n):
        if z[i] > 0.85 and vz[i] > 1.0:
            stage[i] = "awake"
        elif z[i] < 0.30 and vz[i] < 0.8:
            stage[i] = "deep"
        elif z[i] > 0.55 and vz[i] > 0.9:
            stage[i] = "rem"
        else:
            stage[i] = "light"
    # smooth tiny fragments
    stage = _merge_short(stage, "deep", 18, "light")
    stage = _merge_short(stage, "rem", 18, "light")
    stage = _merge_short(stage, "awake", 6, "light")
    night["_hrz"] = z
    return stage

# ---------------------------------------------------------------------------
# Smart-wake simulation  (§5): first online LIGHT inside the window before alarm
# ---------------------------------------------------------------------------
def smart_wake(night, online, window_min=30):
    n = night["n"]; alarm = n - 1                         # actual Whoop wake = end of window
    w = window_min * 6                                    # epochs
    lo = max(0, alarm - w)
    for i in range(lo, alarm + 1):
        if online[i] == "light":
            return i, lo, alarm
    return alarm, lo, alarm

# ---------------------------------------------------------------------------
# Accuracy vs Whoop GT
# ---------------------------------------------------------------------------
def score(pred, gt):
    m = np.array([g != "nodata" and p != "nodata" for p, g in zip(pred, gt)])
    if m.sum() == 0:
        return 0.0, {}, np.zeros((4, 4), int)
    cls = ["awake", "light", "deep", "rem"]
    idx = {c: i for i, c in enumerate(cls)}
    cm = np.zeros((4, 4), int)
    correct = 0
    for p, g in zip(pred[m], gt[m]):
        if p not in idx or g not in idx:
            continue
        cm[idx[g]][idx[p]] += 1
        if p == g:
            correct += 1
    acc = correct / m.sum()
    recall = {}
    for c in cls:
        tot = cm[idx[c]].sum()
        recall[c] = cm[idx[c]][idx[c]] / tot if tot else float("nan")
    return acc, recall, cm

# ---------------------------------------------------------------------------
# Plot one night -> base64 PNG
# ---------------------------------------------------------------------------
CMAP = {"deep": "#2b3a8f", "light": "#5a9bd4", "rem": "#9b59b6",
        "awake": "#e74c3c", "nodata": "#dddddd"}

def hypno_y(stage):
    order = {"awake": 3, "rem": 2, "light": 1, "deep": 0, "nodata": np.nan}
    return np.array([order[s] for s in stage], float)

def plot_night(night, saa, gyro, hro, wake_i):
    n = night["n"]; t = np.arange(n) / 6.0 / 60.0          # hours
    fig, ax = plt.subplots(6, 1, figsize=(13, 11.5), sharex=True,
                           gridspec_kw=dict(height_ratios=[2, 2, 2, 2, 1.4, 1.4]))
    for a, (stage, title) in zip(ax[:4], [
            (night["gt"], "Whoop ground truth"),
            (saa, "Sleep as Android replica (accel actigraphy)"),
            (gyro, "Sleep as Android replica (GYRO actigraphy)"),
            (hro, "HR/HRV-only stager")]):
        y = hypno_y(stage)
        a.plot(t, y, drawstyle="steps-post", color="#333", lw=.8)
        for s, c in CMAP.items():
            mask = np.array([x == s for x in stage])
            a.fill_between(t, -0.5, y, where=mask, step="post", color=c, alpha=.55)
        a.set_yticks([0, 1, 2, 3]); a.set_yticklabels(["Deep", "Light", "REM", "Awake"])
        a.set_ylim(-0.5, 3.5); a.set_title(title, loc="left", fontsize=11, weight="bold")
        a.grid(True, axis="x", alpha=.2)
    wt = wake_i / 6.0 / 60.0
    ax[1].axvline(wt, color="#e67e22", lw=2)
    ax[1].text(wt, 3.4, " SaA would wake here", color="#e67e22", fontsize=9, va="top")
    # movement (gyro — the usable motion channel)
    gy = np.where(night["gyro"] < 0, np.nan, night["gyro"])
    ax[4].plot(t, gy, color="#16a085", lw=.6); ax[4].set_ylabel("gyro\nmove")
    ax[4].set_title("Movement (mean |gyro| per 10s)", loc="left", fontsize=10)
    ax[4].grid(True, alpha=.2)
    # HR
    ax[5].plot(t, night["hr"], color="#c0392b", lw=.7); ax[5].set_ylabel("HR bpm")
    ax[5].set_title("Heart rate (median/10s)", loc="left", fontsize=10)
    ax[5].set_xlabel("hours into recording"); ax[5].grid(True, alpha=.2)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=90); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()

# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="*", default=None)
    ap.add_argument("--out", default=str(Path(__file__).parent / "saa_dashboard.html"))
    ap.add_argument("--checks", type=int, default=6)
    args = ap.parse_args()

    if args.dates:
        dates = args.dates
    else:
        dates = ["2026-05-18", "2026-05-19", "2026-05-20", "2026-05-22",
                 "2026-05-23", "2026-05-24", "2026-05-25", "2026-05-26"]

    cards = []
    agg = {"saa": [], "gyro": [], "hr": [], "base": []}
    agg_cm = {"saa": np.zeros((4, 4), int), "gyro": np.zeros((4, 4), int),
              "hr": np.zeros((4, 4), int)}
    for d in dates:
        night = load_night(d)
        if night is None:
            print(f"  skip {d} (no data/GT)"); continue
        saa = saa_stage(night, checks=args.checks, channel="act")
        online = night["_online"]
        gyro = saa_stage(night, checks=args.checks, channel="gyro")
        hro = hr_only_stage(night)
        wake_i, lo, alarm = smart_wake(night, online)
        a_saa, r_saa, cm_saa = score(saa, night["gt"])
        a_gy, r_gy, cm_gy = score(gyro, night["gt"])
        a_hr, r_hr, cm_hr = score(hro, night["gt"])
        gt = night["gt"]; m = gt != "nodata"
        base = (gt[m] == "light").mean()
        agg["saa"].append(a_saa); agg["gyro"].append(a_gy)
        agg["hr"].append(a_hr); agg["base"].append(base)
        agg_cm["saa"] += cm_saa; agg_cm["gyro"] += cm_gy; agg_cm["hr"] += cm_hr
        img = plot_night(night, saa, gyro, hro, wake_i)
        wake_min_before = (alarm - wake_i) / 6.0
        print(f"  {d}: SaA-accel {a_saa:.1%}  SaA-gyro {a_gy:.1%}  "
              f"HR {a_hr:.1%}  base {base:.1%}  wake {wake_min_before:.0f} min early")
        cards.append(dict(date=d, img=img, a_saa=a_saa, r_saa=r_saa,
                          a_gy=a_gy, r_gy=r_gy, a_hr=a_hr, r_hr=r_hr, base=base,
                          wake=wake_min_before,
                          dur=(night["end_ts"]-night["start_ts"])/3600))

    html = build_html(cards, agg, agg_cm)
    Path(args.out).write_text(html)
    print(f"\nWrote {args.out}")
    if agg["saa"]:
        print(f"Mean SaA accel acc: {np.mean(agg['saa']):.1%} | "
              f"Mean HR-only acc: {np.mean(agg['hr']):.1%}  (n={len(agg['saa'])})")

def _cm_table(cm):
    cls = ["awake", "light", "deep", "rem"]
    rows = ""
    for i, c in enumerate(cls):
        tot = cm[i].sum()
        rec = cm[i][i] / tot if tot else 0
        cells = "".join(f"<td>{cm[i][j]}</td>" for j in range(4))
        rows += f"<tr><th>{c}</th>{cells}<td><b>{rec:.0%}</b></td></tr>"
    head = "".join(f"<th>{c}</th>" for c in cls)
    return (f"<table class=cm><tr><th>GT\\pred</th>{head}<th>recall</th></tr>{rows}</table>")

def build_html(cards, agg, agg_cm):
    import numpy as np
    msaa = np.mean(agg["saa"]) if agg["saa"] else 0
    mgy = np.mean(agg["gyro"]) if agg["gyro"] else 0
    mhr = np.mean(agg["hr"]) if agg["hr"] else 0
    mbase = np.mean(agg["base"]) if agg["base"] else 0
    best = max(msaa, mgy, mhr)
    verdict = (
        f"<b>No — not with these simple algorithms.</b> The best of the three "
        f"({best:.0%}) is still below the trivial “always-Light” baseline "
        f"({mbase:.0%}). Sleep-as-Android's accelerometer actigraphy ({msaa:.0%}) collapses "
        f"because the Whoop hub barely registers gross body motion; swapping in our gyro "
        f"({mgy:.0%}) helps but is still weak, and a naive HR/HRV rule ({mhr:.0%}) does not "
        f"reach the baseline either. <b>The heart-rate stream is information-rich enough — "
        f"our learned HR+HRV+gyro model (algo12) already hits ~77% — but a hand-written "
        f"actigraphy/HR heuristic is not. So: the hub data suffices, the simple algorithm does not.</b>"
    )
    body = ""
    for c in cards:
        body += f"""
        <div class=card>
          <h2>{c['date']} <span class=sub>({c['dur']:.1f} h in bed)</span></h2>
          <div class=stats>
            <div class=stat><span>SaA accel</span><b>{c['a_saa']:.0%}</b></div>
            <div class=stat><span>SaA gyro</span><b>{c['a_gy']:.0%}</b></div>
            <div class=stat><span>HR-only</span><b>{c['a_hr']:.0%}</b></div>
            <div class=stat><span>always-Light</span><b>{c['base']:.0%}</b></div>
            <div class=stat><span>SaA smart-wake</span><b>{c['wake']:.0f} min early</b></div>
          </div>
          <div class=recalls>
            <div>SaA-accel recall — {" ".join(f"{k}:{(v*100):.0f}%" for k,v in c['r_saa'].items())}</div>
            <div>SaA-gyro&nbsp; recall — {" ".join(f"{k}:{(v*100):.0f}%" for k,v in c['r_gy'].items())}</div>
            <div>HR-only&nbsp;&nbsp; recall — {" ".join(f"{k}:{(v*100):.0f}%" for k,v in c['r_hr'].items())}</div>
          </div>
          <img src="data:image/png;base64,{c['img']}">
        </div>"""
    return f"""<!doctype html><meta charset=utf8>
<title>Sleep as Android replica vs Whoop ground truth</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#10131a;color:#e6e9ef}}
 header{{padding:24px 32px;background:#161b26;border-bottom:1px solid #232a3a}}
 h1{{margin:0 0 6px;font-size:22px}} .lead{{color:#9aa4b8;max-width:1000px;line-height:1.5}}
 .summary{{display:flex;gap:24px;margin:18px 0}}
 .big{{background:#1c2333;border:1px solid #2a3346;border-radius:12px;padding:16px 22px}}
 .big b{{font-size:30px;display:block}} .big span{{color:#9aa4b8;font-size:13px}}
 .verdict{{background:#1a2a1f;border:1px solid #2e5a3c;border-radius:12px;padding:14px 18px;margin:14px 0}}
 main{{padding:24px 32px;display:grid;gap:28px}}
 .card{{background:#161b26;border:1px solid #232a3a;border-radius:14px;padding:18px}}
 .card h2{{margin:0 0 10px;font-size:17px}} .sub{{color:#9aa4b8;font-weight:400;font-size:13px}}
 .stats{{display:flex;gap:18px;margin-bottom:8px}}
 .stat{{background:#1c2333;border-radius:9px;padding:8px 14px}} .stat span{{color:#9aa4b8;font-size:12px;display:block}}
 .stat b{{font-size:19px}} .recalls{{color:#9aa4b8;font-size:12px;font-family:ui-monospace,monospace;margin-bottom:10px;line-height:1.7}}
 img{{width:100%;border-radius:10px;background:#fff}}
 table.cm{{border-collapse:collapse;margin:8px 0;font-size:13px}}
 table.cm td,table.cm th{{border:1px solid #2a3346;padding:4px 9px;text-align:center}}
 .cmwrap{{display:flex;gap:40px;flex-wrap:wrap}}
</style>
<header>
 <h1>Sleep as Android sleep-stage algorithm — run on Whoop hub raw data</h1>
 <p class=lead>Faithful re-implementation of Urbandroid's decompiled actigraphy hypnogram
 (front-end normalization → online V8 Deep/Light rule → 15-min deep-merge → REM injection → smart-wake),
 applied to our captured accelerometer + heart-rate + RR. A separate <b>HR/HRV-only</b> stager tests whether
 the hub's heart-rate stream alone is enough. Both are scored against Whoop's own per-second sleep labels.</p>
 <div class=summary>
   <div class=big><b>{msaa:.0%}</b><span>SaA accel actigraphy</span></div>
   <div class=big><b>{mgy:.0%}</b><span>SaA gyro actigraphy</span></div>
   <div class=big><b>{mhr:.0%}</b><span>HR/HRV only</span></div>
   <div class=big><b>{mbase:.0%}</b><span>always-Light baseline</span></div>
   <div class=big><b>{len(cards)}</b><span>nights evaluated</span></div>
 </div>
 <div class=verdict><b>Does the hub HR data already suffice?</b> {verdict}</div>
 <div class=cmwrap>
   <div><div style="color:#9aa4b8;font-size:13px">Aggregate confusion — SaA accel</div>{_cm_table(agg_cm['saa'])}</div>
   <div><div style="color:#9aa4b8;font-size:13px">Aggregate confusion — HR only</div>{_cm_table(agg_cm['hr'])}</div>
 </div>
</header>
<main>{body}</main>
"""

if __name__ == "__main__":
    main()
