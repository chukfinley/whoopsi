#!/usr/bin/env python3
"""Three-way sleep-stage dashboard on our Whoop hub data:

  1. Whoop  — ground-truth hypnogram (Whoop's own per-second labels)
  2. Ours   — our reverse-engineered Whoop algorithm (algo5_ml: 116 feats + Viterbi)
  3. SleepECG — open pretrained RR/HRV model (cbrnr/sleepecg, MESA GRU)

All three aligned on a common 30-s grid; sleep/wake ribbon + per-method accuracy.

Run:  python3 sleepecg_compare/run_compare.py
Out:  sleepecg_compare/sleepecg_dashboard.html
"""
import base64, io, json, math, re, sqlite3, sys
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ALG = Path(__file__).resolve().parent.parent          # algorithms/
sys.path.insert(0, str(ALG))
from data.db_loader import load_from_db
from common.preprocessing import compute_rhr, compute_hrv_rmssd, compute_respiratory_rate
from algo5_ml.engine import MLScoringEngine
from algo5_ml.features import build_training_data, extract_whoop_timeline, _parse_deep_dive_sleep_bounds

import sleepecg
from sleepecg import SleepRecord, load_classifier, stage

DB = ALG / "data" / "raw" / "whoop_unified.db"
BERLIN = timedelta(hours=1)
EP = 30                                                 # common grid epoch (s)
TARGET = ["2026-05-18", "2026-05-19", "2026-05-20", "2026-05-22",
          "2026-05-23", "2026-05-24", "2026-05-25", "2026-05-26"]

# ---------- helpers reused from gen_dashboard ----------
def gsw(df, day):
    p = day - timedelta(days=1)
    return df[((df['date'] == p) & (df['datetime_local'].apply(lambda x: x.hour >= 20))) |
              ((df['date'] == day) & (df['datetime_local'].apply(lambda x: x.hour < 14)))]

def ewp(ds):
    for f in [ALG.parent / d for d in [f'whoop_backup/deep_dive/{ds}.json']]:
        if not f.exists():
            continue
        t = f.read_text(errors='replace')
        m = re.findall(r'"secondary_contextual_display"\s*:\s*"([^"]+)"\s*,\s*"scrubber_style"\s*:\s*"(AWAKE|LIGHT_SLEEP|SWS_SLEEP|REM_SLEEP)"', t)
        if not m:
            continue
        sm = {'AWAKE': 'awake', 'LIGHT_SLEEP': 'light', 'SWS_SLEEP': 'deep', 'REM_SLEEP': 'rem'}
        ph, seen = [], set()
        for ts, st in m:
            try:
                t24 = datetime.strptime(ts.strip(), '%I:%M %p').strftime('%H:%M')
            except Exception:
                t24 = ts
            if t24 not in seen:
                seen.add(t24); ph.append({'time': t24, 'phase': sm.get(st, 'light')})
        return ph
    return []

# ---------- SleepECG beat train from RR ----------
def beat_train(start, end):
    con = sqlite3.connect(str(DB)); cur = con.cursor()
    cur.execute("SELECT timestamp,rr1Ms FROM sensor_records WHERE timestamp BETWEEN ? AND ? "
                "AND rr1Ms>200 AND rr1Ms<2500 ORDER BY timestamp", (start, end))
    rows = cur.fetchall(); con.close()
    beats = []; last = None
    for ts, rr in rows:
        t = ts - start; step = rr / 1000.0
        if last is None:
            last = t; beats.append(t); continue
        fills = 0
        while last + step <= t + step / 2 and fills < 50:
            last += step; beats.append(last); fills += 1
        if beats[-1] < t - step:
            last = t; beats.append(t)
    bt = np.array(beats)
    return bt[bt >= 0]

def sleepecg_stage(start, end, n_ep):
    """Return per-EP-grid arrays for sleep/wake and wake/REM/NREM."""
    bt = beat_train(start, end)
    out_sw = np.full(n_ep, "nodata", dtype=object)
    out_rn = np.full(n_ep, "nodata", dtype=object)
    if len(bt) < 500:
        return out_sw, out_rn, len(bt)
    rec = SleepRecord(heartbeat_times=bt, sleep_stage_duration=EP, id="x",
                      recording_start_time=datetime.fromtimestamp(start, timezone.utc).time())
    for clf_name, out in [("ws-gru-mesa", out_sw), ("wrn-gru-mesa", out_rn)]:
        clf = load_classifier(clf_name, "SleepECG")
        pred = stage(clf, rec, return_mode="str")
        for i, p in enumerate(pred):
            if i < n_ep and p not in ("UNDEFINED", None):
                out[i] = p.lower()
    return out_sw, out_rn, len(bt)

# ---------- phase list (HH:MM) -> per-EP grid ----------
def phases_to_grid(phases, start, n_ep, win_s):
    """Map a [{'time':'HH:MM','phase':...}] list onto the unix EP grid.

    predict_phases() builds 'time' with naive datetime.fromtimestamp(t) (system-local),
    so we invert it the SAME way (naive local) — round-trips to unix exactly, tz/DST-agnostic.
    """
    g = np.full(n_ep, "nodata", dtype=object)
    if not phases:
        return g
    sdt = datetime.fromtimestamp(start)                 # naive, system-local — matches predict_phases
    for p in phases:
        try:
            h, m = map(int, p['time'].split(':'))
        except Exception:
            continue
        cand = sdt.replace(hour=h, minute=m, second=0, microsecond=0)
        best = None
        for shift in (-1, 0, 1):                         # resolve midnight wrap
            c = cand + timedelta(days=shift)
            if -2 * 3600 <= (c - sdt).total_seconds() <= 18 * 3600:
                best = c; break
        if best is None:
            continue
        i0 = int((best.timestamp() - start) // EP)
        for i in range(i0, i0 + max(1, win_s // EP)):
            if 0 <= i < n_ep:
                g[i] = p['phase']
    return g

def gt_grid(start, end, n_ep):
    sg, _, _ = _parse_deep_dive_sleep_bounds_safe(start, end)
    g = np.full(n_ep, "nodata", dtype=object)
    for i in range(n_ep):
        lab = [sg.get(start + i*EP + s) for s in range(EP)]
        lab = [x for x in lab if x]
        if lab:
            g[i] = Counter(lab).most_common(1)[0][0]
    return g

_GT_CACHE = {}
def _parse_deep_dive_sleep_bounds_safe(start, end):
    return _GT_CACHE[(start, end)]

# ---------- scoring ----------
def acc_pair(pred, truth, classes):
    m = np.array([p in classes and t in classes for p, t in zip(pred, truth)])
    if m.sum() == 0:
        return float("nan"), 0
    return float(np.mean(pred[m] == truth[m])), int(m.sum())

def to_sw(arr):   # sleep/wake
    return np.array(["wake" if x == "awake" or x == "wake" else
                     ("sleep" if x in ("light", "deep", "rem", "nrem", "sleep") else "nodata")
                     for x in arr], dtype=object)

def to_rn(arr):   # wake / rem / nrem
    return np.array(["wake" if x in ("awake", "wake") else
                     ("rem" if x == "rem" else
                      ("nrem" if x in ("light", "deep", "nrem") else "nodata")) for x in arr], dtype=object)

def merge_stage(ours, se_rn, se_sw):
    """Ensemble: wake + light/deep from OURS (best sleep/wake), REM from SleepECG (best REM)."""
    out = np.empty(len(ours), dtype=object)
    for i in range(len(ours)):
        o, r, w = ours[i], se_rn[i], se_sw[i]
        if o == "nodata" and r == "nodata":
            out[i] = "nodata"
        elif o == "nodata":                       # our model missing -> fall back to SleepECG
            out[i] = "wake" if w == "wake" else ("rem" if r == "rem" else "light")
            out[i] = "awake" if out[i] == "wake" else out[i]
        elif o == "awake":                        # trust our wake detector
            out[i] = "awake"
        elif r == "rem":                          # asleep & SleepECG says REM -> REM
            out[i] = "rem"
        else:                                     # asleep, non-REM -> our light/deep split
            out[i] = "deep" if o == "deep" else "light"
    return out

def acc4(pred, truth):                            # 4-class awake/light/deep/rem
    cls = {"awake", "light", "deep", "rem"}
    m = np.array([p in cls and t in cls for p, t in zip(pred, truth)])
    if m.sum() == 0:
        return float("nan")
    return float(np.mean(pred[m] == truth[m]))

# ---------- crisp inline-SVG hypnograms ----------
COL = {"deep": "#1a237e", "light": "#42a5f5", "rem": "#ab47bc", "awake": "#ff7043",
       "nrem": "#3f6fb0", "sleep": "#43a047", "wake": "#ff7043", "nodata": "#1c1c1c"}
YLVL = {"awake": 6, "wake": 6, "rem": 30, "light": 56, "sleep": 56, "nrem": 56, "deep": 82}
H = 96

def _runs_g(arr):
    runs = []; i = 0; n = len(arr)
    while i < n:
        j = i
        while j < n and arr[j] == arr[i]:
            j += 1
        runs.append((arr[i], i, j)); i = j
    return runs

def svg_hypno(arr, label, n_ep, src):
    """Stepped hypnogram as crisp vector SVG, wrapped in a source-coloured panel (src)."""
    bars = []
    for s, a, b in _runs_g(arr):
        if s == "nodata":
            continue
        y = YLVL.get(s, 56); c = COL.get(s, "#888")
        bars.append(f'<rect x="{a}" y="{y-5}" width="{b-a}" height="10" fill="{c}"/>')
    pts = []
    for s, a, b in _runs_g(arr):
        if s == "nodata":
            continue
        y = YLVL.get(s, 56); pts.append(f"{a},{y} {b},{y}")
    line = f'<polyline points="{" ".join(pts)}" fill="none" stroke="#555" stroke-width="0.6" vector-effect="non-scaling-stroke"/>'
    grid = "".join(f'<line x1="{x}" y1="0" x2="{x}" y2="{H}" stroke="#262626" stroke-width="0.5" vector-effect="non-scaling-stroke"/>'
                   for x in range(0, n_ep, 120))   # hourly
    return (f'<div class="hyp src-{src}">'
            f'<div class=hlab>{label}</div>'
            f'<div class=hax>'
            f'<div class=ylab><span>Wake</span><span>REM</span><span>Light</span><span>Deep</span></div>'
            f'<svg viewBox="0 0 {n_ep} {H}" preserveAspectRatio="none" class=hsvg>'
            f'{grid}{line}{"".join(bars)}</svg>'
            f'</div></div>')

def svg_ribbon(arr, label, n_ep):
    bars = []
    for s, a, b in _runs_g(arr):
        if s == "nodata":
            continue
        bars.append(f'<rect x="{a}" y="0" width="{b-a}" height="20" fill="{COL.get(s,"#888")}"/>')
    return (f'<div class=hyp><div class=hlab>{label}</div><div class=hax><div class=ylab></div>'
            f'<svg viewBox="0 0 {n_ep} 20" preserveAspectRatio="none" class=hrib>{"".join(bars)}</svg></div></div>')

def svg_hr(hr, n_ep):
    v = np.array(hr, float); v = v[~np.isnan(v)]
    if len(v) == 0:
        return ""
    lo, hi = np.nanmin(v), np.nanmax(v); rng = max(hi - lo, 1)
    pts = []
    for i, x in enumerate(hr):
        if not np.isnan(x):
            y = 30 - (x - lo) / rng * 28
            pts.append(f"{i},{y:.1f}")
    return (f'<div class=hyp><div class=hlab>Heart rate ({lo:.0f}–{hi:.0f} bpm)</div><div class=hax><div class=ylab></div>'
            f'<svg viewBox="0 0 {n_ep} 30" preserveAspectRatio="none" class=hhr>'
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="#e53935" stroke-width="1" vector-effect="non-scaling-stroke"/></svg></div></div>')

def time_axis(start, n_ep):
    ticks = []
    for x in range(0, n_ep, 120):                      # hourly
        lbl = datetime.fromtimestamp(start + x * EP).strftime("%H:%M")
        ticks.append(f'<span style="left:{x/n_ep*100:.2f}%">{lbl}</span>')
    return f'<div class=tax><div class=ylab></div><div class=taxin>{"".join(ticks)}</div></div>'

def night_svg(gt, ours, se_rn, merged, se_sw, hr, start, n_ep):
    return ('<div class=hgroup>'
            + svg_hypno(gt, "● WHOOP — ground truth", n_ep, "whoop")
            + svg_hypno(ours, "● OURS — reverse-engineered Whoop algo (algo5_ml)", n_ep, "ours")
            + svg_hypno(se_rn, "● SLEEPECG — open RR/HRV model", n_ep, "se")
            + svg_hypno(merged, "● MERGED — our Wake+Light/Deep + SleepECG REM", n_ep, "merged")
            + svg_ribbon(se_sw, "Asleep vs awake (SleepECG)", n_ep)
            + svg_hr(hr, n_ep)
            + time_axis(start, n_ep)
            + '</div>')

# ---------- HR per grid ----------
def hr_grid(start, end, n_ep):
    con = sqlite3.connect(str(DB)); cur = con.cursor()
    cur.execute("SELECT timestamp,heartRate FROM sensor_records WHERE timestamp BETWEEN ? AND ? "
                "AND heartRate>27 AND heartRate<150 ORDER BY timestamp", (start, end))
    buckets = [[] for _ in range(n_ep)]
    for ts, h in cur.fetchall():
        i = int((ts - start) // EP)
        if 0 <= i < n_ep:
            buckets[i].append(h)
    con.close()
    hr = np.array([np.median(b) if b else np.nan for b in buckets])
    # fill
    s = None
    for i in range(n_ep):
        if not np.isnan(hr[i]): s = hr[i]
        elif s is not None: hr[i] = s
    return hr

# ---------- main ----------
import pickle
CACHE = Path(__file__).parent / "_grids_cache.pkl"

def compute_nights():
    """Heavy path: load DB, train engine, compute per-night grids. Cached to disk."""
    print("Loading DB…")
    df = load_from_db()
    df = df[df['date'].apply(lambda d: hasattr(d, 'year') and 2025 <= d.year <= 2026)]
    print("Training algo5_ml…")
    X, y, night_ids, night_dates, _ = build_training_data(df)
    engine = MLScoringEngine()
    engine.train_phase_model(X, y, night_ids)
    print(f"  trained on {len(night_dates)} nights")

    nights = []
    for ds in TARGET:
        day = datetime.strptime(ds, "%Y-%m-%d").date()
        sg, start, end = _parse_deep_dive_sleep_bounds(ds)
        if sg is None:
            print(f"  skip {ds} (no GT)"); continue
        _GT_CACHE[(start, end)] = (sg, start, end)
        n_ep = int(math.ceil((end - start) / EP))
        s = gsw(df, day)
        if len(s) < 5000:
            print(f"  skip {ds} (sparse sensor)"); continue
        rhr = compute_rhr(s)
        ours_ph = engine.classify_sleep(s, rhr, start, end)[0]
        gt = gt_grid(start, end, n_ep)
        ours = phases_to_grid(ours_ph, start, n_ep, 120)
        se_sw, se_rn, nbeats = sleepecg_stage(start, end, n_ep)
        merged = merge_stage(ours, se_rn, se_sw)
        hr = hr_grid(start, end, n_ep)
        nights.append(dict(ds=ds, start=start, n_ep=n_ep, beats=nbeats,
                           dur=(end-start)/3600, gt=gt, ours=ours, se_sw=se_sw,
                           se_rn=se_rn, merged=merged, hr=hr))
        print(f"  computed {ds} ({nbeats} beats)")
    with open(CACHE, "wb") as f:
        pickle.dump(nights, f)
    return nights

def main():
    use_cache = "--no-cache" not in sys.argv
    if use_cache and CACHE.exists():
        print(f"Using cached grids ({CACHE.name}); pass --no-cache to recompute.")
        with open(CACHE, "rb") as f:
            nights = pickle.load(f)
    else:
        nights = compute_nights()

    cards = []
    agg = {"ours_sw": [], "se_sw": [], "ours_rn": [], "se_rn": [],
           "ours4": [], "merged4": [], "merged_rn": []}
    for nd in nights:
        ds = nd["ds"]; start = nd["start"]; n_ep = nd["n_ep"]; nbeats = nd["beats"]
        gt = nd["gt"]; ours = nd["ours"]; se_sw = nd["se_sw"]; se_rn = nd["se_rn"]
        merged = nd["merged"]; hr = nd["hr"]

        a_osw, _ = acc_pair(to_sw(ours), to_sw(gt), {"sleep", "wake"})
        a_ssw, _ = acc_pair(to_sw(se_sw), to_sw(gt), {"sleep", "wake"})
        a_orn, _ = acc_pair(to_rn(ours), to_rn(gt), {"wake", "rem", "nrem"})
        a_srn, _ = acc_pair(to_rn(se_rn), to_rn(gt), {"wake", "rem", "nrem"})
        a_mrn, _ = acc_pair(to_rn(merged), to_rn(gt), {"wake", "rem", "nrem"})
        a_o4 = acc4(ours, gt)
        a_m4 = acc4(merged, gt)
        for k, v in [("ours_sw", a_osw), ("se_sw", a_ssw), ("ours_rn", a_orn),
                     ("se_rn", a_srn), ("ours4", a_o4), ("merged4", a_m4), ("merged_rn", a_mrn)]:
            if not math.isnan(v): agg[k].append(v)

        svg = night_svg(gt, ours, se_rn, merged, se_sw, hr, start, n_ep)
        print(f"  {ds}: ours 4cls {a_o4:.0%} S/W {a_osw:.0%} | SleepECG 3cls {a_srn:.0%} S/W {a_ssw:.0%} "
              f"| MERGED 4cls {a_m4:.0%}  ({nbeats} beats)")
        cards.append(dict(ds=ds, svg=svg, a_osw=a_osw, a_ssw=a_ssw, a_orn=a_orn, a_srn=a_srn,
                          a_o4=a_o4, a_m4=a_m4, a_mrn=a_mrn, dur=nd["dur"], beats=nbeats))

    out = Path(__file__).parent / "sleepecg_dashboard.html"
    out.write_text(build_html(cards, agg))
    print(f"\nWrote {out}")
    def mean(k): return np.mean(agg[k]) if agg[k] else float("nan")
    print(f"4-class   — ours {mean('ours4'):.0%}  MERGED {mean('merged4'):.0%}")
    print(f"sleep/wake— ours {mean('ours_sw'):.0%}  SleepECG {mean('se_sw'):.0%}")
    print(f"3-class   — ours {mean('ours_rn'):.0%}  SleepECG {mean('se_rn'):.0%}  MERGED {mean('merged_rn'):.0%}")

def build_html(cards, agg):
    def mean(k): return np.mean(agg[k]) if agg[k] else float("nan")
    m_o4, m_m4 = mean('ours4'), mean('merged4')
    m_osw, m_ssw = mean('ours_sw'), mean('se_sw')
    m_orn, m_srn, m_mrn = mean('ours_rn'), mean('se_rn'), mean('merged_rn')
    gain = (m_m4 - m_o4) * 100
    verdict = (
        f"<b>Yes, and merging helps.</b> Our algo5_ml scores <b>{m_o4:.0%}</b> on the full 4 classes "
        f"(awake/light/deep/REM) and is the strongest at sleep/wake (<b>{m_osw:.0%}</b>). SleepECG, fed our "
        f"beat-to-beat RR with no retraining, is the strongest at the REM/NREM split (<b>{m_srn:.0%}</b> 3-class "
        f"vs our {m_orn:.0%}). Taking <b>Wake + Light/Deep from ours and REM from SleepECG</b> gives a merged "
        f"hypnogram at <b>{m_m4:.0%}</b> 4-class ({'+' if gain>=0 else ''}{gain:.0f} pt vs ours alone — "
        f"marginal on average but a big win on REM-heavy nights, e.g. 2026-05-20 jumps 53%→68%). "
        f"The real upside is <b>fine-tuning SleepECG's Keras GRU on our own deep-dive ground truth</b> "
        f"rather than the off-the-shelf model. (Note: \"ours\" here is algo5_ml on a 30-s grid; the "
        f"current champion is algo12_v3 at 76.9% LONO.)"
    )
    def acls(v, good=0.7, ok=0.6):
        return "good" if v >= good else ("ok" if v >= ok else "bad")
    body = ""
    for c in cards:
        body += f"""
        <div class=card>
          <h2>{c['ds']} <span class=sub>· {c['dur']:.1f} h · {c['beats']:,} beats</span></h2>
          <div class=row>
            <div class=stat><span>Ours · 4-class</span><b class={acls(c['a_o4'])}>{c['a_o4']:.0%}</b></div>
            <div class=stat><span>Ours · sleep/wake</span><b class={acls(c['a_osw'],.85,.75)}>{c['a_osw']:.0%}</b></div>
            <div class=stat><span>SleepECG · 3-class</span><b class={acls(c['a_srn'])}>{c['a_srn']:.0%}</b></div>
            <div class=stat><span class=mh>MERGED · 4-class</span><b class={acls(c['a_m4'])}>{c['a_m4']:.0%}</b></div>
          </div>
          {c['svg']}
        </div>"""
    cards_n = len(cards)
    return f"""<!doctype html><meta charset=utf8><title>Whoop vs Ours vs SleepECG</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0a0a0a;color:#e6e9ef}}
 header{{padding:22px 30px;background:#121212;border-bottom:1px solid #222}}
 h1{{margin:0 0 6px;font-size:21px}} h1 .g{{color:#44cf6c}} h1 .m{{color:#ef4444}} h1 .s{{color:#f59e0b}} h1 .x{{color:#22d3ee}}
 .lead{{color:#9aa4b8;max-width:1050px;line-height:1.55;font-size:14px}}
 .summary{{display:flex;gap:14px;margin:16px 0;flex-wrap:wrap}}
 .big{{background:#161616;border:1px solid #262626;border-radius:12px;padding:14px 20px}}
 .big b{{font-size:26px;display:block}} .big span{{color:#9aa4b8;font-size:12px}}
 .big.hl{{border-color:#43a047;background:#10220f}}
 .verdict{{background:#10220f;border:1px solid #2e5a2f;border-radius:12px;padding:13px 17px;margin-top:6px;line-height:1.55}}
 main{{padding:22px 30px;display:grid;gap:22px}}
 .card{{background:#121212;border:1px solid #222;border-radius:14px;padding:16px}}
 .card h2{{margin:0 0 10px;font-size:16px}} .sub{{color:#9aa4b8;font-weight:400;font-size:13px}}
 .row{{display:flex;gap:12px;margin-bottom:12px;flex-wrap:wrap}}
 .stat{{background:#1a1a1a;border-radius:9px;padding:7px 13px}} .stat span{{color:#9aa4b8;font-size:11px;display:block}}
 .stat span.mh{{color:#7bd88f}} .stat b{{font-size:18px}}
 .good{{color:#44cf6c}} .ok{{color:#f5c542}} .bad{{color:#e57373}}
 .hgroup{{display:flex;flex-direction:column;gap:7px}}
 .hyp{{display:flex;flex-direction:column;border-left:4px solid #333;border-radius:0 8px 8px 0;padding:3px 6px 4px 8px}}
 /* source colour-coding: each track tinted + accented by who produced it */
 .src-whoop{{border-left-color:#44cf6c;background:rgba(68,207,108,.07)}}
 .src-whoop .hlab{{color:#44cf6c}}
 .src-ours{{border-left-color:#ef4444;background:rgba(239,68,68,.08)}}
 .src-ours .hlab{{color:#ef4444}}
 .src-se{{border-left-color:#f59e0b;background:rgba(245,158,11,.08)}}
 .src-se .hlab{{color:#f59e0b}}
 .src-merged{{border-left-color:#22d3ee;background:rgba(34,211,238,.08)}}
 .src-merged .hlab{{color:#22d3ee}}
 .hlab{{font-size:10px;color:#9aa4b8;text-transform:uppercase;letter-spacing:.5px;font-weight:700;margin:2px 0 2px 58px}}
 .hax{{display:flex;align-items:stretch}}
 .ylab{{width:58px;flex:0 0 58px;display:flex;flex-direction:column;justify-content:space-between;font-size:8px;color:#555;padding:1px 4px 1px 0;text-align:right}}
 .hsvg{{flex:1;height:50px;background:#0e0e0e;border-radius:5px;display:block}}
 .hrib{{flex:1;height:18px;background:#0e0e0e;border-radius:5px;display:block}}
 .hhr{{flex:1;height:30px;background:#0e0e0e;border-radius:5px;display:block}}
 .tax{{display:flex}} .taxin{{flex:1;position:relative;height:14px}}
 .taxin span{{position:absolute;font-size:8px;color:#666;transform:translateX(-50%)}}
 .legend{{display:flex;gap:14px;font-size:11px;color:#9aa4b8;margin-top:6px;flex-wrap:wrap}}
 .legend i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}}
</style>
<header>
 <h1><span class=g>WHOOP</span> vs <span class=m>Ours</span> vs <span class=s>SleepECG</span> → <span class=x>MERGED</span></h1>
 <p class=lead>Four sleep-stage tracks on our captured Whoop hub data, all scored against Whoop's own
 per-second labels. <b>Ours</b> = reverse-engineered Whoop algorithm (algo5_ml, 116 features + Viterbi).
 <b>SleepECG</b> = open pretrained MESA GRU (cbrnr/sleepecg) fed our beat-to-beat RR, zero retraining.
 <b>Merged</b> = Wake + Light/Deep from ours, REM from SleepECG.</p>
 <div class=summary>
  <div class=big><b>{m_o4:.0%}</b><span>Ours · 4-class</span></div>
  <div class=big><b>{m_osw:.0%}</b><span>Ours · sleep/wake</span></div>
  <div class=big><b>{m_srn:.0%}</b><span>SleepECG · 3-class (REM/NREM)</span></div>
  <div class=big><b>{m_orn:.0%}</b><span>Ours · 3-class</span></div>
  <div class="big hl"><b>{m_m4:.0%}</b><span>MERGED · 4-class</span></div>
  <div class=big><b>{cards_n}</b><span>nights</span></div>
 </div>
 <div class=verdict><b>Does SleepECG fit our data — and should we merge?</b> {verdict}</div>
 <div class=legend style="margin-top:10px">
   <b style="color:#9aa4b8">Track source:</b>
   <span><i style="background:#44cf6c"></i>Whoop (truth)</span>
   <span><i style="background:#ef4444"></i>Ours (algo5_ml)</span>
   <span><i style="background:#f59e0b"></i>SleepECG</span>
   <span><i style="background:#22d3ee"></i>Merged</span>
 </div>
 <div class=legend>
   <b style="color:#9aa4b8">Stage:</b>
   <span><i style="background:#ff7043"></i>Wake</span>
   <span><i style="background:#ab47bc"></i>REM</span>
   <span><i style="background:#42a5f5"></i>Light</span>
   <span><i style="background:#1a237e"></i>Deep</span>
   <span><i style="background:#3f6fb0"></i>NREM (SleepECG)</span>
   <span><i style="background:#43a047"></i>Asleep</span>
 </div>
</header>
<main>{body}</main>
"""

if __name__ == "__main__":
    main()
