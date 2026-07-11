#!/usr/bin/env python3
"""Render bevel_compare.html from compare_data.json — Whoop vs algo12 vs Bevel."""
import json
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np

HERE = Path(__file__).resolve().parent
BERLIN = timezone(timedelta(hours=1))
N = json.load(open(HERE / "compare_data.json"))

COL = {0: "#e2574c", 1: "#5b8def", 2: "#1f3a93", 3: "#9b59b6"}  # Awake Light Deep REM
NAME = {0: "Awake", 1: "Light", 2: "Deep", 3: "REM"}

def hhmm(t):
    return datetime.fromtimestamp(t, BERLIN).strftime("%H:%M")

def hyp_bar(segs, t0, t1):
    span = max(1, t1 - t0)
    cells = []
    for s in segs:
        w = (s["e"] - s["b"]) / span * 100
        # label the longer segments inline with their clock start time
        lab = f'{NAME[s["s"]]}' if w > 7 else ""
        cells.append(f'<div class="seg" style="width:{w:.3f}%;background:{COL[s["s"]]}" '
                     f'title="{NAME[s["s"]]}  {hhmm(s["b"])}–{hhmm(s["e"])}  ({s["min"]:.0f} min)">'
                     f'<span class="sl">{lab}</span></div>')
    return '<div class="hyp">' + "".join(cells) + "</div>"

def time_axis(t0, t1):
    """hour tick marks aligned to the hypnogram span."""
    span = max(1, t1 - t0)
    # first whole hour after t0
    start = datetime.fromtimestamp(t0, BERLIN).replace(minute=0, second=0, microsecond=0)
    if start.timestamp() < t0:
        start = start + timedelta(hours=1)
    ticks = []
    h = start
    while h.timestamp() <= t1:
        left = (h.timestamp() - t0) / span * 100
        ticks.append(f'<span class="tick" style="left:{left:.3f}%">{h.strftime("%H:%M")}</span>')
        h = h + timedelta(hours=1)
    return '<div class="axis">' + "".join(ticks) + "</div>"

def fnum(v, d=0):
    return "—" if v is None else (f"{v:.{d}f}")

def score_cell(label, whoop, bevel, unit=""):
    diff = "" if (whoop is None or bevel is None) else f"<span class='d'>Δ{abs(whoop-bevel):.0f}</span>"
    return (f"<div class='sc'><div class='lbl'>{label}</div>"
            f"<div class='vals'><span class='w'>Whoop {fnum(whoop)}{unit}</span>"
            f"<span class='b'>Bevel {fnum(bevel)}{unit}</span>{diff}</div></div>")

# summary stats
def corr_mae(a, b):
    p = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(p) < 3: return None, None, 0
    x = np.array([q[0] for q in p]); y = np.array([q[1] for q in p])
    return float(np.corrcoef(x, y)[0, 1]), float(np.mean(np.abs(x - y))), len(p)

ws = [n["whoop"].get("sleep_score") for n in N]; bs = [n["bevel"]["sleep_whoopstg"] for n in N]
wr = [n["whoop"].get("recovery") for n in N]; br = [n["bevel"]["recovery"] for n in N]
agree = np.mean([n["agree"] for n in N])
sc_c, sc_m, sc_n = corr_mae(ws, bs)
rc_c, rc_m, rc_n = corr_mae(wr, br)

cards = []
for n in N:
    t0, t1 = n["start"], n["end"]
    hhmm = lambda t: datetime.fromtimestamp(t, BERLIN).strftime("%H:%M")
    w = n["whoop"]; b = n["bevel"]; mw = n["mins_whoop"]
    arch = (f"Light {mw['light']}m · Deep {mw['deep']}m · REM {mw['rem']}m · Awake {mw['awake']}m")
    cards.append(f"""
    <div class="night">
      <div class="nh"><b>{n['date']}</b><span class="meta">{hhmm(t0)}–{hhmm(t1)} · staging agreement {n['agree']:.0f}%</span></div>
      <div class="row"><div class="tag">WHOOP official</div>{hyp_bar(n['whoop_hyp'], t0, t1)}</div>
      <div class="row"><div class="tag">algo12 (ours)</div>{hyp_bar(n['algo12_hyp'], t0, t1)}</div>
      <div class="row"><div class="tag"></div>{time_axis(t0, t1)}</div>
      <div class="arch">{arch}</div>
      <div class="scores">
        <div class='sc'><div class='lbl'>Sleep score</div><div class='vals'>
           <span class='w'>Whoop {fnum(w.get('sleep_score'))}</span>
           <span class='b'>Bevel·Whoop-Stg {fnum(b['sleep_whoopstg'])}</span>
           <span class='b2'>Bevel·algo12-Stg {fnum(b['sleep_algo12stg'])}</span></div></div>
        {score_cell("Recovery", w.get('recovery'), b['recovery'])}
        <div class='sc'><div class='lbl'>Strain</div><div class='vals'>
           <span class='w'>Whoop {fnum(w.get('strain'),1)}</span>
           <span class='b'>Bevel: distribution-relative*</span></div></div>
      </div>
    </div>""")

html = f"""<!doctype html><html><head><meta charset=utf-8><title>Bevel vs Whoop vs algo12</title>
<style>
body{{font:14px/1.4 -apple-system,Segoe UI,Roboto,sans-serif;background:#0d1117;color:#e6edf3;margin:0;padding:24px}}
h1{{font-size:20px;margin:0 0 4px}} .sub{{color:#8b949e;margin-bottom:18px}}
.summary{{display:flex;gap:24px;flex-wrap:wrap;background:#161b22;border:1px solid #30363d;border-radius:10px;padding:16px;margin-bottom:22px}}
.stat{{min-width:150px}} .stat .v{{font-size:22px;font-weight:700}} .stat .k{{color:#8b949e;font-size:12px}}
.legend{{display:flex;gap:14px;margin:10px 0 20px;font-size:12px;color:#8b949e;align-items:center}}
.legend i{{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:4px;vertical-align:-1px}}
.night{{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px 16px;margin-bottom:14px}}
.nh{{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px}} .nh .meta{{color:#8b949e;font-size:12px}}
.row{{display:flex;align-items:center;gap:10px;margin:3px 0}} .tag{{width:120px;color:#8b949e;font-size:12px;text-align:right}}
.hyp{{flex:1;display:flex;height:26px;border-radius:4px;overflow:hidden;border:1px solid #30363d}}
.seg{{height:100%;position:relative;overflow:hidden}}
.seg .sl{{position:absolute;left:3px;top:5px;font-size:9px;color:rgba(255,255,255,.85);white-space:nowrap;pointer-events:none}}
.axis{{flex:1;position:relative;height:16px}}
.axis .tick{{position:absolute;transform:translateX(-50%);font-size:10px;color:#8b949e;top:0}}
.axis .tick:before{{content:"";position:absolute;left:50%;top:-4px;height:4px;border-left:1px solid #30363d}}
.arch{{color:#8b949e;font-size:12px;margin:6px 0 10px 130px}}
.scores{{display:flex;gap:12px;flex-wrap:wrap;margin-left:130px}}
.sc{{background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:8px 12px;min-width:200px}}
.sc .lbl{{font-size:11px;color:#8b949e;text-transform:uppercase;letter-spacing:.5px}}
.sc .vals{{display:flex;gap:10px;align-items:baseline;margin-top:3px}}
.sc .w{{color:#58a6ff;font-weight:600}} .sc .b{{color:#7ee787;font-weight:600}}
.sc .b2{{color:#3fb950;font-weight:600}} .sc .d{{color:#8b949e;font-size:12px}}
.note{{background:#1c2128;border:1px solid #30363d;border-left:3px solid #d29922;border-radius:8px;padding:10px 14px;margin-bottom:18px;font-size:13px;color:#c9d1d9}}
</style></head><body>
<h1>Bevel (reverse-engineered) &nbsp;vs&nbsp; Whoop official &nbsp;vs&nbsp; algo12</h1>
<div class="sub">78 nights. Hypnograms: Whoop ground-truth vs our algo12 prediction. Scores: Whoop official vs the
NEW formulas extracted from the Bevel app binary, fed with each night's own data.</div>
<div class="summary">
  <div class="stat"><div class="v">{sc_c:.2f}</div><div class="k">Sleep score corr (Bevel↔Whoop), MAE {sc_m:.1f}, n={sc_n}</div></div>
  <div class="stat"><div class="v">{rc_c:.2f}</div><div class="k">Recovery corr (Bevel↔Whoop), MAE {rc_m:.1f}, n={rc_n}</div></div>
  <div class="stat"><div class="v">{agree:.0f}%</div><div class="k">algo12 vs Whoop staging agreement (mean)</div></div>
</div>
<div class="note"><b>Warum nur 2 Hypnogramme?</b> Bevel erkennt Schlafphasen <b>nicht selbst</b> — es übernimmt fertiges
Staging von Apple Watch/Oura/Garmin und berechnet daraus nur einen Score 0–100. Es gibt also kein „Bevel-Hypnogramm".
Die 2 Phasen-Linien sind <b>Whoop offiziell</b> (Whoops Sensor-Staging) und <b>algo12</b> (unsere Vorhersage).
Bevels Score wird hier auf <b>beide</b> Stagings angewandt (siehe Sleep-Karte: Bevel·Whoop-Stg vs Bevel·algo12-Stg).</div>
<div class="legend">Stages:
  <span><i style="background:{COL[0]}"></i>Awake</span><span><i style="background:{COL[1]}"></i>Light</span>
  <span><i style="background:{COL[2]}"></i>Deep</span><span><i style="background:{COL[3]}"></i>REM</span>
  &nbsp;|&nbsp; *Bevel strain is a z-score vs your own rolling distribution (no fixed value) — see FINDINGS.md
</div>
{''.join(cards)}
</body></html>"""

out = HERE / "bevel_compare.html"
out.write_text(html)
print("wrote", out, f"({len(html)//1024} KB)")
