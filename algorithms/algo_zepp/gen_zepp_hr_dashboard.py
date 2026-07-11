"""Render zepp_hr_dashboard.html from zepp_hr_eval_results.json (the REAL Zepp HR
stager run on Whoop nights). Shows aggregate accuracy/kappa, per-stage P/R, confusion,
config sweep (activity/rem sensitivity), and per-night table. Honest comparison vs algo12."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "zepp_hr_dashboard.html"
res = json.load(open(HERE / "zepp_hr_eval_results.json"))

# Config sweep measured 2026-06-25 (same 76 nights, 37891 minutes):
SWEEP = [
    {"cfg": "gyro-activity, REM-on (canonical)", "acc": res["overall_acc"], "kappa": res["kappa"],
     "note": "Deep suppressed by activity gate; REM over-predicted"},
    {"cfg": "gyro-activity, REM-off", "acc": 48.7, "kappa": -0.001,
     "note": "Collapses to ~all-Light (Light recall 99.6%)"},
    {"cfg": "activity=0, REM-on", "acc": 34.7, "kappa": 0.041,
     "note": "Deep fires (recall 28%) but over-fires; Light collapses"},
]
stages = res["stages"]
conf = res["confusion"]
pr = res["per_stage"]

rows = "".join(
    f"<tr><td>{n['date']}</td><td>{n['overlap']}</td><td>{n['acc']}%</td><td>{n['kappa']:+.2f}</td>"
    f"<td>{n['gt']['deep']}/{n['gt']['light']}/{n['gt']['rem']}/{n['gt']['awake']}</td>"
    f"<td>{n['zepp']['deep']}/{n['zepp']['light']}/{n['zepp']['rem']}/{n['zepp']['awake']}</td></tr>"
    for n in sorted(res["per_night"], key=lambda x: x["date"]))

confhdr = "".join(f"<th>{s}</th>" for s in stages)
confrows = ""
for i, s in enumerate(stages):
    tot = sum(conf[i])
    rec = round(conf[i][i] / tot * 100) if tot else 0
    cells = "".join(f"<td style='{'color:#44cf6c;font-weight:700' if i==j else ''}'>{conf[i][j]}</td>"
                    for j in range(4))
    confrows += f"<tr><th>{s}</th>{cells}<td>{rec}%</td></tr>"

prrows = "".join(
    f"<tr><td>{s}</td><td>{pr[s]['recall']*100:.1f}%</td><td>{pr[s]['precision']*100:.1f}%</td>"
    f"<td>{pr[s]['support']}</td></tr>" for s in stages)

sweeprows = "".join(
    f"<tr><td style='text-align:left'>{c['cfg']}</td><td>{c['acc']}%</td><td>{c['kappa']:+.3f}</td>"
    f"<td style='text-align:left;color:#999'>{c['note']}</td></tr>" for c in SWEEP)

html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Whoop vs Zepp HR-stager</title><style>
body{{background:#0a0a0a;color:#e0e0e0;font-family:-apple-system,sans-serif;max-width:1000px;margin:0 auto;padding:16px}}
h1{{text-align:center;letter-spacing:2px;font-size:18px}}h1 .g{{color:#44cf6c}}h1 .z{{color:#5b8def}}
.sub{{text-align:center;color:#777;font-size:11px;margin-bottom:16px}}
.sr{{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin-bottom:16px}}
.st{{background:#141414;border:1px solid #222;border-radius:10px;padding:12px 18px;min-width:110px;text-align:center}}
.st .v{{font-size:24px;font-weight:700}}.st .l{{font-size:9px;text-transform:uppercase;color:#777;margin-top:3px}}
.bad{{color:#e74c3c}}.ok{{color:#f5c542}}.good{{color:#44cf6c}}
.card{{background:#141414;border:1px solid #222;border-radius:12px;padding:14px;margin-bottom:12px}}
.card h2{{font-size:10px;text-transform:uppercase;letter-spacing:1.5px;color:#777;margin-bottom:10px}}
table{{width:100%;border-collapse:collapse;font-size:11px}}
th{{font-size:9px;text-transform:uppercase;color:#777;padding:5px;border-bottom:1px solid #222}}
td{{padding:4px 5px;border-bottom:1px solid #1a1a1a;text-align:center}}
.note{{font-size:11px;color:#999;line-height:1.6}}
</style></head><body>
<h1><span class="g">WHOOP</span> vs <span class="z">ZEPP</span> HR-stager</h1>
<div class="sub">REAL HeartRateClass::sleep_stage (libdataProcess 02.13.14) computing Deep/Light/REM
from Whoop per-minute HR · {res['n_nights']} nights · {res['scored_minutes']} scored minutes · minute resolution</div>
<div class="sr">
<div class="st"><div class="v bad">{res['overall_acc']}%</div><div class="l">Zepp 4-stage acc</div></div>
<div class="st"><div class="v bad">{res['kappa']}</div><div class="l">Cohen's κ</div></div>
<div class="st"><div class="v good">76.9%</div><div class="l">algo12 (ours)</div></div>
<div class="st"><div class="v ok">48.9%</div><div class="l">all-Light baseline</div></div>
</div>
<div class="card"><h2>Verdict</h2><div class="note">
The Zepp HR stager <b>genuinely computes</b> stages from HR (proven separately), but on Whoop data it scores
<b>{res['overall_acc']}% (κ={res['kappa']})</b> — barely above the 48.9% all-Light baseline and far below our algo12 (76.9%). Why:
<br>• <b>Awake never emitted</b> (recall 0%): the HR stager only outputs Deep/Light/REM; awake/onset is detected by the
upstream section logic that does not engage on Whoop input (no firmware byte0 / collapsed onset).
<br>• <b>Deep barely fires</b> (recall 0.2% with gyro-activity): the deep detector is gated on the activity byte, and
Whoop's gyro-derived activity scale ≠ Zepp's native accelerometer activity. Zeroing activity makes Deep fire (28%) but
over-fires and tanks Light → 34.7%. No good operating point.
<br>• <b>REM over-predicted</b> (recall 48%, precision 37%).
<br>Conclusion: the algorithm transfers poorly to Whoop sensors — it is tuned for Zepp's own activity input and upstream
awake/section detection.</div></div>
<div class="card"><h2>Config sweep (same nights)</h2><table>
<tr><th style="text-align:left">config</th><th>acc</th><th>κ</th><th style="text-align:left">note</th></tr>
{sweeprows}</table></div>
<div class="card"><h2>Per-stage (canonical: gyro-activity, REM-on)</h2><table>
<tr><th>stage</th><th>recall</th><th>precision</th><th>support(min)</th></tr>{prrows}</table></div>
<div class="card"><h2>Confusion (rows=Whoop GT, cols=Zepp pred)</h2><table>
<tr><th></th>{confhdr}<th>recall</th></tr>{confrows}</table></div>
<div class="card"><h2>Per-night ({res['n_nights']} nights)</h2><table>
<tr><th>date</th><th>overlap</th><th>acc</th><th>κ</th><th>GT D/L/R/A</th><th>Zepp D/L/R/A</th></tr>
{rows}</table></div>
</body></html>"""
OUT.write_text(html)
print(f"dashboard -> {OUT}")
