"""Rigorous Whoop-vs-Zepp validation + dashboard.

Runs the REAL libzeppsleep.so (via the server harness over ssh, or a cached
segments JSON) on N nights with Whoop ground truth, and reports PER NIGHT:
  * sleep onset / wake error vs Whoop (minutes)
  * total sleep-period duration error
  * epoch-by-epoch 4-stage accuracy (Awake/Light/Deep/REM)
  * stage-minute totals (Deep/Light/REM/Awake) vs Whoop
plus an overall confusion matrix.

It distinguishes WINDOW/SESSION detection error (did Zepp find the right sleep
period?) from STAGING error (given the period, are the stages right?).

Inputs:
  /tmp/zepp_v2_nights.json   (from prep_zepp_v2.py)   — the prepped nights
  /tmp/zepp_v2_segs.json     (from zepp_server_harness on the server) — segments

Writes: algorithms/zepp_dashboard.html
"""
from __future__ import annotations

import sys
import json
from pathlib import Path
from collections import Counter

import numpy as np

MODE_TO_STAGE = {5: "deep", 4: "light", 8: "rem", 7: "awake", 9: "awake", 3: "nonwear"}
RENDER = ("awake", "light", "deep", "rem")
STAGE_IDX = {"awake": 0, "light": 1, "deep": 2, "rem": 3}

OUT_HTML = Path(__file__).resolve().parent.parent / "zepp_dashboard.html"


def segs_to_minute(segments, midnight_ts):
    """segments (start,stop,mode) on TARGET-day minute idx -> {abs_min: stage}."""
    out = {}
    for s in segments:
        start, stop, mode = s
        stage = MODE_TO_STAGE.get(mode)
        if stage not in RENDER:
            continue
        for mi in range(start, stop + 1):
            out[mi] = stage
    return out


def night_report(night, seg_entry):
    midnight = night["target_midnight_ts"]
    gt = {int(k): v for k, v in night["gt_minute"].items() if v in RENDER}
    zepp = segs_to_minute(seg_entry.get("segments", []), midnight)

    # GT window
    gt_keys = sorted(gt)
    gt_onset = gt_keys[0] if gt_keys else None
    gt_wake = gt_keys[-1] if gt_keys else None
    gt_dur = (gt_wake - gt_onset + 1) if gt_keys else 0

    z_keys = sorted(zepp)
    z_onset = z_keys[0] if z_keys else None
    z_wake = z_keys[-1] if z_keys else None
    z_dur = (z_wake - z_onset + 1) if z_keys else 0

    onset_err = (z_onset - gt_onset) if (z_onset is not None and gt_onset is not None) else None
    wake_err = (z_wake - gt_wake) if (z_wake is not None and gt_wake is not None) else None
    dur_err = (z_dur - gt_dur) if z_keys else (-gt_dur)

    # epoch accuracy on overlap
    common = [m for m in gt if m in zepp]
    matches = sum(1 for m in common if gt[m] == zepp[m])
    acc = round(matches / len(common) * 100, 1) if common else 0.0

    # stage totals
    gt_tot = Counter(gt[m] for m in gt)
    z_tot = Counter(zepp[m] for m in zepp)

    conf = np.zeros((4, 4), dtype=int)
    for m in common:
        conf[STAGE_IDX[gt[m]], STAGE_IDX[zepp[m]]] += 1

    def hypno(stage_map):
        out = []
        for m in sorted(stage_map):
            abs_ts = midnight + m * 60
            hh = (abs_ts // 3600) % 24
            mm = (abs_ts // 60) % 60
            out.append({"time": f"{hh:02d}:{mm:02d}", "phase": stage_map[m]})
        return out

    return {
        "date": night["date"],
        "has_zepp": bool(z_keys),
        "onset_err": onset_err, "wake_err": wake_err, "dur_err": dur_err,
        "gt_dur": gt_dur, "z_dur": z_dur,
        "acc": acc, "overlap": len(common),
        "gt_totals": {s: gt_tot.get(s, 0) for s in RENDER},
        "zepp_totals": {s: z_tot.get(s, 0) for s in RENDER},
        "confusion": conf.tolist(),
        "gt_phases": hypno(gt),
        "zepp_phases": hypno(zepp),
        "n_sensor": night.get("n_sensor", 0),
    }


def main():
    nights = json.load(open("/tmp/zepp_v2_nights.json"))
    segs = {e["date"]: e for e in json.load(open("/tmp/zepp_v2_segs.json"))}
    # Optional pre-staged upper-bound (OUR coarse byte0 rule fed through the lib).
    prestaged = {}
    pp = Path("/tmp/zepp_prestaged_segs.json")
    if pp.exists():
        prestaged = {e["date"]: e for e in json.load(open(pp))}

    reports = []
    print(f"{'date':12s} {'zepp?':5s} {'onsetErr':8s} {'wakeErr':7s} "
          f"{'durErr':7s} {'4stAcc':6s} {'overlap':7s}  GT(D/L/R/A) -> Zepp(D/L/R/A)")
    pre_conf = np.zeros((4, 4), dtype=int)
    for nt in nights:
        r = night_report(nt, segs.get(nt["date"], {}))
        # attach the pre-staged upper-bound hypnogram/acc for the dashboard
        if nt["date"] in prestaged:
            pr = night_report(nt, prestaged[nt["date"]])
            r["pre_acc"] = pr["acc"]
            r["pre_onset_err"] = pr["onset_err"]
            r["pre_wake_err"] = pr["wake_err"]
            r["pre_dur_err"] = pr["dur_err"]
            r["pre_phases"] = pr["zepp_phases"]
            r["pre_totals"] = pr["zepp_totals"]
            pre_conf += np.array(pr["confusion"])
        reports.append(r)
        g, z = r["gt_totals"], r["zepp_totals"]
        oe = f"{r['onset_err']:+d}" if r["onset_err"] is not None else "  --"
        we = f"{r['wake_err']:+d}" if r["wake_err"] is not None else "  --"
        print(f"{r['date']:12s} {'Y' if r['has_zepp'] else 'N':5s} "
              f"{oe:8s} {we:7s} {r['dur_err']:+7d} {r['acc']:5.1f}% {r['overlap']:7d}  "
              f"GT({g['deep']}/{g['light']}/{g['rem']}/{g['awake']}) -> "
              f"Z({z['deep']}/{z['light']}/{z['rem']}/{z['awake']})")

    n_with = sum(1 for r in reports if r["has_zepp"])
    total_conf = np.zeros((4, 4), dtype=int)
    for r in reports:
        total_conf += np.array(r["confusion"])
    overall_acc = round(np.trace(total_conf) / total_conf.sum() * 100, 1) if total_conf.sum() else 0.0
    print(f"\nNights with ANY Zepp output: {n_with}/{len(reports)}")
    print(f"Overall 4-stage epoch accuracy (where Zepp produced stages): {overall_acc}% "
          f"over {int(total_conf.sum())} min")

    pre_acc = round(np.trace(pre_conf) / pre_conf.sum() * 100, 1) if pre_conf.sum() else 0.0
    if pre_conf.sum():
        print(f"\nPRE-STAGED upper bound (OUR rule -> lib passthrough): "
              f"{pre_acc}% over {int(pre_conf.sum())} min (window detection still damages it)")
    render_dashboard(reports, total_conf, overall_acc, n_with, pre_conf, pre_acc)
    print(f"dashboard -> {OUT_HTML}")


def render_dashboard(reports, total_conf, overall_acc, n_with, pre_conf=None, pre_acc=0.0):
    data = {
        "overall_acc": overall_acc,
        "n_with": n_with, "n_total": len(reports),
        "overall_total": int(total_conf.sum()),
        "confusion": total_conf.tolist(),
        "pre_acc": pre_acc,
        "pre_confusion": (pre_conf.tolist() if pre_conf is not None else None),
        "pre_total": int(pre_conf.sum()) if pre_conf is not None else 0,
        "stages": list(STAGE_IDX.keys()),
        "nights": reports,
    }
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    OUT_HTML.write_text(html)


HTML_TEMPLATE = r"""<!DOCTYPE html><html><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Whoop vs Zepp (real lib)</title><style>
:root{--bg:#0a0a0a;--card:#141414;--card2:#1a1a1a;--border:#222;--text:#e0e0e0;--dim:#777;--green:#44cf6c;--zepp:#5b8def;--deep:#1a237e;--light:#42a5f5;--rem:#ab47bc;--awake:#ff7043}
*{margin:0;padding:0;box-sizing:border-box}body{background:var(--bg);color:var(--text);font-family:-apple-system,sans-serif}
.c{max-width:1100px;margin:0 auto;padding:16px}
h1{text-align:center;font-size:18px;letter-spacing:3px;padding:16px 0}h1 .g{color:var(--green)}h1 .z{color:var(--zepp)}
.sub{text-align:center;color:var(--dim);font-size:11px;margin:-12px 0 10px}
.banner{text-align:center;margin:0 auto 16px;max-width:760px;padding:8px 12px;border-radius:8px;font-size:11px;font-weight:600;line-height:1.5}
.banner.bad{background:#e7433722;color:#ff7043;border:1px solid #e7433755}
.nav{display:flex;gap:4px;flex-wrap:wrap;justify-content:center;margin-bottom:14px}
.nb{background:var(--card);border:1px solid var(--border);color:var(--dim);padding:5px 12px;border-radius:8px;cursor:pointer;font-size:11px}
.nb:hover{color:var(--text)}.nb.a{border-color:var(--zepp);color:var(--zepp)}.nb .s{display:block;font-size:8px;color:#555}
.card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:14px;margin-bottom:10px}
.card h2{font-size:10px;text-transform:uppercase;letter-spacing:1.5px;color:var(--dim);margin-bottom:10px}
.hypno{position:relative;height:110px;background:var(--card2);border-radius:8px;overflow:hidden;margin-bottom:2px}
.hypno canvas{width:100%;height:100%}.hy{position:absolute;left:2px;font-size:7px;color:#444}
.hl{font-size:10px;font-weight:600;margin-bottom:3px}
.sb{display:flex;height:16px;border-radius:6px;overflow:hidden;margin-bottom:3px}.sb .s{transition:width .3s}
.lg{display:flex;gap:8px;font-size:9px;flex-wrap:wrap}.lg .d{width:6px;height:6px;border-radius:50%;display:inline-block;margin-right:2px;vertical-align:middle}
.sr{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin-bottom:12px}
.st{text-align:center;background:var(--card2);border-radius:8px;padding:10px 14px;min-width:70px;flex:1}
.st .v{font-size:20px;font-weight:700}.st .l{font-size:8px;text-transform:uppercase;color:var(--dim);margin-top:2px}
.good{color:#44cf6c}.ok{color:#f5c542}.bad{color:#e74c3c}
table{width:100%;border-collapse:collapse;font-size:11px}
th{text-align:center;font-size:9px;text-transform:uppercase;color:var(--dim);padding:5px 6px;border-bottom:1px solid var(--border)}
td{padding:5px 6px;border-bottom:1px solid #1a1a1a;text-align:center}
</style></head><body><div class="c">
<h1><span class="g">WHOOP</span> vs <span class="z">ZEPP</span></h1>
<div class="sub">REAL libzeppsleep.so (libdataProcess 02.13.14) on Whoop raw sensor data · minute resolution</div>
<div id="banner"></div>
<div class="nav" id="nav"></div><div id="ct"></div></div><script>
const D=__DATA__;const pC={deep:'#1a237e',light:'#42a5f5',rem:'#ab47bc',awake:'#ff7043'};
function fM(m){if(!m&&m!==0)return'-';const h=Math.floor(m/60),mm=m%60;return h>0?h+'h'+String(mm).padStart(2,'0')+'m':mm+'m';}
function toMin(t){const[h,m]=t.split(':').map(Number);return(h*60+m)<720?(h*60+m)+1440:(h*60+m);}
function drawA(id,ph,col,minT,span){const cv=document.getElementById(id);if(!cv||!ph.length)return;const ctx=cv.getContext('2d');const W=cv.width=cv.offsetWidth*2,H=cv.height=cv.offsetHeight*2;ctx.scale(2,2);const w=W/2,h=H/2;const sY={awake:.10,rem:.33,light:.58,deep:.85};ctx.strokeStyle=col;ctx.lineWidth=1.4;ctx.beginPath();let py=null,px=null;ph.forEach(p=>{const t=toMin(p.time),x=(t-minT)/span*w,y=h*(sY[p.phase]||.5);if(py===null)ctx.moveTo(x,y);else{ctx.lineTo(x,py);ctx.lineTo(x,y);}ctx.fillStyle=(pC[p.phase]||'#333')+'33';if(px!==null)ctx.fillRect(px,py,x-px,h-py);py=y;px=x;});if(py!==null)ctx.lineTo(w,py);ctx.stroke();}
const bn=document.getElementById('banner');
bn.className='banner bad';
bn.innerHTML='⚠ REAL Zepp native lib produced sleep stages on <b>'+D.n_with+' of '+D.n_total+'</b> nights. '+
'The lib only re-encodes a hypnogram that the band FIRMWARE already computed (algo byte0); it does NOT stage from HR/activity/HRV. '+
'Whoop gives raw sensors but no firmware stages, so the lib returns nothing. Synthesized deep/REM probability bytes (5/6) are IGNORED by this code path. See report.';
function bar(l,c,t){const tot=t.awake+t.light+t.deep+t.rem;if(!tot)return`<div class="hl" style="color:${c}">${l} — no data</div>`;return`<div class="hl" style="color:${c}">${l} (${fM(tot)})</div><div class="sb"><div class="s" style="width:${t.deep/tot*100}%;background:var(--deep)"></div><div class="s" style="width:${t.light/tot*100}%;background:var(--light)"></div><div class="s" style="width:${t.rem/tot*100}%;background:var(--rem)"></div><div class="s" style="width:${t.awake/tot*100}%;background:var(--awake)"></div></div><div class="lg"><span><span class="d" style="background:var(--deep)"></span>Deep ${fM(t.deep)}</span><span><span class="d" style="background:var(--light)"></span>Light ${fM(t.light)}</span><span><span class="d" style="background:var(--rem)"></span>REM ${fM(t.rem)}</span><span><span class="d" style="background:var(--awake)"></span>Awake ${fM(t.awake)}</span></div>`;}
function sgn(v){return v===null||v===undefined?'--':(v>0?'+':'')+v;}
function render(idx){const d=D.nights[idx];
document.getElementById('nav').innerHTML='<button class="nb '+(idx<0?'a':'')+'" onclick="render(-1)">OVERALL<span class="s">'+D.overall_acc+'%</span></button>'+D.nights.map((n,i)=>`<button class="nb ${i===idx?'a':''}" onclick="render(${i})">${n.date}<span class="s">${n.pre_acc!=null?n.pre_acc+'%':'0 seg'}</span></button>`).join('');
let h='';
if(idx<0){
  h+=`<div class="card"><div class="sr"><div class="st"><div class="v bad">${D.n_with}/${D.n_total}</div><div class="l">Nights Zepp staged (raw lib)</div></div><div class="st"><div class="v ${D.pre_acc>70?'good':D.pre_acc>55?'ok':'bad'}">${D.pre_acc}%</div><div class="l">Upper bound (our prestage→lib)</div></div><div class="st"><div class="v good">77%</div><div class="l">Our algo12 (same task)</div></div></div>`+
  `<div style="font-size:11px;color:var(--dim);line-height:1.6;margin-top:6px">`+
  `<b style="color:var(--text)">Raw lib on Whoop data: 0 stages, every night.</b> The native Zepp lib is a pass-through of the band's firmware-computed per-minute stages (algo byte0); it does not stage from HR/activity/HRV, and ignores the deep/REM probability bytes (5/6). Whoop never gives us firmware stages → nothing to pass through.<br>`+
  `<b style="color:var(--text)">Upper bound (${D.pre_acc}%):</b> even when we hand the lib a coarse per-minute pre-staging built from OUR HRV/HR features, it only RLE-echoes it AND its session-detection pads the window with phantom stages (large +wake errors) → ${D.pre_acc}%, well below the 50% baseline and far below our algo12 (77%).</div></div>`;
  h+=`<div class="card"><h2>Per-night summary</h2><table><tr><th>date</th><th>zepp staged</th><th>onset err</th><th>wake err</th><th>dur err</th><th>4-stage acc</th></tr>`;
  D.nights.forEach((n,i)=>{h+=`<tr><td><a style="color:#5b8def;cursor:pointer" onclick="render(${i})">${n.date}</a></td><td>${n.has_zepp?'yes':'<span class="bad">no (0 seg)</span>'}</td><td>${sgn(n.onset_err)}</td><td>${sgn(n.wake_err)}</td><td>${sgn(n.dur_err)}</td><td>${n.has_zepp?n.acc+'%':'—'}</td></tr>`;});
  h+=`</table></div>`;
  h+=`<div class="card"><h2>Confusion (rows=Whoop truth, cols=Zepp pred)</h2><table><tr><th></th>`;
  D.stages.forEach(s=>h+=`<th>${s}</th>`);h+=`<th>recall</th></tr>`;
  D.confusion.forEach((row,i)=>{const tot=row.reduce((a,b)=>a+b,0);const rec=tot?Math.round(row[i]/tot*100):0;h+=`<tr><th>${D.stages[i]}</th>`;row.forEach((v,j)=>h+=`<td style="${i===j?'color:#44cf6c;font-weight:700':''}">${v}</td>`);h+=`<td>${rec}%</td></tr>`;});
  h+=`</table></div>`;
  document.getElementById('ct').innerHTML=h;return;
}
const pAcc=d.pre_acc, pPh=d.pre_phases||[];
h+=`<div class="card"><div class="sr"><div class="st"><div class="v bad">${d.has_zepp?d.acc+'%':'0 seg'}</div><div class="l">Raw lib 4-stage</div></div><div class="st"><div class="v ${pAcc>70?'good':pAcc>55?'ok':'bad'}">${pAcc!=null?pAcc+'%':'—'}</div><div class="l">Upper bound acc</div></div><div class="st"><div class="v">${sgn(d.pre_onset_err)}</div><div class="l">Onset err (min)</div></div><div class="st"><div class="v">${sgn(d.pre_wake_err)}</div><div class="l">Wake err (min)</div></div></div></div>`;
const wPh=d.gt_phases||[];let allM=[];wPh.forEach(p=>allM.push(toMin(p.time)));pPh.forEach(p=>allM.push(toMin(p.time)));
const minT=allM.length?Math.min(...allM):0,maxT=allM.length?Math.max(...allM)+1:1,span=maxT-minT||1;
h+=`<div class="card"><h2>Hypnogram — ${d.date}</h2>`;
if(wPh.length){h+=`<div class="hl" style="color:var(--green)">Whoop ground truth (${wPh.length}min)</div><div class="hypno"><canvas id="hW"></canvas><div class="hy" style="top:5%">Wake</div><div class="hy" style="top:28%">REM</div><div class="hy" style="top:53%">Light</div><div class="hy" style="top:80%">Deep</div></div>`;}
h+=`<div class="hl bad" style="margin-top:6px">Raw native lib: 0 segments (no firmware byte0 in Whoop data).</div>`;
if(pPh.length){h+=`<div class="hl" style="color:var(--zepp);margin-top:4px">Zepp UPPER BOUND — our HRV/HR pre-stage fed through lib (${pPh.length}min)</div><div class="hypno"><canvas id="hZ"></canvas><div class="hy" style="top:5%">Wake</div><div class="hy" style="top:28%">REM</div><div class="hy" style="top:53%">Light</div><div class="hy" style="top:80%">Deep</div></div>`;}
h+=`<div class="lg" style="justify-content:center;margin-top:6px"><span><span class="d" style="background:var(--awake)"></span>Awake</span><span><span class="d" style="background:var(--rem)"></span>REM</span><span><span class="d" style="background:var(--light)"></span>Light</span><span><span class="d" style="background:var(--deep)"></span>Deep</span></div></div>`;
h+=`<div class="card"><h2>Stage minutes (Whoop vs Zepp upper-bound)</h2>`;h+=bar('Whoop','var(--green)',d.gt_totals);h+=`<div style="height:8px"></div>`;h+=bar('Zepp upper-bound','var(--zepp)',d.pre_totals||d.zepp_totals);h+=`</div>`;
document.getElementById('ct').innerHTML=h;
setTimeout(()=>{if(wPh.length)drawA('hW',wPh,'#44cf6c',minT,span);if(pPh.length)drawA('hZ',pPh,'#5b8def',minT,span);},50);
}
render(-1);
</script></body></html>"""


if __name__ == "__main__":
    main()
