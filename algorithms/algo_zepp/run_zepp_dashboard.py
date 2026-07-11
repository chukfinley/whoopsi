"""Runner: prep → run Zepp algo (real .so or MOCK) → render zepp_dashboard.html.

For each selected night we:
  1. Build the prev/target/next minute buffers (prep_whoop_to_zepp).
  2. Stitch a single continuous 1440-minute buffer ANCHORED 1h before sleep
     onset so the whole sleep episode fits in one day-buffer (handles the
     midnight crossing — the real lib uses prev/target/next; for the single-call
     comparison we recenter so onset..offset is contiguous). The anchor mapping
     is recorded so we can translate Zepp minute indices back to absolute time.
  3. Run zepp_ctypes.run_sleep(hr, activity, person) → segments.
  4. Translate segments → per-minute stages on the ABSOLUTE timeline, align to
     Whoop GT minutes, compute agreement % + per-stage minute totals.
  5. Aggregate an overall epoch-by-epoch accuracy + 4x4 confusion across nights.
Then render a self-contained dark dashboard mirroring gen_dashboard.py style.
"""

from __future__ import annotations

import sys
import json
from pathlib import Path
from collections import Counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_zepp.prep_whoop_to_zepp import (  # noqa: E402
    load_sensor_df, select_nights, prepare_night, HR_MISSING,
)
from algo_zepp.zepp_ctypes import (  # noqa: E402
    run_sleep, PersonInfo, MODE_TO_STAGE, BACKEND, USING_MOCK, RENDER_STAGES,
)

OUT_HTML = Path(__file__).resolve().parent.parent / "zepp_dashboard.html"
STAGE_IDX = {"awake": 0, "light": 1, "deep": 2, "rem": 3}
IDX_STAGE = {v: k for k, v in STAGE_IDX.items()}


def build_anchored_buffer(night):
    """Concatenate prev+target+next minute buffers into a 4320-long timeline,
    then slice a 1440-long window anchored ~60 min before sleep onset.

    Returns (hr1440, act1440, anchor_minute_abs) where anchor_minute_abs is the
    minute index (relative to TARGET midnight) of buffer position 0.
    """
    midnight = night["target_midnight_ts"]
    # absolute minute index (rel. target midnight) timeline: prev=[-1440,0),
    # target=[0,1440), next=[1440,2880)
    hr_tl = np.concatenate([night["prev"]["hr"], night["target"]["hr"], night["next"]["hr"]])
    act_tl = np.concatenate([night["prev"]["activity"], night["target"]["activity"],
                             night["next"]["activity"]])
    # timeline index 0 corresponds to abs minute -1440
    offset = -1440

    onset_abs = int((night["start_ts"] - midnight) // 60)
    anchor_abs = onset_abs - 60  # start buffer 1h before onset
    tl_start = anchor_abs - offset  # index into the 4320 timeline
    tl_start = max(0, min(tl_start, len(hr_tl) - 1440))

    hr = hr_tl[tl_start:tl_start + 1440]
    act = act_tl[tl_start:tl_start + 1440]
    if len(hr) < 1440:  # pad (rare)
        pad = 1440 - len(hr)
        hr = np.concatenate([hr, np.full(pad, HR_MISSING)])
        act = np.concatenate([act, np.zeros(pad, dtype=int)])
    anchor_minute_abs = tl_start + offset
    return hr.astype(int).tolist(), act.astype(int).tolist(), anchor_minute_abs


def run_night(night):
    hr, act, anchor_abs = build_anchored_buffer(night)
    person = PersonInfo(**night["person"])
    segs, mock = run_sleep(hr, act, person)

    # Expand segments → per-minute stage on the absolute timeline
    zepp_by_abs = {}
    for sg in segs:
        stage = MODE_TO_STAGE.get(sg["mode"])
        if stage not in RENDER_STAGES:
            continue
        for bi in range(max(0, sg["start"]), min(1439, sg["stop"]) + 1):
            zepp_by_abs[anchor_abs + bi] = stage

    gt = night["gt_minute"]  # abs-minute → stage
    # Align on minutes where BOTH have a render stage
    common = sorted(set(gt) & set(zepp_by_abs))
    common = [m for m in common if gt[m] in RENDER_STAGES]

    matches = sum(1 for m in common if gt[m] == zepp_by_abs[m])
    agreement = round(matches / len(common) * 100, 1) if common else 0.0

    # per-stage minute totals (1 min/epoch)
    def totals(stage_map, keys):
        c = Counter(stage_map[m] for m in keys if stage_map.get(m) in RENDER_STAGES)
        return {s: c.get(s, 0) for s in RENDER_STAGES}

    gt_keys = [m for m in gt if gt[m] in RENDER_STAGES]
    zepp_keys = list(zepp_by_abs)
    gt_tot = totals(gt, gt_keys)
    zepp_tot = totals(zepp_by_abs, zepp_keys)

    # confusion (true=GT, pred=zepp) over common minutes
    conf = np.zeros((4, 4), dtype=int)
    for m in common:
        conf[STAGE_IDX[gt[m]], STAGE_IDX[zepp_by_abs[m]]] += 1

    # Hypnograms as ordered lists for plotting (by absolute minute → HH:MM)
    midnight_ts = night["target_midnight_ts"]

    def to_hypno(stage_map):
        out = []
        for m in sorted(stage_map):
            if stage_map[m] not in RENDER_STAGES:
                continue
            abs_ts = midnight_ts + m * 60
            hh = (abs_ts // 3600) % 24
            mm = (abs_ts // 60) % 60
            out.append({"time": f"{hh:02d}:{mm:02d}", "phase": stage_map[m]})
        return out

    return {
        "date": night["date"],
        "mock": bool(mock),
        "agreement": agreement,
        "overlap": len(common),
        "gt_phases": to_hypno(gt),
        "zepp_phases": to_hypno(zepp_by_abs),
        "gt_totals": gt_tot,
        "zepp_totals": zepp_tot,
        "confusion": conf.tolist(),
        "n_sensor": night["n_sensor"],
    }


def render_html(nights_out, backend, using_mock):
    # Overall confusion + accuracy
    total_conf = np.zeros((4, 4), dtype=int)
    for n in nights_out:
        total_conf += np.array(n["confusion"])
    overall_correct = int(np.trace(total_conf))
    overall_total = int(total_conf.sum())
    overall_acc = round(overall_correct / overall_total * 100, 1) if overall_total else 0.0

    data = {
        "backend": backend,
        "using_mock": using_mock,
        "overall_acc": overall_acc,
        "overall_total": overall_total,
        "confusion": total_conf.tolist(),
        "stages": list(STAGE_IDX.keys()),
        "nights": nights_out,
    }
    dj = json.dumps(data, separators=(",", ":"))

    html = HTML_TEMPLATE.replace("__DATA__", dj)
    OUT_HTML.write_text(html)
    return overall_acc, overall_total


HTML_TEMPLATE = r"""<!DOCTYPE html><html><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Whoop vs Zepp</title><style>
:root{--bg:#0a0a0a;--card:#141414;--card2:#1a1a1a;--border:#222;--text:#e0e0e0;--dim:#777;--green:#44cf6c;--zepp:#5b8def;--deep:#1a237e;--light:#42a5f5;--rem:#ab47bc;--awake:#ff7043;--mock:#e0a800}
*{margin:0;padding:0;box-sizing:border-box}body{background:var(--bg);color:var(--text);font-family:-apple-system,sans-serif}
.c{max-width:1100px;margin:0 auto;padding:16px}
h1{text-align:center;font-size:18px;letter-spacing:3px;padding:16px 0}h1 .g{color:var(--green)}h1 .z{color:var(--zepp)}
.sub{text-align:center;color:var(--dim);font-size:11px;margin:-12px 0 10px}
.banner{text-align:center;margin:0 auto 16px;max-width:520px;padding:6px 10px;border-radius:8px;font-size:11px;font-weight:600}
.banner.mock{background:#e0a80022;color:var(--mock);border:1px solid #e0a80055}
.banner.real{background:#44cf6c22;color:var(--green);border:1px solid #44cf6c55}
.nav{display:flex;gap:4px;flex-wrap:wrap;justify-content:center;margin-bottom:14px}
.nb{background:var(--card);border:1px solid var(--border);color:var(--dim);padding:5px 12px;border-radius:8px;cursor:pointer;font-size:11px}
.nb:hover{color:var(--text)}.nb.a{border-color:var(--zepp);color:var(--zepp)}.nb .s{display:block;font-size:8px;color:#555}
.card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:14px;margin-bottom:10px}
.card h2{font-size:10px;text-transform:uppercase;letter-spacing:1.5px;color:var(--dim);margin-bottom:10px}
.hypno{position:relative;height:110px;background:var(--card2);border-radius:8px;overflow:hidden;margin-bottom:2px}
.hypno canvas{width:100%;height:100%}.hy{position:absolute;left:2px;font-size:7px;color:#444}
.hl{font-size:10px;font-weight:600;margin-bottom:3px}
.sb{display:flex;height:16px;border-radius:6px;overflow:hidden;margin-bottom:3px}.sb .s{transition:width .3s}
.lg{display:flex;gap:8px;font-size:9px;flex-wrap:wrap}.lg .d{width:6px;height:6px;border-radius:50%;display:inline-block;margin-right:2px;vertical-align:middle}.lg .t{color:var(--dim)}
.sr{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin-bottom:12px}
.st{text-align:center;background:var(--card2);border-radius:8px;padding:10px 14px;min-width:70px;flex:1}
.st .v{font-size:20px;font-weight:700}.st .l{font-size:8px;text-transform:uppercase;color:var(--dim);margin-top:2px}
.good{color:#44cf6c}.ok{color:#f5c542}.bad{color:#e74c3c}
table{width:100%;border-collapse:collapse;font-size:11px}
th{text-align:center;font-size:9px;text-transform:uppercase;color:var(--dim);padding:5px 6px;border-bottom:1px solid var(--border)}
td{padding:5px 6px;border-bottom:1px solid #1a1a1a;text-align:center}
.badge{display:inline-block;padding:2px 6px;border-radius:4px;font-size:8px;font-weight:600}
</style></head><body><div class="c">
<h1><span class="g">WHOOP</span> vs <span class="z">ZEPP</span></h1>
<div class="sub">Reverse-engineered Zepp/Amazfit sleep stager on Whoop raw data · minute resolution</div>
<div id="banner"></div>
<div class="nav" id="nav"></div><div id="ct"></div></div><script>
const D=__DATA__;const pC={deep:'#1a237e',light:'#42a5f5',rem:'#ab47bc',awake:'#ff7043'};
function fM(m){if(!m&&m!==0)return'-';const h=Math.floor(m/60),mm=m%60;return h>0?h+'h'+String(mm).padStart(2,'0')+'m':mm+'m';}
function toMin(t){const[h,m]=t.split(':').map(Number);return(h*60+m)<720?(h*60+m)+1440:(h*60+m);}
function drawA(id,ph,col,minT,span){const cv=document.getElementById(id);if(!cv||!ph.length)return;const ctx=cv.getContext('2d');const W=cv.width=cv.offsetWidth*2,H=cv.height=cv.offsetHeight*2;ctx.scale(2,2);const w=W/2,h=H/2;const sY={awake:.10,rem:.33,light:.58,deep:.85};ctx.strokeStyle=col;ctx.lineWidth=1.4;ctx.beginPath();let py=null,px=null;ph.forEach(p=>{const t=toMin(p.time),x=(t-minT)/span*w,y=h*(sY[p.phase]||.5);if(py===null)ctx.moveTo(x,y);else{ctx.lineTo(x,py);ctx.lineTo(x,y);}ctx.fillStyle=(pC[p.phase]||'#333')+'33';if(px!==null)ctx.fillRect(px,py,x-px,h-py);py=y;px=x;});if(py!==null)ctx.lineTo(w,py);ctx.stroke();}
function mockBadge(m){return m?'<span class="badge" style="background:#e0a80022;color:#e0a800">MOCK</span>':'<span class="badge" style="background:#44cf6c22;color:#44cf6c">REAL</span>';}
const bn=document.getElementById('banner');
bn.className='banner '+(D.using_mock?'mock':'real');
bn.innerHTML=(D.using_mock?'⚠ MOCK STAGES — libzeppsleep.so not loaded. Pipeline/dashboard validated; numbers are placeholder.':'✓ REAL Zepp stages from libzeppsleep.so')+' &nbsp;·&nbsp; backend: '+D.backend;
function bar(l,c,t){const tot=t.awake+t.light+t.deep+t.rem;if(!tot)return`<div class="hl" style="color:${c}">${l} — no data</div>`;return`<div class="hl" style="color:${c}">${l} (${fM(tot)})</div><div class="sb"><div class="s" style="width:${t.deep/tot*100}%;background:var(--deep)"></div><div class="s" style="width:${t.light/tot*100}%;background:var(--light)"></div><div class="s" style="width:${t.rem/tot*100}%;background:var(--rem)"></div><div class="s" style="width:${t.awake/tot*100}%;background:var(--awake)"></div></div><div class="lg"><span><span class="d" style="background:var(--deep)"></span>Deep ${fM(t.deep)}</span><span><span class="d" style="background:var(--light)"></span>Light ${fM(t.light)}</span><span><span class="d" style="background:var(--rem)"></span>REM ${fM(t.rem)}</span><span><span class="d" style="background:var(--awake)"></span>Awake ${fM(t.awake)}</span></div>`;}
function render(idx){const d=D.nights[idx];
document.getElementById('nav').innerHTML='<button class="nb '+(idx<0?'a':'')+'" onclick="render(-1)">OVERALL<span class="s">'+D.overall_acc+'%</span></button>'+D.nights.map((n,i)=>`<button class="nb ${i===idx?'a':''}" onclick="render(${i})">${n.date}<span class="s">${n.agreement}% ${mockBadge(n.mock)?'':''}</span></button>`).join('');
let h='';
if(idx<0){
  h+=`<div class="card"><div class="sr"><div class="st"><div class="v ${D.overall_acc>70?'good':D.overall_acc>55?'ok':'bad'}">${D.overall_acc}%</div><div class="l">Overall epoch acc</div></div><div class="st"><div class="v">${D.overall_total}</div><div class="l">Compared min</div></div><div class="st"><div class="v">${D.nights.length}</div><div class="l">Nights</div></div><div class="st"><div class="v">${mockBadge(D.using_mock)}</div><div class="l">Stage source</div></div></div></div>`;
  h+=`<div class="card"><h2>Confusion (rows=Whoop truth, cols=Zepp pred)</h2><table><tr><th></th>`;
  D.stages.forEach(s=>h+=`<th>${s}</th>`);h+=`<th>recall</th></tr>`;
  D.confusion.forEach((row,i)=>{const tot=row.reduce((a,b)=>a+b,0);const rec=tot?Math.round(row[i]/tot*100):0;h+=`<tr><th>${D.stages[i]}</th>`;row.forEach((v,j)=>h+=`<td style="${i===j?'color:#44cf6c;font-weight:700':''}">${v}</td>`);h+=`<td>${rec}%</td></tr>`;});
  h+=`<tr><th>prec</th>`;for(let j=0;j<4;j++){let col=0,cor=0;D.confusion.forEach((row,i)=>{col+=row[j];if(i===j)cor=row[j];});h+=`<td>${col?Math.round(cor/col*100):0}%</td>`;}h+=`<td></td></tr></table></div>`;
  document.getElementById('ct').innerHTML=h;return;
}
h+=`<div class="card"><div class="sr"><div class="st"><div class="v ${d.agreement>70?'good':d.agreement>55?'ok':'bad'}">${d.agreement}%</div><div class="l">Agreement</div></div><div class="st"><div class="v">${d.overlap}</div><div class="l">Overlap min</div></div><div class="st"><div class="v">${mockBadge(d.mock)}</div><div class="l">Source</div></div></div></div>`;
const wPh=d.gt_phases||[],zPh=d.zepp_phases||[];let allM=[];wPh.forEach(p=>allM.push(toMin(p.time)));zPh.forEach(p=>allM.push(toMin(p.time)));
const minT=allM.length?Math.min(...allM):0,maxT=allM.length?Math.max(...allM)+1:1,span=maxT-minT||1;
h+=`<div class="card"><h2>Hypnogram — ${d.date}</h2>`;
if(wPh.length){h+=`<div class="hl" style="color:var(--green)">Whoop ground truth (${wPh.length}min)</div><div class="hypno"><canvas id="hW"></canvas><div class="hy" style="top:5%">Wake</div><div class="hy" style="top:28%">REM</div><div class="hy" style="top:53%">Light</div><div class="hy" style="top:80%">Deep</div></div>`;}
if(zPh.length){h+=`<div class="hl" style="color:var(--zepp)">Zepp ${d.mock?'(MOCK)':''} (${zPh.length}min)</div><div class="hypno"><canvas id="hZ"></canvas><div class="hy" style="top:5%">Wake</div><div class="hy" style="top:28%">REM</div><div class="hy" style="top:53%">Light</div><div class="hy" style="top:80%">Deep</div></div>`;}
h+=`<div class="lg" style="justify-content:center;margin-top:6px"><span><span class="d" style="background:var(--awake)"></span>Awake</span><span><span class="d" style="background:var(--rem)"></span>REM</span><span><span class="d" style="background:var(--light)"></span>Light</span><span><span class="d" style="background:var(--deep)"></span>Deep</span></div></div>`;
h+=`<div class="card"><h2>Stage minutes</h2>`;
h+=bar('Whoop','var(--green)',d.gt_totals);h+=`<div style="height:8px"></div>`;h+=bar('Zepp'+(d.mock?' (MOCK)':''),'var(--zepp)',d.zepp_totals);h+=`</div>`;
h+=`<div class="card"><h2>Per-night confusion (rows=Whoop, cols=Zepp)</h2><table><tr><th></th>`;D.stages.forEach(s=>h+=`<th>${s}</th>`);h+=`</tr>`;
d.confusion.forEach((row,i)=>{h+=`<tr><th>${D.stages[i]}</th>`;row.forEach((v,j)=>h+=`<td style="${i===j&&v?'color:#44cf6c;font-weight:700':''}">${v}</td>`);h+=`</tr>`;});h+=`</table></div>`;
document.getElementById('ct').innerHTML=h;
setTimeout(()=>{if(wPh.length)drawA('hW',wPh,'#44cf6c',minT,span);if(zPh.length)drawA('hZ',zPh,'#5b8def',minT,span);},50);
}
render(-1);
</script></body></html>"""


def main():
    print(f"[run_zepp] backend = {BACKEND}  (using_mock={USING_MOCK})")
    print("[run_zepp] loading sensor DB ...")
    df = load_sensor_df()
    nights = select_nights(df, 10)
    print(f"[run_zepp] selected {len(nights)} nights: {nights}")

    outs = []
    for ds in nights:
        night = prepare_night(df, ds)
        if night is None:
            print(f"  {ds}: SKIP (no GT/sensor)")
            continue
        res = run_night(night)
        outs.append(res)
        gt_t = res["gt_totals"]
        z_t = res["zepp_totals"]
        print(f"  {ds}: agreement={res['agreement']}% overlap={res['overlap']}min "
              f"GT(D{gt_t['deep']}/L{gt_t['light']}/R{gt_t['rem']}/A{gt_t['awake']}) "
              f"Zepp(D{z_t['deep']}/L{z_t['light']}/R{z_t['rem']}/A{z_t['awake']})")

    overall_acc, overall_total = render_html(outs, BACKEND, USING_MOCK)
    print(f"\n[run_zepp] OVERALL epoch accuracy = {overall_acc}% "
          f"over {overall_total} minutes, {len(outs)} nights")
    print(f"[run_zepp] dashboard written: {OUT_HTML}")
    if USING_MOCK:
        print("[run_zepp] NOTE: stages are MOCK. To use the real lib, set "
              "ZEPP_SO_PATH or edit SO_PATH in algo_zepp/zepp_ctypes.py.")


if __name__ == "__main__":
    main()
