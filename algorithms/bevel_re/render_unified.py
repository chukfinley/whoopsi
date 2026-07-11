#!/usr/bin/env python3
"""Render unified_dashboard.html — interactive single-day comparison app.

  * One day at a time. ‹ / › buttons + ←/→ keys + date dropdown.
  * Day is stored in the URL hash (#YYYY-MM-DD) → reload keeps the day.
  * Whoop staging and our final algo12 staging are OVERLAID (stacked on one shared
    clock axis) plus a Δ-mismatch lane, for direct minute-by-minute comparison.
  * Full reverse-engineered Bevel metric set per day, + Whoop & algo4 daily scores.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "unified_data.json"))
N = D["nights"]; ACC = D["acc"]; META = D.get("meta", {})

# Slim payload for the client: keep only Whoop + algo12 hypnograms.
app = []
for n in N:
    app.append(dict(
        date=n["date"], start=n["start"], end=n["end"],
        whoop=n["hyps"]["Whoop official"], algo12=n["hyps"]["algo12"],
        mins=n["mins"], agree=round(n["agree"].get("algo12", 0.0), 1),
        wscore=n["whoop"], ours=n["ours"], bevel=n["bevel"],
    ))
PAYLOAD = json.dumps(dict(nights=app, acc=ACC, meta=META), separators=(",", ":"))

html = """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Whoop vs algo12 + Bevel</title>
<style>
:root{
  --bg:#0a0e14;--panel:#11161f;--card:#161c27;--bd:#222c3a;--bd2:#2c3a4d;
  --mut:#7d8a9c;--txt:#e6edf3;--blue:#58a6ff;--green:#3fb950;--gold:#d6a533;--red:#f0603a;
  --awake:#f0603a;--light:#5b8def;--deep:#1f3a93;--rem:#9b59b6;
}
*{box-sizing:border-box}
html,body{margin:0}
body{font:14px/1.5 -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;
  background:radial-gradient(1200px 600px at 50% -200px,#13202e 0%,var(--bg) 60%);
  color:var(--txt);min-height:100vh;padding:0 0 60px}
.wrap{max-width:1180px;margin:0 auto;padding:0 22px}
header{position:sticky;top:0;z-index:20;backdrop-filter:blur(12px);
  background:rgba(10,14,20,.82);border-bottom:1px solid var(--bd);padding:14px 0}
.htop{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
.brand{font-size:17px;font-weight:700;letter-spacing:.2px}
.brand .b{color:var(--green)} .brand .w{color:var(--blue)}
.kpis{display:flex;gap:20px}
.kpi{text-align:right} .kpi .v{font-size:18px;font-weight:700} .kpi .k{font-size:10px;color:var(--mut);text-transform:uppercase;letter-spacing:.5px}
/* day navigator */
.nav{display:flex;align-items:center;justify-content:center;gap:14px;margin:22px 0 18px}
.arw{width:46px;height:46px;border-radius:14px;border:1px solid var(--bd2);background:var(--card);
  color:var(--txt);font-size:20px;cursor:pointer;display:flex;align-items:center;justify-content:center;
  transition:.15s;user-select:none}
.arw:hover{border-color:var(--blue);background:#1b2738;transform:translateY(-1px)}
.arw:disabled{opacity:.3;cursor:not-allowed;transform:none}
.dsel{position:relative;min-width:300px;text-align:center}
.dsel .date{font-size:24px;font-weight:800;letter-spacing:.3px}
.dsel .wd{font-size:12px;color:var(--mut);margin-top:2px}
.dsel select{position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:pointer}
.dot{display:flex;gap:5px;justify-content:center;margin-top:8px;flex-wrap:wrap;max-width:760px;margin-left:auto;margin-right:auto}
.dot i{width:7px;height:7px;border-radius:50%;background:var(--bd2);cursor:pointer;transition:.12s}
.dot i.on{background:var(--blue);transform:scale(1.5)}
/* comparison card */
.cmp{background:var(--panel);border:1px solid var(--bd);border-radius:18px;padding:20px 22px;margin-bottom:18px}
.cmp h2{margin:0 0 16px;font-size:13px;text-transform:uppercase;letter-spacing:.8px;color:var(--mut);font-weight:700}
.lane{display:flex;align-items:center;gap:12px;margin:7px 0}
.lane .lab{width:90px;flex:none;text-align:right;font-size:12px;font-weight:600}
.lane .lab.w{color:var(--blue)} .lane .lab.a{color:var(--green)} .lane .lab.d{color:var(--mut);font-weight:400}
.bar{flex:1;display:flex;height:30px;border-radius:6px;overflow:hidden;border:1px solid var(--bd2);background:#0d1118}
.seg{height:100%;position:relative;overflow:hidden}
.seg span{position:absolute;left:4px;top:6px;font-size:10px;color:rgba(255,255,255,.92);white-space:nowrap;pointer-events:none}
.dbar{flex:1;display:flex;height:12px;border-radius:4px;overflow:hidden;border:1px solid var(--bd)}
.dseg{height:100%}
.axis{flex:1;position:relative;height:16px}
.axis .tk{position:absolute;transform:translateX(-50%);font-size:10px;color:var(--mut)}
.axis .tk:before{content:"";position:absolute;left:50%;top:-5px;height:5px;border-left:1px solid var(--bd2)}
.legend{display:flex;gap:16px;align-items:center;margin-top:14px;font-size:12px;color:var(--mut);flex-wrap:wrap;padding-left:102px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.agree{margin-left:auto;font-weight:700;color:var(--green)}
.arch{font-size:12px;color:var(--mut);padding-left:102px;margin-top:10px}
/* score grid */
.grid{display:grid;grid-template-columns:1fr 1.6fr 1fr;gap:16px}
.col{background:var(--card);border:1px solid var(--bd);border-radius:16px;padding:16px 18px}
.col.b{border-color:#2ea04366;box-shadow:0 0 0 1px rgba(46,160,67,.18) inset}
.col h3{margin:0 0 12px;font-size:11px;text-transform:uppercase;letter-spacing:.6px;font-weight:700}
.col.w h3{color:var(--blue)} .col.b h3{color:var(--green)} .col.o h3{color:var(--gold)}
.big{display:flex;gap:14px;margin-bottom:6px}
.big .m{flex:1;background:#0e131c;border:1px solid var(--bd);border-radius:12px;padding:10px 12px;text-align:center}
.big .m .v{font-size:22px;font-weight:800} .big .m .k{font-size:10px;color:var(--mut);text-transform:uppercase}
.gh{font-size:10px;text-transform:uppercase;letter-spacing:.5px;color:#5c6b7d;margin:12px 0 3px}
.ln{display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid rgba(255,255,255,.045)}
.ln span{color:var(--mut)} .ln b{font-variant-numeric:tabular-nums;font-weight:600} .ln small{color:var(--mut);font-size:10px}
.note{font-size:10.5px;color:#5c6b7d;margin-top:12px;line-height:1.5}
.pill{font-size:10px;padding:1px 7px;border-radius:20px;font-weight:700}
@media(max-width:900px){.grid{grid-template-columns:1fr}.kpis{display:none}}
</style></head><body>
<header><div class="wrap htop">
  <div class=brand><span class=w>Whoop</span> &nbsp;vs&nbsp; <span class=a>algo12</span> &nbsp;+&nbsp; <span class=b>Bevel</span></div>
  <div class=kpis>
    <div class=kpi><div class=v id=kAcc>—</div><div class=k>algo12 vs Whoop</div></div>
    <div class=kpi><div class=v id=kN>—</div><div class=k>nights</div></div>
  </div>
</div></header>
<div class=wrap>
  <div class=nav>
    <button class=arw id=prev title="Vorheriger Tag (←)">‹</button>
    <div class=dsel>
      <div class=date id=dDate>—</div><div class=wd id=dWd></div>
      <select id=dPick></select>
    </div>
    <button class=arw id=next title="Nächster Tag (→)">›</button>
  </div>
  <div class=dot id=dots></div>
  <div id=app></div>
</div>
<script>
const DATA = __PAYLOAD__;
const NIGHTS = DATA.nights, ACC = DATA.acc, META = DATA.meta;
const COL = {0:'var(--awake)',1:'var(--light)',2:'var(--deep)',3:'var(--rem)'};
const NAME = {0:'Awake',1:'Light',2:'Deep',3:'REM'};
const BAND = {low:'var(--green)',medium:'var(--gold)',high:'var(--red)',undefined:'var(--mut)'};
const pad=n=>String(n).padStart(2,'0');
const fmtT=ts=>{const d=new Date(ts*1000);return pad(d.getUTCHours()+1>23?d.getUTCHours()+1-24:d.getUTCHours()+1)+':'+pad(d.getUTCMinutes());};
const f=(v,d=0)=>v==null?'—':Number(v).toFixed(d);
const sd=(v,d=1)=>v==null?'—':(v>=0?'+':'')+Number(v).toFixed(d);
const idxByDate={}; NIGHTS.forEach((n,i)=>idxByDate[n.date]=i);

document.getElementById('kAcc').textContent=(ACC.algo12||0).toFixed(1)+'%';
document.getElementById('kN').textContent=NIGHTS.length;

// dropdown + dots
const pick=document.getElementById('dPick'), dots=document.getElementById('dots');
NIGHTS.forEach((n,i)=>{const o=document.createElement('option');o.value=n.date;o.textContent=n.date;pick.appendChild(o);
  const d=document.createElement('i');d.title=n.date;d.onclick=()=>go(i);dots.appendChild(d);});
pick.onchange=()=>{location.hash=pick.value;};

function bar(segs,t0,t1,labels){
  const span=Math.max(1,t1-t0);
  return '<div class=bar>'+segs.map(s=>{
    const w=(s.e-s.b)/span*100, lab=(labels&&w>6)?`<span>${NAME[s.s]}</span>`:'';
    return `<div class=seg style="width:${w.toFixed(3)}%;background:${COL[s.s]}" title="${NAME[s.s]} ${fmtT(s.b)}–${fmtT(s.e)} (${Math.round(s.min)}m)">${lab}</div>`;
  }).join('')+'</div>';
}
function stageAt(segs,t){for(const s of segs)if(t>=s.b&&t<s.e)return s.s;return null;}
function diffLane(a,b,t0,t1){
  const span=Math.max(1,t1-t0),step=60;let out='',runStart=t0,runMatch=null;
  const flush=(end)=>{const w=(end-runStart)/span*100;
    out+=`<div class=dseg style="width:${w.toFixed(3)}%;background:${runMatch?'transparent':'var(--red)'}"></div>`;};
  for(let t=t0;t<t1;t+=step){const m=stageAt(a,t)===stageAt(b,t);
    if(runMatch===null){runMatch=m;runStart=t;}
    else if(m!==runMatch){flush(t);runMatch=m;runStart=t;}}
  flush(t1);return '<div class=dbar>'+out+'</div>';
}
function axis(t0,t1){
  const span=Math.max(1,t1-t0);let h=new Date((t0)*1000);h.setUTCMinutes(0,0,0);
  let hs=Math.floor(t0/3600)*3600; if(hs<t0)hs+=3600; let out='';
  for(let t=hs;t<=t1;t+=3600){const left=(t-t0)/span*100;out+=`<span class=tk style="left:${left.toFixed(3)}%">${fmtT(t)}</span>`;}
  return '<div class=axis>'+out+'</div>';
}

function bevelCol(b){
  const band=b.stress_band, st=b.stress;
  const stress=st==null?'—':`<span style="color:${BAND[band]||'var(--mut)'}">${f(st)} <small>${band||''}</small></span>`;
  const cl=b.cardio, cardio=cl?`${cl.ratio.toFixed(2)} <small>${cl.status}</small>`:'—';
  const tdev=b.temp_dev_c, temp=b.temp_c==null?'—':`${b.temp_c.toFixed(2)}°C <small>(${sd(tdev,2)}°C / ${sd(b.temp_dev_f,2)}°F)</small>`;
  return `<div class="col b"><h3>Bevel — reverse-engineered</h3>
    <div class=big>
      <div class=m><div class=v>${f(b.recovery)}</div><div class=k>Recovery</div></div>
      <div class=m><div class=v>${f(b.sleep_w)}</div><div class=k>Sleep</div></div>
      <div class=m><div class=v>${f(b.energy,0)}</div><div class=k>Energy</div></div>
    </div>
    <div class=gh>Scores</div>
    <div class=ln><span>Sleep (Whoop-staged)</span><b>${f(b.sleep_w)}</b></div>
    <div class=ln><span>Sleep (algo12-staged)</span><b>${f(b.sleep_a)}</b></div>
    <div class=ln><span>Recovery</span><b>${f(b.recovery)}</b></div>
    <div class=ln><span>Stress (nocturnal)</span><b>${stress}</b></div>
    <div class=ln><span>Energy Bank</span><b>${f(b.energy,1)}</b></div>
    <div class=ln><span>Cardio Load (ATL:CTL)</span><b>${cardio}</b></div>
    <div class=gh>Vitals</div>
    <div class=ln><span>HRV (SDNN)</span><b>${f(b.hrv,1)} ms</b></div>
    <div class=ln><span>Resting HR</span><b>${f(b.rhr,1)} bpm</b></div>
    <div class=ln><span>Mean HR (night)</span><b>${f(b.hr_mean,1)} bpm</b></div>
    <div class=ln><span>Skin temp</span><b>${temp}</b></div>
    <div class=note>Day-Strain needs daily steps (not in sleep DB) → see Whoop/algo4 strain.
      TDEE ≈ ${(META.tdee||0).toFixed(0)} kcal (profile ${META.profile||''}).</div>
  </div>`;
}

function render(i){
  const n=NIGHTS[i],t0=n.start,t1=n.end,b=n.bevel,w=n.wscore,o=n.ours,mw=n.mins;
  const wd=new Date(n.date+'T00:00:00').toLocaleDateString('de-DE',{weekday:'long',day:'numeric',month:'long',year:'numeric'});
  document.getElementById('dDate').textContent=n.date;
  document.getElementById('dWd').textContent=wd;
  pick.value=n.date;
  [...dots.children].forEach((d,k)=>d.classList.toggle('on',k===i));
  document.getElementById('prev').disabled=i<=0;
  document.getElementById('next').disabled=i>=NIGHTS.length-1;
  const cmp=`<div class=cmp><h2>Sleep Staging — Whoop vs algo12 (übereinander)</h2>
    <div class=lane><div class="lab d"></div>${axis(t0,t1)}</div>
    <div class=lane><div class="lab w">Whoop</div>${bar(n.whoop,t0,t1,true)}</div>
    <div class=lane><div class="lab a">algo12</div>${bar(n.algo12,t0,t1,true)}</div>
    <div class=lane><div class="lab d">Δ mismatch</div>${diffLane(n.whoop,n.algo12,t0,t1)}</div>
    <div class=legend>
      <span><i style="background:var(--awake)"></i>Awake</span><span><i style="background:var(--light)"></i>Light</span>
      <span><i style="background:var(--deep)"></i>Deep</span><span><i style="background:var(--rem)"></i>REM</span>
      <span><i style="background:var(--red)"></i>mismatch</span>
      <span class=agree>${n.agree.toFixed(1)}% match vs Whoop</span></div>
    <div class=arch>Whoop architecture: Light ${mw.light}m · Deep ${mw.deep}m · REM ${mw.rem}m · Awake ${mw.awake}m · asleep ${mw.asleep}m · in bed ${fmtT(t0)}–${fmtT(t1)}</div>
  </div>`;
  const wcol=`<div class="col w"><h3>Whoop — ground truth</h3>
    <div class=big>
      <div class=m><div class=v>${f(w.recovery)}</div><div class=k>Recovery</div></div>
      <div class=m><div class=v>${f(w.sleep_score)}</div><div class=k>Sleep</div></div>
      <div class=m><div class=v>${f(w.strain,1)}</div><div class=k>Strain</div></div>
    </div>
    <div class=gh>Sleep</div>
    <div class=ln><span>Hours</span><b>${f(w.sleep_hours,2)} h</b></div></div>`;
  const ocol=`<div class="col o"><h3>algo4 — ours (daily scores)</h3>
    <div class=big>
      <div class=m><div class=v>${f(o.recovery)}</div><div class=k>Recovery</div></div>
      <div class=m><div class=v>${f(o.sleep_score)}</div><div class=k>Sleep</div></div>
      <div class=m><div class=v>${f(o.strain,1)}</div><div class=k>Strain</div></div>
    </div>
    <div class=gh>Sleep</div>
    <div class=ln><span>Hours</span><b>${f(o.sleep_hours,2)} h</b></div></div>`;
  document.getElementById('app').innerHTML=cmp+`<div class=grid>${wcol}${bevelCol(b)}${ocol}</div>`;
}

function go(i){i=Math.max(0,Math.min(NIGHTS.length-1,i));location.hash=NIGHTS[i].date;}
function fromHash(){const h=decodeURIComponent(location.hash.slice(1));
  const i=(h in idxByDate)?idxByDate[h]:0;render(i);}
window.addEventListener('hashchange',fromHash);
document.getElementById('prev').onclick=()=>{const c=cur();go(c-1);};
document.getElementById('next').onclick=()=>{const c=cur();go(c+1);};
function cur(){const h=decodeURIComponent(location.hash.slice(1));return (h in idxByDate)?idxByDate[h]:0;}
document.addEventListener('keydown',e=>{if(e.key==='ArrowLeft')go(cur()-1);if(e.key==='ArrowRight')go(cur()+1);});
if(!(decodeURIComponent(location.hash.slice(1)) in idxByDate))location.hash=NIGHTS[0].date;
fromHash();
</script></body></html>"""

html = html.replace("__PAYLOAD__", PAYLOAD)
out = HERE / "unified_dashboard.html"
out.write_text(html)
print("wrote", out, f"({len(html)//1024} KB)")
