#!/usr/bin/env python3
"""raw_dashboard.html — Bevel-style multi-screen app, RAW DATA + OUR algos only.

Replicates the real Bevel UI (light premium theme): Home / Strain / Recovery /
Energy / Biological Age detail screens + dark Sleep screen, filled with values we
own: algo12 staging, algo4 strain, and the reverse-engineered Bevel formulas
(Recovery, Sleep, Stress, Energy) computed from our strap's raw data.
Hash routing #DATE or #DATE/screen — reload-safe, ‹ › / ←→ day nav, tap to drill in.
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SEQ = HERE.parent / "algo12_seq"
D = json.load(open(HERE / "unified_data.json"))
N = D["nights"]; META = D.get("meta", {})

d = np.load(SEQ / "dataset.npz", allow_pickle=True)
X = d["X"]; nid = d["night_ids"].astype(int); fn = [str(x) for x in d["feature_names"]]
F = {n: i for i, n in enumerate(fn)}; dates = list(d["dates"])
def agg(mask, key, lo, hi, fnc=np.median):
    v = X[mask, F[key]]; v = v[np.isfinite(v) & (v > lo) & (v < hi)]
    return float(fnc(v)) if len(v) else None
extra = {}
for i in sorted(set(nid)):
    m = nid == i
    extra[dates[i]] = dict(rmssd=agg(m, "rmssd", 1, 400), lfhf=agg(m, "lf_hf", 0, 20),
                           spo2=agg(m, "spo2_mean", 1, 100), hrmin=agg(m, "hr_min", 20, 120, np.min))

app = []
for n in N:
    b = n["bevel"]; o = n["ours"]; e = extra.get(n["date"], {})
    app.append(dict(
        date=n["date"], start=n["start"], end=n["end"], seg=n["hyps"]["algo12"], mins=n["mins"],
        rec=b.get("recovery"), slp=b.get("sleep_w"), strain=o.get("strain"), hours=o.get("hours") or o.get("sleep_hours"),
        sdnn=b.get("hrv"), rhr=b.get("rhr"), hrn=b.get("hr_mean"), temp=b.get("temp_c"),
        rmssd=e.get("rmssd"), lfhf=e.get("lfhf"), spo2=e.get("spo2"), hrmin=e.get("hrmin"),
        stress=b.get("stress"), sband=b.get("stress_band"), energy=b.get("energy"),
    ))
last = None
for r in app:
    if r["temp"] is not None: last = r["temp"]
    elif last is not None: r["temp"] = last; r["temp_carried"] = True
PAYLOAD = json.dumps(dict(nights=app, tdee=META.get("tdee")), separators=(",", ":"))

html = r"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Strap · Bevel</title>
<style>
:root{
  --bg:#eef1f5;--card:#ffffff;--bd:#e7eaef;--mut:#8a93a0;--mut2:#aab2bd;--txt:#1d2530;
  --green:#74c947;--green2:#5fb83d;--lime:#a8d84a;--gold:#f0b53c;--orange:#ef8b3c;--red:#e8604c;
  --blue:#6d7cf0;--violet:#9b8cf0;--cyan:#46c6c9;--ink:#1d2530;
  --awake:#f0934a;--rem:#8aa0ee;--core:#6d8cf0;--deep:#3f4fb0;
  --sh:0 6px 20px rgba(40,55,80,.08),0 1px 3px rgba(40,55,80,.06);
}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0}
body{font:14px/1.5 -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--txt)}
.app{max-width:430px;margin:0 auto;min-height:100vh;position:relative;padding-bottom:170px;background:var(--bg);overflow:hidden}
.scr{padding:0 16px}
/* hero gradient backdrops (evoke Bevel's landscape photos) */
.hero{position:relative;padding:8px 16px 18px;margin-bottom:4px;display:flex;flex-direction:column;align-items:center}
.hero>.dhd{width:100%}
.hero:before{content:"";position:absolute;inset:0;z-index:0}
.hero.strain:before{background:linear-gradient(180deg,#b9d0e6 0%,#d8d2dd 42%,#f3ddca 80%,var(--bg) 100%)}
.hero.recovery:before{background:linear-gradient(180deg,#bcd6e2 0%,#cfe3dd 45%,#dfeede 80%,var(--bg) 100%)}
.hero.energy:before{background:linear-gradient(180deg,#cfeccd 0%,#ddeecf 50%,#eef3e8 82%,var(--bg) 100%)}
.hero.bio:before{background:linear-gradient(180deg,#d2ece0 0%,#e2f0e6 50%,#eef4ee 82%,var(--bg) 100%)}
.hero>*{position:relative;z-index:1}
/* header */
.hd{display:flex;align-items:center;justify-content:space-between;padding:14px 16px 4px}
.hd .dt{font-size:21px;font-weight:800;display:flex;align-items:center;gap:6px;position:relative}
.hd .dt .cv{color:var(--mut)} .hd .dt select{position:absolute;inset:0;opacity:0;width:100%;cursor:pointer}
.av{width:38px;height:38px;border-radius:50%;background:#cfe6ee;color:#3b7d8c;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:13px}
.dhd{display:flex;align-items:center;gap:12px;padding:8px 4px 2px}
.rndbtn{width:40px;height:40px;border-radius:50%;background:#ffffffcc;backdrop-filter:blur(6px);box-shadow:var(--sh);color:var(--ink);font-size:19px;display:flex;align-items:center;justify-content:center;cursor:pointer;flex:none;border:0}
.dttl{flex:1;text-align:center} .dttl .t{font-size:21px;font-weight:800} .dttl .s{font-size:14px;color:var(--mut);position:relative;display:inline-block}
.dttl select{position:absolute;inset:0;opacity:0;width:100%;cursor:pointer}
.dim{color:var(--mut)}
/* cards */
.card{background:var(--card);border-radius:20px;padding:16px;margin:12px 0;box-shadow:var(--sh)}
.sect{font-size:19px;font-weight:800;margin:22px 4px 8px}
/* home rings */
.ringrow{display:grid;grid-template-columns:1fr 1fr 1fr;align-items:center}
.ringrow .rc{display:flex;flex-direction:column;align-items:center;gap:9px;cursor:pointer;border-left:1px solid var(--bd);padding:6px 0}
.ringrow .rc:first-child{border-left:0}
.ring{position:relative;display:flex;align-items:center;justify-content:center}
.ring .hole{border-radius:50%;background:var(--card);display:flex;flex-direction:column;align-items:center;justify-content:center}
.ring .n{font-weight:800;line-height:1;color:var(--ink)} .ring .sub{font-size:10px;color:var(--mut)}
.rlab{font-size:14px;font-weight:700}
.rc:active{transform:scale(.97)}
/* glossy raised ring */
.gwrap{display:flex;justify-content:center;margin:6px 0 8px}
.gring{border-radius:50%;background:#fff;box-shadow:0 14px 34px rgba(40,55,80,.18),0 3px 8px rgba(40,55,80,.10);display:flex;align-items:center;justify-content:center}
.gring .arc{border-radius:50%;display:flex;align-items:center;justify-content:center}
.gring .hole{border-radius:50%;background:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center;box-shadow:inset 0 1px 3px rgba(0,0,0,.04)}
.gring .n{font-weight:800;line-height:1} .gring .sub{font-size:13px;color:var(--mut);margin-top:2px}
/* coaching */
.coach .lab{font-size:13px;color:var(--mut);font-weight:600;margin-bottom:4px}
.coach .txt{font-size:16px;line-height:1.5;color:var(--ink)}
/* stress + energy */
.stress{display:flex;align-items:flex-start;gap:10px}.stress .l{flex:1}
.stress .ttl{display:flex;align-items:center;gap:7px;font-size:16px;font-weight:700}
.stress .ttl .dot{width:9px;height:9px;border-radius:50%;background:var(--green2)}
.stress .upd{font-size:12px;color:var(--mut);margin:2px 0 12px}
.s3{display:flex;gap:20px}.s3 .v{font-size:23px;font-weight:800}.s3 .k{font-size:12px;color:var(--mut)}
.energy{display:flex;align-items:center;gap:12px;margin-top:14px}.energy .bolt{font-size:18px}
.ebar{flex:1;display:flex;gap:2px;height:26px}.ebar i{flex:1;border-radius:2px;background:#e9ecf1}.ebar i.on{background:linear-gradient(180deg,var(--lime),var(--green2))}
.epct{font-weight:800;font-size:17px;min-width:46px;text-align:right}
/* health monitor */
.hm{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.hcard{background:var(--card);border-radius:18px;padding:13px 15px;box-shadow:var(--sh);cursor:pointer}
.hcard:active{transform:scale(.98)}
.hcard .top{display:flex;align-items:center;justify-content:space-between;color:var(--mut);font-size:14px;font-weight:600}
.hcard .top .ic{display:flex;align-items:center;gap:6px}.hcard .sd{width:9px;height:9px;border-radius:50%}
.hcard .v{font-size:28px;font-weight:800;margin-top:6px}.hcard .v small{font-size:13px;color:var(--mut);font-weight:600}
.hcard .nd{font-size:21px;font-weight:800;color:var(--mut2);margin-top:6px}
.okbar{display:flex;align-items:center;gap:8px;background:#eaf7ea;color:var(--green2);border-radius:14px;padding:13px 15px;margin-top:12px;font-weight:600}
/* detail metric cards */
.duo{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:4px}
.mcard{background:var(--card);border-radius:16px;padding:13px 15px;box-shadow:var(--sh)}
.mcard .k{font-size:14px;color:var(--mut);font-weight:600;display:flex;align-items:center;gap:6px}
.mcard .v{font-size:26px;font-weight:800;margin-top:6px}.mcard .v small{font-size:13px;color:var(--mut);font-weight:600}
.mcard .k svg{width:16px;height:16px}.hcard .top svg{width:15px;height:15px}
/* timeline / zones */
.tline{background:var(--card);border-radius:16px;padding:18px;text-align:center;color:var(--mut);box-shadow:var(--sh)}
.tlitem{display:flex;align-items:center;gap:12px;background:var(--card);border-radius:16px;padding:13px 15px;box-shadow:var(--sh);cursor:pointer}
.tlitem .ic{width:38px;height:38px;border-radius:12px;background:#f0f2f6;display:flex;align-items:center;justify-content:center;position:relative;font-size:17px}
.tlitem .badge{position:absolute;right:-6px;bottom:-6px;min-width:22px;height:22px;padding:0 3px;border-radius:11px;background:var(--gold);color:#fff;font-size:10px;font-weight:800;display:flex;align-items:center;justify-content:center;border:2px solid var(--card)}
.tlitem .m{flex:1}.tlitem .m .t{font-weight:700}.tlitem .m .s{font-size:13px;color:var(--mut)}.tlitem .ar{color:var(--mut2)}
.insight{display:flex;align-items:center;gap:8px;background:var(--card);border-radius:16px;padding:14px 16px;color:var(--blue);font-weight:700;margin-top:8px;box-shadow:var(--sh);cursor:pointer}
.zone{display:flex;align-items:center;gap:12px;background:var(--card);border-radius:14px;padding:13px 15px;box-shadow:var(--sh);margin-bottom:8px}
.zone .zn{font-weight:700;color:var(--mut)}.zone .zt{font-weight:800;font-size:16px}.zone .zr{margin-left:auto;color:var(--mut)}
.zone .zbar{width:4px;height:20px;border-radius:2px}
/* energy battery */
.batt{text-align:center;margin:18px 0 6px}
.batt .b{display:inline-block;width:210px;height:96px;border:4px solid #cfd6df;border-radius:18px;padding:6px;position:relative;background:#fff;box-shadow:var(--sh);vertical-align:top}
.batt .b:after{content:"";position:absolute;right:-11px;top:34px;width:8px;height:28px;background:#cfd6df;border-radius:0 4px 4px 0}
.batt .fill{height:100%;border-radius:11px;background:linear-gradient(180deg,#a6e36a,#5fb83d);display:flex;align-items:center;justify-content:center;color:#fff;font-size:30px;font-weight:800;box-shadow:inset 0 -6px 12px rgba(0,0,0,.08)}
.cd{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:6px}
.cd .c{background:var(--card);border-radius:16px;padding:14px;text-align:center;box-shadow:var(--sh)}
.cd .v{font-size:22px;font-weight:800}.cd .k{font-size:13px;color:var(--mut)}
/* bio age */
.bioval{text-align:center;margin:6px 0}
.bioval .big{font-size:58px;font-weight:800;color:var(--green2);line-height:1}
.bioval .d{color:var(--green2);font-weight:600;margin-top:2px}
.biom{display:flex;align-items:center;gap:12px;background:var(--card);border-radius:16px;padding:13px 15px;box-shadow:var(--sh);margin-bottom:8px}
.biom .ic{width:36px;height:36px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:16px}
.biom .m{flex:1}.biom .m .t{font-weight:700}.biom .m .s{font-size:13px}
/* chart */
.chart{display:flex;align-items:flex-end;gap:2px;height:120px;margin-top:6px}
.chart i{flex:1;border-radius:2px 2px 0 0}
.cap{display:flex;justify-content:space-between;font-size:11px;color:var(--mut);margin-top:6px}
/* sleep (dark) */
.darkscr{background:#0c111b;color:#eef3f9;min-height:100vh;margin:0 -16px;padding:0 16px 30px}
.dual{display:grid;grid-template-columns:1fr 1fr;background:#151c28;border-radius:16px;padding:14px;margin:10px 0}
.dual .c{text-align:center;padding:0 8px;border-left:1px solid #243040}.dual .c:first-child{border-left:0}
.dual .w{font-size:18px;font-weight:800}.dual .k{font-size:13px;color:#8493a6;margin-bottom:8px}.dual .pb{height:4px;border-radius:3px;background:#243040}
.track{text-align:center;color:#8493a6;font-size:13px;margin:6px 0}
.hyp{position:relative;height:170px;margin:6px 0 4px}
.hyp .gl{position:absolute;left:0;right:0;border-top:1px dashed #243040}
.hblk{position:absolute;border-radius:3px}
.htimes{display:flex;justify-content:space-between;font-size:13px;color:#8493a6}.htimes .pill{background:#1a2230;border-radius:8px;padding:4px 10px}
.dur{display:flex;justify-content:space-between;align-items:center;margin:14px 2px 8px;color:#8493a6}.dur b{color:#eef3f9;font-size:16px}
.stagegrid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.sgcard{background:#151c28;border-radius:16px;padding:14px;display:flex;justify-content:space-between;align-items:center}
.sgcard .t{font-size:14px;color:#8493a6}.sgcard .v{font-size:23px;font-weight:800;margin-top:2px}.sgcard .p{font-size:14px;font-weight:700;margin-top:2px}
.darkscr .sect{color:#eef3f9}
/* ask bar + nav */
.askbar{position:fixed;left:0;right:0;bottom:74px;z-index:25;display:flex;justify-content:center;pointer-events:none}
.askin{max-width:398px;width:calc(100% - 32px);background:#ffffffee;backdrop-filter:blur(10px);box-shadow:var(--sh);border-radius:26px;padding:11px 16px;display:flex;align-items:center;gap:10px;color:var(--mut);pointer-events:auto}
.nav{position:fixed;left:0;right:0;bottom:0;z-index:30}
.navin{max-width:430px;margin:0 auto;display:flex;justify-content:space-around;align-items:center;background:#ffffffe6;backdrop-filter:blur(14px);border-top:1px solid var(--bd);padding:9px 8px 24px}
.navb{display:flex;flex-direction:column;align-items:center;gap:3px;color:var(--mut2);font-size:10px;font-weight:600;cursor:pointer}
.navb.on{color:var(--ink)}.navb svg{width:22px;height:22px}
.plus{width:46px;height:46px;border-radius:50%;background:#fff;box-shadow:var(--sh);display:flex;align-items:center;justify-content:center;font-size:24px;color:var(--ink);margin-top:-16px}
.dayarws{display:flex;justify-content:space-between;margin:6px 4px 0}
.arw{width:34px;height:34px;border-radius:11px;background:#fff;box-shadow:var(--sh);color:var(--ink);font-size:17px;display:flex;align-items:center;justify-content:center;cursor:pointer;border:0}
.arw:disabled{opacity:.35}
</style></head><body><div class=app id=app></div>
<script>
const DATA=__PAYLOAD__, NIGHTS=DATA.nights;
const CSEG={0:'var(--awake)',1:'var(--core)',2:'var(--deep)',3:'var(--rem)'};
const LANE={0:0,3:1,1:2,2:3};
const idxByDate={};NIGHTS.forEach((n,i)=>idxByDate[n.date]=i);
const pad=n=>String(n).padStart(2,'0');
const fmtClock=ts=>{let h=new Date(ts*1000).getUTCHours()+1,m=new Date(ts*1000).getUTCMinutes();let ap=(h%24)>=12?'PM':'AM',hh=h%12||12;return `${hh}:${pad(m)} ${ap}`;};
const f=(v,d=0)=>v==null?'—':Number(v).toFixed(d);
const hms=mins=>{const s=Math.round(mins*60);return `${Math.floor(s/3600)}:${pad(Math.floor(s%3600/60))}:${pad(s%60)}`;};
const hm=mins=>`${Math.floor(mins/60)}h ${Math.round(mins%60)}m`;
const shortDate=ds=>new Date(ds+'T00:00:00').toLocaleDateString('en-US',{month:'numeric',day:'numeric',year:'2-digit'});
const longDate=ds=>new Date(ds+'T00:00:00').toLocaleDateString('en-US',{month:'long',day:'numeric',year:'numeric'});
const todayDate=ds=>'Today, '+new Date(ds+'T00:00:00').toLocaleDateString('en-US',{month:'long',day:'numeric'});
const recCol=v=>v==null?'var(--mut2)':v>=66?'var(--green2)':v>=34?'var(--lime)':'var(--gold)';
const sleepCol=v=>v==null?'var(--mut2)':v>=66?'var(--blue)':v>=34?'var(--violet)':'var(--violet)';
function baseline(key,i,k=14){const a=[];for(let j=Math.max(0,i-k);j<i;j++){const v=NIGHTS[j][key];if(v!=null)a.push(v);}return a.length?a.reduce((x,y)=>x+y,0)/a.length:null;}
function allAvg(key){const a=NIGHTS.map(n=>n[key]).filter(v=>v!=null);return a.length?a.reduce((x,y)=>x+y,0)/a.length:null;}

function ringS(val,max,col,size,thick,inner){const pct=val==null?0:Math.max(0,Math.min(1,val/max)),hole=size-thick*2;
  return `<div class=ring style="width:${size}px;height:${size}px;border-radius:50%;background:conic-gradient(${col} ${pct*360}deg,#e7eaef 0)">
    <div class=hole style="width:${hole}px;height:${hole}px">${inner}</div></div>`;}
function ringG(val,max,col,size,inner){const pct=val==null?0:Math.max(0,Math.min(1,val/max));
  const arc=size-22,hole=arc-30;
  return `<div class=gwrap><div class=gring style="width:${size}px;height:${size}px">
    <div class=arc style="width:${arc}px;height:${arc}px;background:conic-gradient(${col} ${pct*360}deg,#eceff3 0)">
    <div class=hole style="width:${hole}px;height:${hole}px">${inner}</div></div></div></div>`;}

function coachHome(rec,slp){const sw=slp>=70?'good sleep':slp>=50?'fair sleep':'poor sleep quality';
  if(rec>=66&&slp<50)return `Despite ${sw}, your recovery is excellent! Keep the trend by going to bed earlier tonight.`;
  if(rec>=66)return `Strong recovery and ${sw}. A good day to take on more strain.`;
  if(rec<34)return `Low recovery and ${sw}. Focus on rest, hydration and an early night.`;
  return `${sw[0].toUpperCase()+sw.slice(1)} and fair recovery. Focus on restful activities and ample sleep tonight.`;}

// ---------- HOME ----------
function home(i){const n=NIGHTS[i],strainPct=n.strain!=null?n.strain/21*100:0,band=n.sband;
  const sVals=[];for(let j=Math.max(0,i-13);j<=i;j++){if(NIGHTS[j].stress!=null)sVals.push(NIGHTS[j].stress);}
  const hi=sVals.length?Math.max(...sVals):null,lo=sVals.length?Math.min(...sVals):null,av=sVals.length?sVals.reduce((a,b)=>a+b,0)/sVals.length:null;
  const dialCol=band==='high'?'var(--red)':band==='medium'?'var(--gold)':'var(--green2)',bandW=band?band[0].toUpperCase()+band.slice(1,3):'';
  const eOn=Math.round((n.energy||0)/100*42),ebar=Array.from({length:42},(_,k)=>`<i class="${k<eOn?'on':''}"></i>`).join('');
  return `
  <div class=hd><div class=dt>${todayDate(n.date)}<span class=cv>▾</span><select onchange="loc(this.value)">${opts(i)}</select></div><div class=av>ME</div></div>
  <div class=scr>
    <div class=card><div class=ringrow>
      <div class=rc onclick="loc('${n.date}/strain')">${ringS(strainPct,100,'var(--gold)',76,7,`<div class=n style="font-size:19px">${f(strainPct)}%</div>`)}<div class=rlab>Strain</div></div>
      <div class=rc onclick="loc('${n.date}/recovery')">${ringS(n.rec,100,recCol(n.rec),84,8,`<div class=n style="font-size:21px;color:${recCol(n.rec)}">${f(n.rec)}%</div>`)}<div class=rlab>Recovery</div></div>
      <div class=rc onclick="loc('${n.date}/sleep')">${ringS(n.slp,100,sleepCol(n.slp),76,7,`<div class=n style="font-size:19px">${f(n.slp)}%</div>`)}<div class=rlab>Sleep</div></div>
    </div></div>
    <div class="card coach"><div class=lab>COACHING</div><div class=txt>${coachHome(n.rec||0,n.slp||0)}</div></div>
    <div class=sect>Stress &amp; Energy</div>
    <div class=card><div class=stress><div class=l>
      <div class=ttl><span class=dot></span>Today's stress</div><div class=upd>Nocturnal · ${fmtClock(n.end)}</div>
      <div class=s3><div><div class=v style="color:var(--red)">${f(hi)}</div><div class=k>Highest</div></div>
        <div><div class=v style="color:var(--cyan)">${f(lo)}</div><div class=k>Lowest</div></div>
        <div><div class=v style="color:var(--green2)">${f(av)}</div><div class=k>Average</div></div></div></div>
      <div style="width:84px;flex:none">${ringS(n.stress,100,dialCol,80,7,`<div class=n style="font-size:21px">${f(n.stress)}</div><div class=sub style="color:${dialCol}">${bandW}</div>`)}</div>
    </div>
    <div class=energy onclick="loc('${n.date}/energy')" style="cursor:pointer"><div class=bolt>⚡</div><div class=ebar>${ebar}</div><div class=epct>${f(n.energy)}%</div></div></div>
    <div class=sect style="display:flex;justify-content:space-between;align-items:baseline">Health Monitor <span style="font-size:14px;color:var(--mut);font-weight:600">Edit ›</span></div>
    <div class=hm>${hcard(i,'rr','RR','rpm',lungs)}${hcard(i,'rhr','RHR','bpm',heart)}${hcard(i,'sdnn','HRV','ms',pulse)}${hcard(i,'spo2','SpO₂','',drop)}</div>
    <div class=okbar>${check} All metrics are within normal range.</div>
    <div class=dayarws><button class=arw onclick="go(${i-1})" ${i<=0?'disabled':''}>‹</button><button class=arw onclick="go(${i+1})" ${i>=NIGHTS.length-1?'disabled':''}>›</button></div>
  </div>${navbar('home',n.date)}`;}
function hcard(i,key,label,unit,icon){const v=key==='rr'?null:NIGHTS[i][key],bl=baseline(key,i);
  const ok=(v==null||bl==null)?true:Math.abs(v-bl)<=(bl*0.18),dot=v==null?'var(--mut2)':ok?'var(--green2)':'var(--gold)';
  const body=v==null?`<div class=nd>No data</div>`:`<div class=v>${f(v,1)} <small>${unit}</small></div>`;
  return `<div class=hcard ${v!=null?`onclick="loc('${NIGHTS[i].date}/m/${key}')"`:''}><div class=top><span class=ic>${icon} ${label}</span><span class=sd style="background:${dot}"></span></div>${body}</div>`;}

// ---------- STRAIN ----------
function strain(i){const n=NIGHTS[i],pct=n.strain!=null?n.strain/21*100:0,kcal=Math.round((n.strain||0)*118);
  const tgt=n.rec>=66?'70% – 90%':n.rec>=34?'50% – 81%':'30% – 60%';
  const co=pct>=80?`You've hit your target Strain! Now, focus on taking things slowly and unwinding.`:n.rec>=34?`Your body is capable of moderate training today. Try to aim for ${tgt} Strain.`:`Recovery is low — keep it easy. Aim for just ${tgt} Strain today.`;
  const maxhr=190,zb=[0,.5,.6,.7,.85,1].map(x=>Math.round(x*maxhr));
  const zcol=['var(--mut2)','var(--blue)','var(--cyan)','var(--green2)','var(--gold)'];
  const zones=[0,1,2,3,4].map(z=>`<div class=zone><span class=zbar style="background:${zcol[z]}"></span><span class=zn>${z}</span><span class=zt>00:00:00</span><span class=zr>${zb[z]} – ${zb[z+1]} bpm</span></div>`).join('');
  return `<div class="hero strain">${dhead(i,'Strain','strain')}
    ${ringG(pct,100,'var(--orange)',196,`<div class=n style="font-size:42px;color:var(--orange)">${f(pct)}<span style="font-size:22px">%</span></div><div class=sub>Strain</div>`)}</div>
  <div class=scr>
    <div class=duo><div class=mcard><div class=k>${clock} Duration</div><div class=v>0m</div></div>
      <div class=mcard><div class=k>${flame} Total Energy</div><div class=v>${kcal.toLocaleString()} <small>kcal</small></div></div></div>
    <div class="card coach"><div class=lab>Coaching</div><div class=txt>${co}</div></div>
    <div class=sect>Timeline</div>
    <div class=tline><div style="color:var(--ink);font-weight:700;font-size:16px">No activities</div><div style="font-size:13px;margin-top:4px">There were no activities done this period.</div></div>
    <div class=sect>Heart Rate Zones</div>${zones}
    <div class=tline style="margin-top:4px;font-size:12px">Zone times are 0 — daytime HR isn't captured by the sleep-only strap DB.</div>
  </div>${navbar('',n.date)}`;}

// ---------- RECOVERY ----------
function recovery(i){const n=NIGHTS[i],hrvA=allAvg('sdnn'),word=n.rec>=66?'strong':n.rec>=34?'fair':'low';
  const co=`Recovery is ${word} today. Your Resting HRV (${f(n.sdnn,1)} ms) is ${n.sdnn>=hrvA?'near or above':'below'} its average of ${f(hrvA,1)} ms.`;
  return `<div class="hero recovery">${dhead(i,'Recovery','recovery')}
    ${ringG(n.rec,100,recCol(n.rec),196,`<div class=n style="font-size:44px;color:${recCol(n.rec)}">${f(n.rec)}<span style="font-size:22px">%</span></div><div class=sub>Recovered</div>`)}</div>
  <div class=scr>
    <div class=duo><div class=mcard><div class=k>${pulse} Resting HRV</div><div class=v>${f(n.sdnn,1)} <small>ms</small></div></div>
      <div class=mcard><div class=k>${heart} Resting HR</div><div class=v>${f(n.rhr,1)} <small>bpm</small></div></div></div>
    <div class="card coach"><div class=lab>Coaching</div><div class=txt>${co}</div></div>
    <div class=insight>${spark} View insights ›</div>
    <div class=sect>Timeline</div>
    <div class=tlitem onclick="loc('${n.date}/sleep')"><div class=ic>${moon}<div class=badge>${f(n.slp)}</div></div>
      <div class=m><div class=t>Primary sleep</div><div class=s>${shortDate(n.date)} at ${fmtClock(n.start)}</div></div><div class=ar>›</div></div>
    <div class=sect>Trends</div>
    <div class=tline>14-night Resting HRV Ø ${f(baseline('sdnn',i),1)} ms · RHR Ø ${f(baseline('rhr',i),1)} bpm</div>
  </div>${navbar('',n.date)}`;}

// ---------- ENERGY ----------
function energy(i){const n=NIGHTS[i],e=n.energy||0;
  const prev=i>0?NIGHTS[i-1].energy:null,chg=prev!=null?e-prev:null;
  const charged=chg!=null&&chg>0?chg:(prev!=null?0:Math.round(e*0.4)),drained=chg!=null&&chg<0?-chg:Math.round((100-e)*0.2);
  const co=e>=80?`Solid recharge last night ✨ Your Energy Bank is high — set up for a strong day. Pace yourself so you don't burn it all at once.`:e>=40?`Partial recharge. Balance effort and rest today to keep your Energy Bank from dipping.`:`Low Energy Bank. Prioritize rest and recovery — your reserves are running thin.`;
  const vals=[];for(let j=Math.max(0,i-13);j<=i;j++)vals.push(NIGHTS[j].energy||0);
  const bars=vals.map((v,k)=>`<i style="height:${Math.max(3,v)}%;background:${k===vals.length-1?'#5fb83d':'#a8d84a'}"></i>`).join('');
  return `<div class="hero energy">${dhead(i,'Energy','energy')}
    <div class=batt><div class=b><div class=fill style="width:${Math.max(8,e)}%">${f(e)}%</div></div></div>
    <div style="text-align:center;color:var(--mut);font-size:13px">Last charged to ${f(Math.min(100,e+charged))}% at ${fmtClock(n.end)}</div></div>
  <div class=scr>
    <div class=cd><div class=c><div class=v style="color:var(--green2)">+${f(charged)}%</div><div class=k>Charged</div></div>
      <div class=c><div class=v style="color:var(--red)">-${f(drained)}%</div><div class=k>Drained</div></div></div>
    <div class="card coach"><div class=lab>Coaching</div><div class=txt>${co}</div></div>
    <div class=sect>Energy &amp; Stress level</div>
    <div class=card><div class=chart>${bars}</div><div class=cap><span>${NIGHTS[Math.max(0,i-13)].date}</span><span>Energy Bank, last 14 nights</span><span>${n.date}</span></div></div>
  </div>${navbar('',n.date)}`;}

// ---------- BIOLOGICAL AGE ----------
function bio(i){const n=NIGHTS[i],age=30;
  const hrvA=allAvg('sdnn'),rhrA=allAvg('rhr'),slpA=allAvg('slp');
  const dHrv=-((n.sdnn-hrvA)/hrvA*6),dRhr=((n.rhr-rhrA)/rhrA*8),dSlp=-((n.slp-slpA)/100*4);
  const bioAge=Math.max(18,age+dHrv+dRhr+dSlp),diff=bioAge-age;
  const dword=diff<=-0.2?`${Math.abs(diff).toFixed(1)} years younger`:diff>=0.2?`${diff.toFixed(1)} years older`:`on par with your age`;
  const bm=(nm,delta,icon,col)=>{const w=delta<=-0.2?`${Math.abs(delta).toFixed(1)} yrs younger`:delta>=0.2?`${delta.toFixed(1)} yrs older`:'on par';const c=delta<=-0.2?'var(--green2)':delta>=0.2?'var(--gold)':'var(--mut)';
    return `<div class=biom><div class=ic style="background:${col}22;color:${col}">${icon}</div><div class=m><div class=t>${nm}</div><div class=s style="color:${c}">${w}</div></div><div class=ar style="color:var(--mut2)">›</div></div>`;}
  return `<div class="hero bio">${dhead(i,'Biological Age','bio')}
    <div class=bioval><div class=big>${bioAge.toFixed(1)}</div><div class=d>${dword}</div></div>
    <div style="text-align:center;color:var(--mut);font-size:13px;margin-top:6px">Chronological age ${age} · estimate</div></div>
  <div class=scr>
    <div class=okbar style="background:#eef0f4;color:var(--mut)">${info2} Estimate from HRV · RHR · Sleep (no blood markers in our data).</div>
    <div class=sect>Age Biomarkers</div>
    ${bm('Sleep',dSlp,moonk,'#6d7cf0')}
    ${bm('Activity',dRhr,runk,'#ef8b3c')}
    ${bm('Fitness',dHrv,pulse,'#5fb83d')}
  </div>
  <div class=askbar><div class=askin>${heartk} <span style="flex:1">Ask Bevel anything…</span> +</div></div>${navbar('biology',n.date)}`;}

// ---------- SLEEP (dark) ----------
function sleep(i){const n=NIGHTS[i],mw=n.mins,t0=n.start,t1=n.end,span=Math.max(1,t1-t0);
  const asleep=mw.asleep||1,total=mw.deep+mw.rem+mw.light+mw.awake||1;
  const eff=asleep/(asleep+mw.awake)*100,effW=eff>=90?'Excellent':eff>=80?'Good':eff>=70?'Fair':'Low';
  const frag=mw.awake/asleep,contW=frag<0.05?'Excellent':frag<0.12?'Good':frag<0.2?'Fair':'Low';
  const H=170,gl=[1,2,3].map(k=>`<div class=gl style="top:${k*H/4}px"></div>`).join('');
  const blk=n.seg.map(s=>{const L=(s.b-t0)/span*100,W=(s.e-s.b)/span*100,top=LANE[s.s]*(H/4)+6,h=H/4-10;
    return `<div class=hblk style="left:${L.toFixed(2)}%;width:${Math.max(.4,W).toFixed(2)}%;top:${top}px;height:${h}px;background:${CSEG[s.s]}"></div>`;}).join('');
  const cards=[[0,'Awake'],[3,'REM'],[1,'Core'],[2,'Deep']].map(([st,nm])=>{const key={0:'awake',1:'light',2:'deep',3:'rem'}[st],mins=mw[key],pv=mins/total*100;
    return `<div class=sgcard><div><div class=t>${nm}</div><div class=v>${hms(mins)}</div><div class=p style="color:${CSEG[st]}">${f(pv)}%</div></div>
      <div class=ring style="width:58px;height:58px;border-radius:50%;background:conic-gradient(${CSEG[st]} ${pv*3.6}deg,#243040 0)"><div class=hole style="width:46px;height:46px;background:#151c28"></div></div></div>`;}).join('');
  return `<div class=darkscr><div class=dhd style="padding-top:14px"><div class=rndbtn style="background:#1a2230cc;color:#eef3f9;box-shadow:none" onclick="loc('${n.date}')">✕</div>
    <div class=dttl><div class=t>Primary sleep</div><div class=s style="color:#8493a6">${shortDate(n.date)} at ${fmtClock(n.start)}</div></div><div class=rndbtn style="background:#1a2230cc;color:#8493a6;box-shadow:none">i</div></div>
    <div class=dual><div class=c><div class=w>${effW}</div><div class=k>Efficiency</div><div class=pb style="background:linear-gradient(90deg,var(--green2) ${eff.toFixed(0)}%,#243040 0)"></div></div>
      <div class=c><div class=w>${contW}</div><div class=k>Continuity</div><div class=pb style="background:linear-gradient(90deg,var(--core) ${(100-frag*100).toFixed(0)}%,#243040 0)"></div></div></div>
    <div class=track>⌚ Tracked with your strap (algo12)</div>
    <div class=sect style="font-size:19px;font-weight:800;margin:18px 2px 8px">Sleep Stages</div>
    <div class=hyp>${gl}${blk}</div>
    <div class=htimes><span class=pill>🌙 ${fmtClock(t0)}</span><span class=pill>☀ ${fmtClock(t1)}</span></div>
    <div class=dur><span>▭ Typical range</span><span>Duration: <b>${hms(asleep+mw.awake)}</b></span></div>
    <div class=stagegrid>${cards}</div>
  </div>`;}

function metricScreen(i,key){const labels={sdnn:['HRV SDNN','ms',0],rmssd:['HRV RMSSD','ms',0],rhr:['Resting HR','bpm',0],hrn:['Mean HR','bpm',0],hrmin:['Min HR','bpm',0],temp:['Skin Temp','°C',2],spo2:['SpO₂ (raw)','',0],lfhf:['LF/HF',' ',2]};
  const [lab,unit,dp]=labels[key]||['Metric','',0],n=NIGHTS[i],v=n[key],bl=baseline(key,i),av=allAvg(key);
  const vals=NIGHTS.map(x=>x[key]).filter(x=>x!=null),mn=Math.min(...vals),mx=Math.max(...vals),lo=mn-(mx-mn)*0.08,hi=mx+(mx-mn)*0.08,sp=hi-lo||1;
  const bars=NIGHTS.map((x,j)=>{const vv=x[key];if(vv==null)return '<i></i>';const p=Math.max(2,(vv-lo)/sp*100),c=j===i?'var(--ink)':(vv>=av?'var(--green2)':'var(--blue)');
    return `<i title="${x.date}: ${f(vv,dp)}" style="height:${p}%;background:${c};opacity:${j===i?1:.85}"></i>`;}).join('');
  return `${dheadPlain(i,lab)}<div class=scr>
    <div style="text-align:center;margin:14px 0"><div style="font-size:46px;font-weight:800">${f(v,dp)} <span style="font-size:18px;color:var(--mut)">${unit}</span></div><div class=dim>${n.date}</div></div>
    <div class=card><div class=chart style="height:150px">${bars}</div><div class=cap><span>${NIGHTS[0].date}</span><span>Ø ${f(av,dp)} · dark = today</span><span>${NIGHTS[NIGHTS.length-1].date}</span></div></div>
    <div class=duo><div class=mcard><div class=k>14-night Ø</div><div class=v>${f(bl,dp)}</div></div><div class=mcard><div class=k>Range</div><div class=v>${f(mn,dp)}–${f(mx,dp)}</div></div></div>
  </div>${navbar('',n.date)}`;}

function dhead(i,title,screen){const n=NIGHTS[i];
  return `<div class=dhd><button class=rndbtn onclick="loc('${n.date}')">‹</button>
    <div class=dttl><div class=t>${title}</div><div class=s>${todayDate(n.date)} ▾<select onchange="locKeep(this.value,'${screen}')">${opts(i)}</select></div></div>
    <button class=rndbtn style="font-style:italic">i</button></div>`;}
function dheadPlain(i,title){const n=NIGHTS[i];
  return `<div class=dhd style="padding:14px 4px 2px"><button class=rndbtn onclick="loc('${n.date}')">‹</button><div class=dttl><div class=t>${title}</div><div class=s>${n.date}</div></div><div style="width:40px"></div></div>`;}
function opts(i){return NIGHTS.map((n,k)=>`<option value="${n.date}" ${k===i?'selected':''}>${n.date}</option>`).join('');}
function navbar(active,date){const b=(k,lab,ic,scr)=>`<div class="navb ${active===k?'on':''}" ${scr?`onclick="loc('${date}${scr}')"`:''}>${ic}<span>${lab}</span></div>`;
  return `<div class=nav><div class=navin>${b('home','Home',homeIc,'')}${b('journal','Journal',book)}<div class=plus>+</div>${b('fitness','Fitness',run,'/strain')}${b('biology','Biology',heartF,'/bio')}</div></div>`;}

// icons
const heart='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1a5.5 5.5 0 0 0-7.8 7.8l1 1L12 21l7.8-7.6 1-1a5.5 5.5 0 0 0 0-7.8z"/></svg>';
const heartF='<svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 21l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.18L12 21z"/></svg>';
const heartk='<svg width=18 height=18 viewBox="0 0 24 24" fill="var(--mut2)"><path d="M12 21l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.18L12 21z"/></svg>';
const pulse='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12h4l2 6 4-14 2 8h6"/></svg>';
const lungs='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3v8M8 8c0 4-3 5-3 9a2 2 0 0 0 4 0V9M16 8c0 4 3 5 3 9a2 2 0 0 1-4 0V9"/></svg>';
const drop='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3s6 6 6 10a6 6 0 0 1-12 0c0-4 6-10 6-10z"/></svg>';
const check='<svg width=18 height=18 viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M20 6L9 17l-5-5"/></svg>';
const info2='<svg width=17 height=17 viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx=12 cy=12 r=9/><path d="M12 11v5M12 8h.01"/></svg>';
const clock='<svg width=15 height=15 viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx=12 cy=12 r=9/><path d="M12 7v5l3 2"/></svg>';
const flame='<svg width=15 height=15 viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3c3 4 6 6 6 10a6 6 0 0 1-12 0c0-2 1-3 2-4 0 2 1 3 2 3 0-3 0-6 2-9z"/></svg>';
const spark='<svg width=16 height=16 viewBox="0 0 24 24" fill="currentColor"><path d="M12 2l1.8 5.2L19 9l-5.2 1.8L12 16l-1.8-5.2L5 9l5.2-1.8z"/></svg>';
const moon='<svg width=18 height=18 viewBox="0 0 24 24" fill="var(--core)"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>';
const moonk='<svg width=16 height=16 viewBox="0 0 24 24" fill="currentColor"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>';
const runk='<svg width=16 height=16 viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx=15 cy=5 r=2/><path d="M9 21l3-5 3 2 1 3M6 11l4-2 3 3 4 1"/></svg>';
const homeIc='<svg viewBox="0 0 24 24" fill="currentColor"><path d="M3 11l9-8 9 8v9a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/></svg>';
const book='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 5a2 2 0 0 1 2-2h12v18H6a2 2 0 0 1-2-2z"/><path d="M8 3v18"/></svg>';
const run='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx=15 cy=5 r=2/><path d="M9 21l3-5 3 2 1 3M6 11l4-2 3 3 4 1"/></svg>';

function parse(){const h=decodeURIComponent(location.hash.slice(1)).split('/');const i=(h[0] in idxByDate)?idxByDate[h[0]]:NIGHTS.length-1;return {i,screen:h[1]||'home',sub:h[2]};}
function render(){const {i,screen,sub}=parse();let h;
  if(screen==='strain')h=strain(i);else if(screen==='recovery')h=recovery(i);else if(screen==='energy')h=energy(i);
  else if(screen==='bio')h=bio(i);else if(screen==='sleep')h=sleep(i);else if(screen==='m')h=metricScreen(i,sub);else h=home(i);
  document.getElementById('app').innerHTML=h;window.scrollTo(0,0);}
function loc(h){location.hash=h;}
function locKeep(date,screen){location.hash=date+'/'+screen;}
function go(i){i=Math.max(0,Math.min(NIGHTS.length-1,i));location.hash=NIGHTS[i].date;}
window.addEventListener('hashchange',render);
document.addEventListener('keydown',e=>{const {i,screen}=parse();if(screen==='home'){if(e.key==='ArrowLeft')go(i-1);if(e.key==='ArrowRight')go(i+1);}});
if(!(decodeURIComponent(location.hash.slice(1)).split('/')[0] in idxByDate))location.hash=NIGHTS[NIGHTS.length-1].date;
render();
</script></body></html>"""
html = html.replace("__PAYLOAD__", PAYLOAD)
out = HERE / "raw_dashboard.html"
out.write_text(html)
print("wrote", out, f"({len(html)//1024} KB)")
