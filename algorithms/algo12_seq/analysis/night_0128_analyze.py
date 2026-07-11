"""Root-cause analysis of the central awake block on night 2026-01-28."""
import sys, datetime as dt
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))  # algo12_seq for best/cascade

from best import load_data, build_pos_prior
import cascade

NID = 0
DATE = "2026-01-28"

# ---- load aligned arrays ----
X, y, night_ids, ts, fn = load_data(str(HERE.parent / "dataset_aug.npz"))
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
frac = X[:, fn.index("fraction_of_night")]
z = np.load(HERE.parent / "oof_v2.npz")
p4, pa, pr = z["p4"], z["pa"], z["pr"]
algo5 = np.load(HERE.parent / "algo5_pred.npy")

idx = np.where(night_ids == NID)[0]
idx = idx[np.argsort(frac[idx])]   # chronological within night (same as decode)
n = len(idx)
yt = y[idx]
ts_n = ts[idx]
pa_n = pa[idx]; pr_n = pr[idx]; p4_n = p4[idx]
a5_n = algo5[idx]

# ---- algo12 decode for this night ----
pos_prior = build_pos_prior(y, frac)
lt_ld = cascade.trans_ld(y, night_ids)
init = np.bincount([{1:0,2:1}[v] for v in y if v in (1,2)], minlength=2).astype(float)
log_init_ld = np.log(np.clip(init/init.sum(), 1e-10, 1.0))
pred_all = cascade.decode(p4, pa, pr, y, night_ids, frac, 0.40, 0.40,
                          pos_prior, lt_ld, log_init_ld)
yp = pred_all[idx]

PHASE = {0:"awake",1:"light",2:"deep",3:"rem"}

def contiguous(arr, val):
    runs=[]; i=0
    while i < len(arr):
        if arr[i]==val:
            j=i
            while j<len(arr) and arr[j]==val: j+=1
            runs.append((i,j)); i=j
        else: i+=1
    return runs

print(f"=== Night {DATE} (nid={NID}) n={n} windows acc={(yt==yp).mean()*100:.1f}% ===")
print(f"window stride ~2min, span {dt.datetime.utcfromtimestamp(ts_n[0])} -> {dt.datetime.utcfromtimestamp(ts_n[-1])}")
print(f"true dist: {np.bincount(yt,minlength=4).tolist()} (awake/light/deep/rem)")

aw_runs = contiguous(yt, 0)
print(f"\nTrue AWAKE blocks ({len(aw_runs)} runs):")
for (i,j) in aw_runs:
    dur=(j-i)*2
    print(f"  win[{i:3d}:{j:3d}] frac[{frac[idx[i]]:.2f}-{frac[idx[j-1]]:.2f}] dur~{dur}min "
          f"algo12_caught={(yp[i:j]==0).mean()*100:.0f}% algo5_caught={(a5_n[i:j]==0).mean()*100:.0f}%")

# pick main central block = longest awake run not at very start/end
cand = [(j-i,i,j) for (i,j) in aw_runs]
cand.sort(reverse=True)
# central: frac between 0.15 and 0.85
central=None
for L,i,j in cand:
    f0=frac[idx[i]]
    if 0.12 < f0 < 0.88:
        central=(i,j); break
if central is None:
    central=(cand[0][1],cand[0][2])
ci,cj=central
print(f"\n*** MAIN CENTRAL AWAKE BLOCK: win[{ci}:{cj}] frac[{frac[idx[ci]]:.2f}-{frac[idx[cj-1]]:.2f}] "
      f"dur~{(cj-ci)*2}min ({dt.datetime.utcfromtimestamp(ts_n[ci])}-{dt.datetime.utcfromtimestamp(ts_n[cj-1])}) ***")

# ---- model internals for the block ----
print("\n-- per-window model internals (block + 3 ctx each side) --")
print(f"{'win':>3} {'frac':>4} {'true':>5} {'a12':>5} {'a5':>5} {'pa':>5} {'pr':>5} "
      f"{'p4_aw':>6} {'p4_lt':>6} {'p4_dp':>6} {'p4_rm':>6}")
lo=max(0,ci-3); hi=min(n,cj+3)
for k in range(lo,hi):
    star = "*" if ci<=k<cj else " "
    print(f"{k:>3}{star}{frac[idx[k]]:>4.2f} {PHASE[yt[k]]:>5} {PHASE[yp[k]]:>5} {PHASE[a5_n[k]]:>5} "
          f"{pa_n[k]:>5.2f} {pr_n[k]:>5.2f} {p4_n[k,0]:>6.2f} {p4_n[k,1]:>6.2f} {p4_n[k,2]:>6.2f} {p4_n[k,3]:>6.2f}")

# block-level gate stats
bl=slice(ci,cj)
print(f"\nBlock awake-gate pa: mean={pa_n[bl].mean():.3f} min={pa_n[bl].min():.3f} max={pa_n[bl].max():.3f} "
      f"frac>=0.40={(pa_n[bl]>=0.40).mean()*100:.0f}%")
print(f"algo12 recall on block: {(yp[bl]==0).mean()*100:.0f}%   algo5 recall: {(a5_n[bl]==0).mean()*100:.0f}%")
print(f"algo12 misclass on block -> {np.bincount(yp[bl],minlength=4).tolist()}")
print(f"algo5  misclass on block -> {np.bincount(a5_n[bl],minlength=4).tolist()}")

# ---- raw sensor comparison: block vs adjacent light ----
from data.db_loader import load_from_db
df = load_from_db()
second_gt = None
try:
    from algo5_ml.features import _parse_deep_dive_sleep_bounds
    second_gt, gstart, gend = _parse_deep_dive_sleep_bounds(DATE)
except Exception as e:
    print("gt parse failed", e)

t0_blk = ts_n[ci]; t1_blk = ts_n[cj-1]+120
# adjacent light: 10 windows before block that are light, 10 after
def light_window_span(side):
    if side=="before":
        ks=[k for k in range(ci-1,-1,-1) if yt[k]==1][:10]
    else:
        ks=[k for k in range(cj,n) if yt[k]==1][:10]
    if not ks: return None
    ks=sorted(ks)
    return ts_n[ks[0]], ts_n[ks[-1]]+120, ks

cols=['hr','rr1_ms','acc_x','acc_y','acc_z','movement','gyro','spo2','skin_temp','ppg_amplitude']
have=[c for c in cols if c in df.columns]
df=df.sort_values('timestamp')

def raw_stats(tlo,thi,label):
    seg=df[(df.timestamp>=tlo)&(df.timestamp<thi)]
    if len(seg)==0:
        print(f"  {label}: NO RAW DATA"); return
    hr=seg['hr'].replace(0,np.nan).dropna()
    accv=np.nan
    if all(c in seg for c in ['acc_x','acc_y','acc_z']):
        mag=np.sqrt(seg['acc_x'].astype(float)**2+seg['acc_y'].astype(float)**2+seg['acc_z'].astype(float)**2)
        accv=mag.std()
    rr=seg['rr1_ms'].replace(0,np.nan).dropna() if 'rr1_ms' in seg else None
    rr_cv = (rr.std()/rr.mean()) if rr is not None and len(rr)>3 and rr.mean()>0 else np.nan
    gyro = seg['gyro'].replace(0,np.nan).dropna() if 'gyro' in seg else None
    mov = seg['movement'].dropna() if 'movement' in seg else None
    spo2 = seg['spo2'].replace(0,np.nan).dropna() if 'spo2' in seg else None
    skt = seg['skin_temp'].replace(0,np.nan).dropna() if 'skin_temp' in seg else None
    def m(s): return (s.mean(),s.std()) if s is not None and len(s)>0 else (np.nan,np.nan)
    hm,hs=m(hr); gm,gs=m(gyro); mm,ms=m(mov); sm,_=m(spo2); km,_=m(skt)
    print(f"  {label}: rows={len(seg)} hr_mean={hm:.1f} hr_std={hs:.2f} | gyro_mean={gm:.2f} gyro_std={gs:.2f} "
          f"| mov_mean={mm:.2f} mov_std={ms:.2f} | acc_mag_std={accv:.3f} | rr_cv={rr_cv:.3f} "
          f"| spo2={sm:.1f} skin_temp={km:.2f}")

print("\n-- RAW sensor: central awake block vs adjacent light --")
bw=light_window_span("before"); aw=light_window_span("after")
if bw: raw_stats(bw[0],bw[1],"light BEFORE")
raw_stats(t0_blk,t1_blk,"AWAKE block ")
if aw: raw_stats(aw[0],aw[1],"light AFTER ")

# ---- feature-level: which features differ block vs adjacent light ----
print("\n-- aug-feature deltas (awake block mean - adjacent light mean), top |z| --")
blk_rows=idx[ci:cj]
adj_ks=[]
if bw: adj_ks+= [k for k in range(ci-1,-1,-1) if yt[k]==1][:10]
if aw: adj_ks+= [k for k in range(cj,n) if yt[k]==1][:10]
adj_rows=idx[adj_ks]
keyfeats=[f for f in fn if any(s in f for s in
          ['hr_std','gyro','rr_cv','hrv','movement','mov_','burst','entropy','hr_vs','spo2','accel','rmssd','skin'])]
rows=[]
for f in keyfeats:
    ix=fn.index(f)
    a=X[blk_rows,ix]; b=X[adj_rows,ix]
    sd=X[idx,ix].std()+1e-9
    zdiff=(a.mean()-b.mean())/sd
    rows.append((abs(zdiff),zdiff,f,a.mean(),b.mean()))
rows.sort(reverse=True)
for az,zd,f,am,bm in rows[:18]:
    print(f"  {f:32s} awake={am:8.3f} light={bm:8.3f}  z={zd:+.2f}")

# ---- per-second GT cross-check on block ----
if second_gt is not None:
    secs=[s for s in second_gt if t0_blk<=s<t1_blk]
    from collections import Counter
    c=Counter(second_gt[s] for s in secs)
    print(f"\nper-second GT inside block window: {dict(c)} (n={len(secs)})")
