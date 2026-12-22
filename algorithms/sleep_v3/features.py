'''Clean raw-sensor feature extraction for WHOOP sleep staging.

This module is deliberately independent of WHOOP's cloud/deep-dive payload at
prediction time.  It reads only the on-strap history rows (sensor_records),
decodes every sensor channel available in the packet (including the raw bytes
inside rawHex), and computes features for a night.

It fixes four problems found in the older algo12 feature pipeline:
  * no 1s->2s downsampling (the old code dropped every second row and half of
    the beat intervals),
  * all RR intervals (rr1/rr2/rr3) are used, not only rr1,
  * optical bytes from rawHex are available at inference as well as training,
  * the WHOOP deep-dive stress curve (a training-only target-side feature) is
    not used; stress_mean was constant 1.0 at inference before.
'''
import sqlite3, struct, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / 'algorithms/data/raw/whoop_unified.db'
FALLBACK_RAWHEX_DB = ROOT / 'apps/ble-sync/data/backup/companion_db/whoop_capture.db'
WINDOW_SEC = 120
STRIDE_SEC = 60

STAGES = ['awake','light','deep','rem']
Y_MAP = {k:i for i,k in enumerate(STAGES)}


def load_night_raw(start_ts, end_ts, db_path=None, use_fallback_rawhex=False):
    db = Path(db_path or DB)
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    q = """SELECT timestamp, heartRate, rrCount, rr1Ms, rr2Ms, rr3Ms,
                  accelX, accelY, accelZ, gyro, spo2Percent, skin_temp,
                  byte16, byte17, byte66, byte68, byte105, byte106, rawHex
           FROM sensor_records WHERE timestamp >= ? AND timestamp <= ? ORDER BY timestamp"""
    df = pd.read_sql_query(q, con, params=(int(start_ts)-5, int(end_ts)+5))
    con.close()
    df = df.drop_duplicates('timestamp', keep='first').sort_values('timestamp').reset_index(drop=True)
    # Some early 2026 nights have the packet columns but an empty rawHex in the
    # unified DB; the companion backup still holds the original AA01 frames.
    if use_fallback_rawhex and len(df) and (df.rawHex.astype(str).str.len() == 0).any() and FALLBACK_RAWHEX_DB.exists():
        try:
            fb = sqlite3.connect(f'file:{FALLBACK_RAWHEX_DB}?mode=ro', uri=True)
            rows = fb.execute("SELECT timestamp, rawHex FROM sensor_records WHERE timestamp >= ? AND timestamp <= ? AND length(rawHex)=248", (int(start_ts)-5, int(end_ts)+5)).fetchall()
            fb.close()
            if rows:
                m = dict(rows)
                empt = df.rawHex.astype(str).str.len() == 0
                df.loc[empt, 'rawHex'] = df.loc[empt, 'timestamp'].map(m).fillna('')
        except Exception:
            pass
    # 92-byte (184 hex) packets are a different format the importer mis-decodes (garbage accel/rr). Drop them.
    badfmt = df.rawHex.astype(str).str.len() == 184
    if badfmt.any():
        df = df.loc[~badfmt].reset_index(drop=True)
    n = len(df)
    if n == 0:
        return df
    # sanitize sensor numerics
    hr = df.heartRate.astype(float).to_numpy()
    hr[(hr <= 25) | (hr > 240)] = np.nan
    df['hr_clean'] = hr
    rrcols = []
    for c in ('rr1Ms','rr2Ms','rr3Ms'):
        v = df[c].astype(float).to_numpy()
        v[(v <= 200) | (v >= 2500)] = np.nan
        rrcols.append(v)
    # accel/gyro
    ax = df.accelX.astype(float).to_numpy(); ay = df.accelY.astype(float).to_numpy(); az = df.accelZ.astype(float).to_numpy()
    bad = ~(np.isfinite(ax)&np.isfinite(ay)&np.isfinite(az)&(np.abs(ax)<=16)&(np.abs(ay)<=16)&(np.abs(az)<=16))
    ax[bad]=np.nan; ay[bad]=np.nan; az[bad]=np.nan
    df['ax']=ax; df['ay']=ay; df['az']=az
    gy = df.gyro.astype(float).to_numpy()
    gy[~np.isfinite(gy) | (np.abs(gy)>4000)] = np.nan
    df['gy']=gy
    sp = df.spo2Percent.astype(float).to_numpy()
    sp[(sp<1)|(sp>150)] = np.nan
    df['sp']=sp
    st = df.skin_temp.astype(float).to_numpy()
    st[(st<25)|(st>42)] = np.nan
    df['st']=st
    # decode rawHex extras
    ppg = np.full(n, np.nan); ppgq = np.full(n, np.nan)
    red = np.full(n, np.nan); ir = np.full(n, np.nan); sigc = np.full(n, np.nan)
    for i, hx in enumerate(df.rawHex.values):
        if not hx or len(hx) < 32:
            continue
        try:
            b = bytes.fromhex(hx)
            if len(b) < 16 or b[0] != 0xAA or b[1] != 0x01:
                continue
            inner = b[8:-4]
            if len(inner) > 27:
                ppg[i] = inner[26]; ppgq[i] = inner[27]
            if len(inner) > 99:
                red[i] = inner[98]; ir[i] = inner[99]
            if len(inner) > 107:
                sigc[i] = inner[107]
        except Exception:
            pass
    df['ppg']=ppg; df['ppgq']=ppgq; df['red']=red; df['ir']=ir; df['sigc']=sigc
    EXT_OFFS = [15,24,25,28,29,30,31,32,33,35,36,40,44,47,48,61,65,67,73,97,98,99,100,101,106,107]
    ext = {o: np.full(n, np.nan) for o in EXT_OFFS}
    for i, hx in enumerate(df.rawHex.values):
        if not hx or len(hx) not in (248, 256):
            continue
        try:
            b = bytes.fromhex(hx)
            if len(b) < 16 or b[0] != 0xAA or b[1] != 0x01:
                continue
            inner = b[8:-4]
            for o in EXT_OFFS:
                if o < len(inner):
                    ext[o][i] = inner[o]
        except Exception:
            pass
    for o in EXT_OFFS:
        df[f'x{o}'] = ext[o]
    for c in ('byte66','byte68','byte105','byte106'):
        v = df[c].astype(float).to_numpy()
        v[(v<0)|(v>255)] = np.nan
        df['b'+c[4:]] = v
    return df


def rr_from_rows(rrs):
    """rrs: list of (n_rows,3) valid rr values; concatenate in row order."""
    out = []
    for a in rrs:
        for x in a:
            if np.isfinite(x):
                out.append(x)
    return np.asarray(out, float)


def safe_std(x):
    return float(np.std(x)) if len(x) > 1 else 0.0

def entropy_bins(x, nbins=8):
    if len(x) < 3: return 0.0
    lo, hi = np.min(x), np.max(x)
    if hi - lo < 1e-9: return 0.0
    cnt, _ = np.histogram(x, bins=np.linspace(lo, hi + 1e-9, nbins+1))
    p = cnt[cnt>0]/cnt.sum()
    return float(-np.sum(p*np.log2(p)))

def hr_spectral(x):
    out = [0.0]*5
    if len(x) < 16: return out
    x = np.asarray(x, float); x = x - x.mean()
    w = np.hanning(len(x)); X = np.fft.rfft(x*w); psd = np.abs(X)**2
    f = np.fft.rfftfreq(len(x), d=1.0)
    if psd[1:].sum() < 1e-12: return out
    p = psd[1:]; ff=f[1:]; tot=p.sum()
    vlf = p[ff<0.025].sum()/tot; lf = p[(ff>=0.025)&(ff<0.1)].sum()/tot; hf = p[ff>=0.1].sum()/tot
    pp = p/tot
    ent = float(-np.sum(pp*np.log2(pp+1e-12))/np.log2(len(pp))) if len(pp)>1 else 0.0
    dom = float(1.0/ff[np.argmax(p)]) if p.max()>0 else 0.0
    return [float(vlf),float(lf),float(hf),ent,min(dom,600.0)]

def spectral_rr(rr):
    """LF/HF etc from irregular beat intervals using 4Hz interpolation."""
    out = [0.0,0.0,0.0,0.0]
    if len(rr) < 12: return out
    t = np.cumsum(rr)/1000.0; t -= t[0]
    if t[-1] < 15: return out
    fs=4.0; grid=np.arange(0,t[-1],1/fs)
    if len(grid)<32: return out
    # simple interpolation
    v = np.interp(grid, t, rr); v = v - v.mean()
    nperseg=min(128,len(v))
    if nperseg<16: return out
    from scipy.signal import welch
    f,psd=welch(v,fs=fs,nperseg=nperseg)
    lf=psd[(f>=0.04)&(f<=0.15)]; hf=psd[(f>=0.15)&(f<=0.40)]
    lfp=float(np.trapezoid(lf,f[(f>=0.04)&(f<=0.15)])) if len(lf) else 0.0
    hfp=float(np.trapezoid(hf,f[(f>=0.15)&(f<=0.40)])) if len(hf) else 0.0
    tot=lfp+hfp
    # breathing peak in HF
    if hfp>1e-9:
        mask=(f>=0.15)&(f<=0.40); fpk=f[mask][np.argmax(psd[mask])]
    else: fpk=0.0
    return [lfp,hfp,lfp/max(hfp,1e-9),float(fpk)]


def window_features(df, ws, we, night_start, night_end):
    ch = df[(df.timestamp >= ws) & (df.timestamp < we)]
    nrows = len(ch)
    hr = ch.hr_clean.to_numpy(); hv = hr[np.isfinite(hr)]
    f = {}
    dur = max(1, we - ws)
    f['n_rows'] = nrows
    f['hr_frac'] = len(hv)/dur
    f['hr_cov'] = len(hv)/max(nrows,1)
    # basic HR
    if len(hv) >= 3:
        f['hr_mean']=float(np.mean(hv)); f['hr_median']=float(np.median(hv)); f['hr_std']=safe_std(hv)
        q=np.percentile(hv,[10,25,75,90]); f['hr_p10']=float(q[0]); f['hr_iqr']=float(q[2]-q[1]); f['hr_p90']=float(q[3])
        f['hr_min']=float(hv.min()); f['hr_max']=float(hv.max()); f['hr_range']=float(hv.max()-hv.min())
        f['hr_cv']=f['hr_std']/max(f['hr_mean'],1.0)
        if len(hv)>5:
            d=np.diff(hv); f['hr_masd']=float(np.mean(np.abs(d))); f['hr_rmssd']=float(np.sqrt(np.mean(d**2)))
            f['hr_accel']=float(np.mean(np.abs(np.diff(hv,2)))) if len(hv)>3 else 0.0
            from scipy.stats import skew, kurtosis
            f['hr_skew']=float(skew(hv)); f['hr_kurt']=float(kurtosis(hv))
        else: f['hr_masd']=f['hr_rmssd']=f['hr_accel']=f['hr_skew']=f['hr_kurt']=0.0
        f['hr_entropy']=entropy_bins(hv)
        if len(hv)>10: f['hr_trend']=float(np.polyfit(np.arange(len(hv)),hv,1)[0])*len(hv)/60.0
        else: f['hr_trend']=0.0
        sp=hr_spectral(hv)
        f.update({'hr_sp_vlf':sp[0],'hr_sp_lf':sp[1],'hr_sp_hf':sp[2],'hr_sp_ent':sp[3],'hr_sp_dom':sp[4]})
    else:
        for k in ['hr_mean','hr_median','hr_std','hr_p10','hr_iqr','hr_p90','hr_min','hr_max','hr_range','hr_cv','hr_masd','hr_rmssd','hr_accel','hr_skew','hr_kurt','hr_entropy','hr_trend','hr_sp_vlf','hr_sp_lf','hr_sp_hf','hr_sp_ent','hr_sp_dom']: f[k]=np.nan
    # RR intervals: all three columns
    rr_arrays = []
    rr_mat = np.column_stack([ch[c].astype(float).to_numpy() for c in ('rr1Ms','rr2Ms','rr3Ms')])
    for row in rr_mat:
        for x in row:
            if np.isfinite(x):
                rr_arrays.append(x)
    rr = np.asarray(rr_arrays,float)
    f['n_rr'] = len(rr)
    f['rr_cov'] = float(rr.sum()/ (dur*1000.0)) if len(rr) else 0.0
    if len(rr) >= 4:
        f['rr_mean']=float(np.mean(rr)); f['rr_median']=float(np.median(rr)); f['rr_std']=safe_std(rr)
        f['rr_cv']=f['rr_std']/max(f['rr_mean'],1.0); f['rr_min']=float(rr.min()); f['rr_max']=float(rr.max())
        f['rr_range']=float(rr.max()-rr.min())
        diffs=np.diff(rr)
        clean=diffs[np.abs(diffs)<300]
        if len(clean)>=3:
            f['rmssd']=float(np.sqrt(np.mean(clean**2))); f['pnn50']=float(np.mean(np.abs(clean)>50)*100); f['pnn20']=float(np.mean(np.abs(clean)>20)*100)
        else: f['rmssd']=f['pnn50']=f['pnn20']=0.0
        f['rr_entropy']=entropy_bins(rr)
        f['rr_trend']=float(np.polyfit(np.arange(len(rr)),rr,1)[0])*len(rr)/max(len(rr),1) if len(rr)>5 else 0.0
        sd1=float(np.std(diffs)/np.sqrt(2)) if len(diffs)>2 else 0.0
        sd2=float(np.sqrt(max(2*np.var(rr)-sd1**2,1e-4)))
        f['sd1']=sd1; f['sd2']=sd2; f['sd1_sd2']=sd1/max(sd2,1e-3)
        # rr median absolute diff (artifact robust)
        f['rr_mad_diff']=float(np.median(np.abs(diffs))) if len(diffs) else 0.0
        # fraction of very short/long intervals
        f['rr_short_frac']=float(np.mean(rr<500)); f['rr_long_frac']=float(np.mean(rr>1300))
        sp=spectral_rr(rr); f['rr_lf']=sp[0]; f['rr_hf']=sp[1]; f['lf_hf']=sp[2]; f['rr_hf_peak']=sp[3]
    else:
        for k in ['rr_mean','rr_median','rr_std','rr_cv','rr_min','rr_max','rr_range','rmssd','pnn50','pnn20','rr_entropy','rr_trend','sd1','sd2','sd1_sd2','rr_mad_diff','rr_short_frac','rr_long_frac','rr_lf','rr_hf','lf_hf','rr_hf_peak']: f[k]=np.nan
    # movement
    ax=ch.ax.to_numpy(); ay=ch.ay.to_numpy(); az=ch.az.to_numpy()
    ok=np.isfinite(ax)&np.isfinite(ay)&np.isfinite(az)
    if ok.sum()>=3:
        axv,ayv,azv=ax[ok],ay[ok],az[ok]; mag=np.sqrt(axv**2+ayv**2+azv**2); mv=np.abs(mag-1.0)
        f['mv_mean']=float(mv.mean()); f['mv_std']=float(mv.std()); f['mv_max']=float(mv.max()); f['mv_p90']=float(np.percentile(mv,90)); f['mv_p95']=float(np.percentile(mv,95))
        f['mv_energy']=float(np.mean(mv**2)); f['mv_active_05']=float(np.mean(mv>0.05)); f['mv_active_10']=float(np.mean(mv>0.10)); f['mv_active_20']=float(np.mean(mv>0.20))
        above=mv>0.08; f['mv_bursts']=int(np.sum(np.diff(above.astype(int))==1)) if len(above)>2 else 0
        f['acc_mag_std']=float(mag.std()); f['acc_x_std']=float(axv.std()); f['acc_y_std']=float(ayv.std()); f['acc_z_std']=float(azv.std())
        if len(mv)>2:
            f['mv_masd']=float(np.mean(np.abs(np.diff(mv)))); f['mv_zcr']=float(np.mean(np.diff(above.astype(int))!=0))
        else: f['mv_masd']=f['mv_zcr']=0.0
        # tilt/angle between start and end of window (posture change)
        if len(mag)>=10:
            def vec_norm(x,y,z):
                v=np.array([x,y,z]); nv=np.linalg.norm(v); return v/nv if nv>1e-6 else v
            v0=vec_norm(axv[:5].mean(),ayv[:5].mean(),azv[:5].mean()); v1=vec_norm(axv[-5:].mean(),ayv[-5:].mean(),azv[-5:].mean())
            f['posture_change']=float(np.degrees(np.arccos(np.clip(np.dot(v0,v1),-1,1))))
            # tilt mean angle from z and std
            f['tilt_mean']=float(np.degrees(np.arccos(np.clip(azv/np.maximum(mag,1e-6),-1,1))).mean())
        else: f['posture_change']=f['tilt_mean']=0.0
    else:
        for k in ['mv_mean','mv_std','mv_max','mv_p90','mv_p95','mv_energy','mv_active_05','mv_active_10','mv_active_20','mv_bursts','acc_mag_std','acc_x_std','acc_y_std','acc_z_std','mv_masd','mv_zcr','posture_change','tilt_mean']: f[k]=np.nan
    # gyro
    gy=ch.gy.to_numpy(); gyv=gy[np.isfinite(gy)]
    if len(gyv)>=3:
        ag=np.abs(gyv)
        f['gy_mean']=float(ag.mean()); f['gy_std']=float(gyv.std()); f['gy_max']=float(ag.max()); f['gy_p90']=float(np.percentile(ag,90))
        f['gy_msd']=float(np.mean(np.abs(np.diff(gyv)))) if len(gyv)>2 else 0.0
        f['gy_nz']=float(np.mean(ag>0.05))
        f['gy_energy']=float(np.mean(gyv**2))
    else:
        for k in ['gy_mean','gy_std','gy_max','gy_p90','gy_msd','gy_nz','gy_energy']: f[k]=np.nan
    # optical/PPG
    ppg=ch.ppg.to_numpy(); ppgv=ppg[np.isfinite(ppg)&(ppg>0)]
    ppgq=ch.ppgq.to_numpy(); ppgqv=ppgq[np.isfinite(ppgq)]
    red=ch.red.to_numpy(); ir=ch.ir.to_numpy(); sig=ch.sigc.to_numpy()
    f['ppg_frac']=len(ppgv)/max(nrows,1)
    if len(ppgv)>=3:
        f['ppg_mean']=float(ppgv.mean()); f['ppg_std']=float(ppgv.std()); f['ppg_cv']=f['ppg_std']/max(f['ppg_mean'],1.0)
        f['ppg_iqr']=float(np.percentile(ppgv,75)-np.percentile(ppgv,25)); f['ppg_min']=float(ppgv.min()); f['ppg_max']=float(ppgv.max())
        f['ppg_trend']=float(np.polyfit(np.arange(len(ppgv)),ppgv,1)[0]) if len(ppgv)>3 else 0.0
    else:
        for k in ['ppg_mean','ppg_std','ppg_cv','ppg_iqr','ppg_min','ppg_max','ppg_trend']: f[k]=np.nan
    if len(ppgqv)>=3:
        f['ppgq_mean']=float(ppgqv.mean()); f['ppgq_std']=float(ppgqv.std()); f['ppgq_min']=float(ppgqv.min()); f['ppgq_max']=float(ppgqv.max())
    else: f['ppgq_mean']=f['ppgq_std']=f['ppgq_min']=f['ppgq_max']=np.nan
    rv=red[np.isfinite(red)]; iv=ir[np.isfinite(ir)]
    if len(rv)>=3 and len(iv)>=3:
        f['red_mean']=float(rv.mean()); f['ir_mean']=float(iv.mean()); f['red_ir_ratio']=f['red_mean']/max(f['ir_mean'],1.0)
        f['red_std']=float(rv.std()); f['ir_std']=float(iv.std())
    else: f['red_mean']=f['ir_mean']=f['red_ir_ratio']=f['red_std']=f['ir_std']=np.nan
    sv=sig[np.isfinite(sig)]
    if len(sv)>=3:
        f['sig_mean']=float(sv.mean()); f['sig_std']=float(sv.std()); f['sig_min']=float(sv.min()); f['sig_max']=float(sv.max())
    else: f['sig_mean']=f['sig_std']=f['sig_min']=f['sig_max']=np.nan
    # spo2 channel / temp / bytes
    for prefix, arr in [('sp',ch.sp.to_numpy()), ('st',ch.st.to_numpy()), ('b66',ch.b66.to_numpy()), ('b68',ch.b68.to_numpy()), ('b105',ch.b105.to_numpy()), ('b106',ch.b106.to_numpy())]:
        v=arr[np.isfinite(arr)]
        if len(v)>=3:
            f[f'{prefix}_mean']=float(v.mean()); f[f'{prefix}_std']=float(v.std()); f[f'{prefix}_min']=float(v.min()); f[f'{prefix}_max']=float(v.max()); f[f'{prefix}_range']=float(v.max()-v.min())
            f[f'{prefix}_n']=len(v)
        else:
            for s in ['mean','std','min','max','range']: f[f'{prefix}_{s}']=np.nan
            f[f'{prefix}_n']=len(v)
    # extended raw packet bytes (optical/unknown sensor channels)
    for o in (15,24,25,28,29,30,31,32,33,35,36,40,44,47,48,61,65,67,73,97,98,99,100,101,106,107):
        arr=ch[f'x{o}'].to_numpy(); v=arr[np.isfinite(arr)]
        if len(v)>=3:
            f[f'x{o}_mean']=float(v.mean()); f[f'x{o}_std']=float(v.std()); f[f'x{o}_min']=float(v.min()); f[f'x{o}_max']=float(v.max()); f[f'x{o}_range']=float(v.max()-v.min()); f[f'x{o}_n']=len(v)
        else:
            for suf in ['mean','std','min','max','range']: f[f'x{o}_{suf}']=np.nan
            f[f'x{o}_n']=0
    # key raw-byte ratios/diffs
    for (a,b) in [('x24','x25'),('x28','x29'),('x30','x31'),('x32','x33'),('x100','x101'),('x98','x99'),('x26','x27')]:
        if f'{a}_mean' in f and np.isfinite(f.get(f'{a}_mean',np.nan)) and np.isfinite(f.get(f'{b}_mean',np.nan)):
            f[f'{a}_{b}_diff']=f[f'{a}_mean']-f[f'{b}_mean']
            f[f'{a}_{b}_ratio']=f[f'{a}_mean']/max(f[f'{b}_mean'],1.0)
        else:
            f[f'{a}_{b}_diff']=np.nan; f[f'{a}_{b}_ratio']=np.nan
    # temporal
    mid = (ws + we)/2.0
    hod = (mid % 86400)/3600.0
    f['circ_sin']=float(np.sin(2*np.pi*hod/24)); f['circ_cos']=float(np.cos(2*np.pi*hod/24))
    f['hour']=hod
    if night_start and night_end and night_end>night_start:
        mins=(mid-night_start)/60.0; total=(night_end-night_start)/60.0
        f['mins_onset']=mins; f['frac_night']=max(0.0,min(1.0,(mid-night_start)/(night_end-night_start)))
        f['ultra_sin']=float(np.sin(2*np.pi*mins/90.0)); f['ultra_cos']=float(np.cos(2*np.pi*mins/90.0)); f['cycle_no']=float(mins//90)
    else:
        f['mins_onset']=np.nan; f['frac_night']=np.nan; f['ultra_sin']=np.nan; f['ultra_cos']=np.nan; f['cycle_no']=np.nan
    return f




def extract_night_features(df, timestamps, night_start=None, night_end=None):
    """Compute base window features for the given window-start timestamps.

    Returns (X float64, names).  The per-night z-score / rank features use the
    same fixed key list as the trained model; they are computed over `timestamps`
    (i.e. the windows presented for this night).
    """
    rows = []
    names = None
    for t in timestamps:
        f = window_features(df, int(t), int(t) + WINDOW_SEC, night_start, night_end)
        if names is None:
            names = list(f.keys())
        rows.append([f.get(n, np.nan) for n in names])
    X = np.asarray(rows, dtype=np.float64)
    keys = list(dict.fromkeys([
        'hr_mean','hr_std','hr_masd','rmssd','rr_std','rr_mean','lf_hf',
        'rr_cov','hr_frac','mv_mean','mv_std','mv_energy','gy_mean','gy_std',
        'ppg_mean','ppg_std','ppgq_mean','sig_mean','sp_mean','sp_std','st_mean',
        'st_std','posture_change','hr_entropy','rr_entropy','hr_sp_hf',
        'hr_sp_lf','rr_hf','red_ir_ratio','x31_mean','x24_mean','x25_mean',
        'x30_mean','x32_mean','x100_mean','x101_mean','x106_mean','x107_mean',
    ]))
    keys = [k for k in keys if k in names]
    Z = np.full((len(X), len(keys) * 2), np.nan)
    for j, key in enumerate(keys):
        v = X[:, names.index(key)].astype(float)
        med = np.nanmedian(v) if np.isfinite(v).any() else 0.0
        sd = np.nanstd(v) if np.isfinite(v).any() else 0.0
        Z[:, 2*j] = (v - med) / (sd + 1e-6)
        finite = np.isfinite(v)
        if finite.sum() > 1:
            rank = np.full(len(v), np.nan)
            rank[finite] = np.argsort(np.argsort(v[finite])) / (finite.sum() - 1)
            Z[:, 2*j + 1] = rank
    names = names + [f'{k}_{suf}' for k in keys for suf in ('znight', 'nrank')]
    return np.hstack([X, Z]), names
