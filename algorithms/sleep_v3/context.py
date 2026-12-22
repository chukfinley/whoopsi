import numpy as np, pandas as pd
KEYS_PREFIX=['n_hr_mean','n_hr_std','n_hr_masd','n_rmssd','n_rr_std','n_rr_cov','n_lf_hf','n_rr_hf','n_hr_entropy','n_mv_mean','n_mv_energy','n_gy_mean','n_gy_std','n_ppg_mean','n_ppg_std','n_ppgq_mean','n_sig_mean','n_sp_mean','n_sp_std','n_st_mean','n_st_std','n_posture_change']
KEYS=[k[2:] if k.startswith('n_') else k for k in KEYS_PREFIX]

def build_ctx(X, names, nid, keys=None, lags=(1,2,3,-1,-2), rolls=(3,5,10,15,30,45), all_night=False):
    keys = KEYS if keys is None else keys
    out=[]; nm=[]
    n=len(nid)
    starts=np.r_[0, np.where(np.diff(nid)!=0)[0]+1]; ends=np.r_[starts[1:], n]
    df=pd.DataFrame({'g':nid})
    for key in keys:
        if key not in names: continue
        v=X[:,names.index(key)].astype(np.float64)
        for lag in lags:
            arr=np.full(n,np.nan)
            for s,e in zip(starts,ends):
                if lag>0 and e-s>lag: arr[s+lag:e]=v[s:e-lag]
                if lag<0 and e-s>-lag: arr[s:e+lag]=v[s-lag:e]
            out.append(arr); nm.append(f'{key}_lag{lag}')
        df['v']=v
        for r in rolls:
            rm=df.groupby('g',sort=False)['v'].transform(lambda x: x.rolling(r,min_periods=1,center=True).mean()).to_numpy()
            rs=df.groupby('g',sort=False)['v'].transform(lambda x: x.rolling(r,min_periods=1,center=True).std()).to_numpy()
            out.append(rm); nm.append(f'{key}_r{r}m'); out.append(rs); nm.append(f'{key}_r{r}s')
        cm=df.groupby('g',sort=False)['v'].transform(lambda x: x.expanding().mean()).to_numpy()
        r10=df.groupby('g',sort=False)['v'].transform(lambda x: x.rolling(10,min_periods=1,center=True).mean()).to_numpy()
        out.append(cm); nm.append(f'{key}_cummean'); out.append(v-r10); nm.append(f'{key}_devr10')
        if all_night:
            # whole-night summary: median, std, min, max, q25/q75, plus deviation of current from night median
            g=df.groupby('g',sort=False)['v']
            for stat, arr in [('nmed',g.transform('median').to_numpy()),('nstd',g.transform('std').to_numpy()),('nmin',g.transform('min').to_numpy()),('nmax',g.transform('max').to_numpy())]:
                out.append(arr); nm.append(f'{key}_{stat}')
    return np.column_stack(out), nm
