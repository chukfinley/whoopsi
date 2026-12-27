"""Device-agnostic per-epoch features from the compact format (prep/psgfmt.py).

Three groups, each may be missing for a whole recording:
  ibi  : beat-to-beat HRV (ECG R-peaks, PPG beats, WHOOP RR)
  hr   : heart-rate samples (any rate)
  mot  : 1 Hz acceleration magnitude
Every feature is normalised inside its own night (robust z-score), so absolute
device scale (Apple vs WHOOP accel, ECG vs PPG beat timing) does not leak in.
Output per night: X (T, D) float32, M (T, 3) group masks, y (T,), t (T,)
"""
from __future__ import annotations
import numpy as np

EPOCH = 30
IBI_W = (60, 150, 300)
HR_W = (30, 150, 300, 600)
MOT_W = (30, 150, 300, 600, 1200)
GROUPS = ('ibi', 'hr', 'mot')


def _win_idx(t, centers, half):
    return np.searchsorted(t, centers - half), np.searchsorted(t, centers + half)


def _clean_ibi(bt, bi):
    k = np.isfinite(bi) & (bi > 300) & (bi < 2000)
    bt, bi = bt[k], bi[k]
    if len(bi) < 12:          # the 11-tap median below needs more samples than taps
        return bt, bi, np.zeros(0, bool)
    med = np.convolve(bi, np.ones(11) / 11, mode='same')
    k = np.abs(bi - med) < 0.25 * med
    bt, bi = bt[k], bi[k]
    # successive pair is valid only if the two beats are really adjacent
    # adjacency: no recording gap between the two beats. Strap rows stamp beats
    # with the row clock (0.5-1 Hz), so only a coarse gap test is device-agnostic.
    dt = np.diff(bt)
    adj = (dt > 0) & (dt < 3.5)
    return bt, bi, adj


def _dfa_a1(x):
    x = np.asarray(x, float)
    if len(x) < 40:
        return np.nan
    y = np.cumsum(x - x.mean())
    ns = np.arange(4, 17)
    F = []
    for n in ns:
        m = len(y) // n
        if m < 2:
            return np.nan
        seg = y[:m * n].reshape(m, n)
        tt = np.arange(n)
        A = np.vstack([tt, np.ones(n)]).T
        coef, *_ = np.linalg.lstsq(A, seg.T, rcond=None)
        res = seg - (A @ coef).T
        F.append(np.sqrt((res ** 2).mean()))
    F = np.array(F)
    if np.any(F <= 0):
        return np.nan
    return float(np.polyfit(np.log(ns), np.log(F), 1)[0])


def _resp(bt, bi):
    """Breathing from RSA: peak frequency (breaths/min) and peak sharpness in 0.12-0.45 Hz."""
    if len(bi) < 60 or bt[-1] - bt[0] < 120:
        return np.nan, np.nan
    g = np.arange(bt[0], bt[-1], 0.25)
    x = np.interp(g, bt, bi); x = x - np.convolve(x, np.ones(41) / 41, mode='same')
    x = x * np.hanning(len(x))
    P = np.abs(np.fft.rfft(x, n=max(2048, len(x)))) ** 2
    f = np.fft.rfftfreq(max(2048, len(x)), 0.25)
    b = (f >= 0.12) & (f <= 0.45)
    if P[b].sum() <= 0:
        return np.nan, np.nan
    i = np.argmax(P[b])
    fb = f[b]; pb = P[b]
    near = np.abs(fb - fb[i]) <= 0.03
    return fb[i] * 60, pb[near].sum() / pb.sum()


def _lfhf(bt, bi):
    if len(bi) < 60 or bt[-1] - bt[0] < 120:
        return np.nan, np.nan
    g = np.arange(bt[0], bt[-1], 0.25)
    x = np.interp(g, bt, bi); x = x - x.mean()
    x = x * np.hanning(len(x))
    P = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 0.25)
    lf = P[(f >= 0.04) & (f < 0.15)].sum(); hf = P[(f >= 0.15) & (f < 0.4)].sum()
    tot = lf + hf
    if tot <= 0:
        return np.nan, np.nan
    return lf / tot, np.log((lf + 1e-9) / (hf + 1e-9))


def ibi_feats(bt, bi, centers):
    bt, bi, adj = _clean_ibi(bt, bi)
    out = {}
    T = len(centers)
    if len(bi) < 100:
        return None
    d = np.diff(bi)
    for W in IBI_W:
        a, b = _win_idx(bt, centers, W / 2)
        mean = np.full(T, np.nan); rmssd = np.full(T, np.nan); sdnn = np.full(T, np.nan)
        pnn = np.full(T, np.nan); cov = np.zeros(T)
        for i in range(T):
            n = b[i] - a[i]
            cov[i] = bi[a[i]:b[i]].sum() / 1000 / W if n else 0
            if n < max(8, W / 6):
                continue
            seg = bi[a[i]:b[i]]
            mean[i] = seg.mean(); sdnn[i] = seg.std()
            dd = d[a[i]:b[i] - 1][adj[a[i]:b[i] - 1]]
            if len(dd) >= 5:
                rmssd[i] = np.sqrt((dd ** 2).mean()); pnn[i] = (np.abs(dd) > 50).mean()
        out[f'ibi_mean_{W}'] = mean
        out[f'ibi_lrmssd_{W}'] = np.log(rmssd + 1)
        out[f'ibi_lsdnn_{W}'] = np.log(sdnn + 1)
        out[f'ibi_pnn50_{W}'] = pnn
        out[f'ibi_cov_{W}'] = np.minimum(cov, 1.5)
    a, b = _win_idx(bt, centers, 150)
    lfn = np.full(T, np.nan); lfhf = np.full(T, np.nan); dfa = np.full(T, np.nan); sdr = np.full(T, np.nan)
    rf = np.full(T, np.nan); rs = np.full(T, np.nan)
    for i in range(T):
        if b[i] - a[i] < 60:
            continue
        seg = bi[a[i]:b[i]]
        lfn[i], lfhf[i] = _lfhf(bt[a[i]:b[i]], seg)
        rf[i], rs[i] = _resp(bt[a[i]:b[i]], seg)
        dfa[i] = _dfa_a1(seg)
        dd = np.diff(seg)
        sd1 = np.sqrt(0.5) * dd.std(); sd2 = np.sqrt(max(2 * seg.var() - 0.5 * dd.var(), 1e-6))
        sdr[i] = sd1 / sd2
    # breathing-rate variability across neighbouring epochs (regular in N3, irregular in REM/wake)
    rfv = np.full(T, np.nan)
    for i in range(T):
        w = rf[max(0, i - 5):i + 6]; w = w[np.isfinite(w)]
        if len(w) >= 4: rfv[i] = w.std()
    out['ibi_resp_rate'] = rf; out['ibi_resp_sharp'] = rs; out['ibi_resp_var'] = rfv
    out['ibi_lfn_300'] = lfn; out['ibi_llfhf_300'] = lfhf; out['ibi_dfa1_300'] = dfa; out['ibi_sd12_300'] = sdr
    return out


def hr_feats(ht, hv, centers):
    k = np.isfinite(hv) & (hv > 30) & (hv < 200)
    ht, hv = ht[k], hv[k]
    if len(hv) < 50:
        return None
    o = np.argsort(ht); ht, hv = ht[o], hv[o]
    out = {}
    T = len(centers)
    for W in HR_W:
        a, b = _win_idx(ht, centers, W / 2)
        m = np.full(T, np.nan); s = np.full(T, np.nan); mn = np.full(T, np.nan)
        for i in range(T):
            if b[i] - a[i] < 2:
                continue
            seg = hv[a[i]:b[i]]
            m[i] = seg.mean(); s[i] = seg.std(); mn[i] = seg.min()
        out[f'hr_mean_{W}'] = m; out[f'hr_std_{W}'] = s; out[f'hr_min_{W}'] = mn
    a, b = _win_idx(ht, centers, 300)
    sl = np.full(T, np.nan)
    for i in range(T):
        if b[i] - a[i] >= 5:
            sl[i] = np.polyfit(ht[a[i]:b[i]] - centers[i], hv[a[i]:b[i]], 1)[0] * 60
    out['hr_slope_600'] = sl
    return out


def mot_feats(mt, mv, centers, act_t=None, act_v=None):
    if act_t is not None and len(act_t) >= 300:
        k = np.isfinite(act_v); at, act = act_t[k], act_v[k]
        o = np.argsort(at); at, act = at[o], act[o]
    else:
        k = np.isfinite(mv); mt, mv = mt[k], mv[k]
        if len(mv) < 300:
            return None
        o = np.argsort(mt); mt, mv = mt[o], mv[o]
        act = np.abs(np.diff(mv)); at = mt[1:]
        gap = np.diff(mt) < 2.5 * np.median(np.diff(mt))
        act = act[gap]; at = at[gap]
    if len(act) < 100:
        return None
    thr = max(np.percentile(act, 90), 1e-4)
    out = {}
    T = len(centers)
    cs = np.concatenate([[0], np.cumsum(act)])
    cb = np.concatenate([[0], np.cumsum(act > thr)])
    for W in MOT_W:
        a, b = _win_idx(at, centers, W / 2)
        n = np.maximum(b - a, 1)
        mean = (cs[b] - cs[a]) / n
        frac = (cb[b] - cb[a]) / n
        mx = np.array([act[a[i]:b[i]].max() if b[i] > a[i] else np.nan for i in range(T)])
        mean[b == a] = np.nan; frac[b == a] = np.nan
        out[f'mot_lmean_{W}'] = np.log(mean + 1e-5)
        out[f'mot_frac_{W}'] = frac
        out[f'mot_lmax_{W}'] = np.log(mx + 1e-5)
    # time since / until a big movement (minutes, capped)
    big_t = at[act > np.percentile(act, 99)]
    if len(big_t):
        j = np.searchsorted(big_t, centers)
        prev = np.where(j > 0, centers - big_t[np.maximum(j - 1, 0)], 3600)
        nxt = np.where(j < len(big_t), big_t[np.minimum(j, len(big_t) - 1)] - centers, 3600)
        out['mot_since'] = np.log1p(np.minimum(prev, 3600) / 60)
        out['mot_until'] = np.log1p(np.minimum(nxt, 3600) / 60)
    else:
        out['mot_since'] = np.full(T, np.log1p(60.)); out['mot_until'] = np.full(T, np.log1p(60.))
    return out


def _feature_names():
    n = []
    for W in IBI_W:
        n += [f'ibi_mean_{W}', f'ibi_lrmssd_{W}', f'ibi_lsdnn_{W}', f'ibi_pnn50_{W}', f'ibi_cov_{W}']
    n += ['ibi_lfn_300', 'ibi_llfhf_300', 'ibi_dfa1_300', 'ibi_sd12_300', 'ibi_resp_rate', 'ibi_resp_sharp', 'ibi_resp_var']
    for W in HR_W:
        n += [f'hr_mean_{W}', f'hr_std_{W}', f'hr_min_{W}']
    n += ['hr_slope_600']
    for W in MOT_W:
        n += [f'mot_lmean_{W}', f'mot_frac_{W}', f'mot_lmax_{W}']
    n += ['mot_since', 'mot_until']
    return n


NAMES = _feature_names()
TIME_NAMES = ['t_frac', 't_hours']


def _robust_z(x):
    k = np.isfinite(x)
    if k.sum() < 10:
        return np.zeros_like(x)
    med = np.median(x[k]); iqr = np.subtract(*np.percentile(x[k], [75, 25]))
    s = iqr / 1.349 if iqr > 1e-9 else (x[k].std() + 1e-9)
    z = (x - med) / s
    z = np.clip(z, -6, 6)
    z[~k] = 0.0
    return z


def coverage(rec, t):
    """True for epochs [t, t+30) that hold at least one real sensor sample (beat, HR or motion)."""
    T = len(t); cov = np.zeros(T, bool)
    for key in ('ibi_t', 'hr_t', 'act_t', 'mag_t'):
        s = rec.get(key)
        if s is None or len(s) == 0: continue
        s = np.sort(np.asarray(s, float))
        a = np.searchsorted(s, t); b = np.searchsorted(s, t + EPOCH)
        cov |= b > a
    return cov


def featurize(rec):
    """rec: dict-like from np.load of a compact npz. Returns X, M, y, t, names."""
    t = rec['lab_t'].astype(float); y = rec['lab'].astype(int)
    c = t + EPOCH / 2
    T = len(t)
    groups = {
        'ibi': ibi_feats(rec['ibi_t'], rec['ibi'], c) if len(rec['ibi']) else None,
        'hr': hr_feats(rec['hr_t'], rec['hr'], c) if len(rec['hr']) else None,
        'mot': mot_feats(rec['mag_t'], rec['mag'], c, rec.get('act_t'), rec.get('act'))
               if (len(rec['mag']) or len(rec.get('act') if rec.get('act') is not None else [])) else None,
    }
    # IBI-derived HR when no separate HR stream (ECG sets have both from R-peaks anyway)
    cols = []
    M = np.zeros((T, 3), np.float32)
    for gi, g in enumerate(GROUPS):
        names = [n for n in NAMES if n.startswith(g + '_')]
        fe = groups[g]
        if fe is None:
            cols += [np.zeros(T)] * len(names)
            continue
        key = names[1] if g == 'ibi' else names[0]
        M[:, gi] = np.isfinite(fe[key]).astype(np.float32)
        for n in names:
            cols.append(_robust_z(fe[n].astype(float)))
    tf = (t - t[0]) / max(t[-1] - t[0], 1)
    th = (t - t[0]) / 3600
    X = np.column_stack(cols + [tf, th]).astype(np.float32)
    return X, M, y, t, NAMES + TIME_NAMES


def featurize_cov(rec):
    X, M, y, t, names = featurize(rec)
    return X, M, y, t, names, coverage(rec, t.astype(float))
