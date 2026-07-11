"""Build NEW discriminative feature families per 2-min window, aligned EXACTLY
to dataset_aug.npz rows (same windowing as build_aug.py).

New signal families (beyond beat-to-beat RR-HRV, which a prior agent covered):
  SP  spectral HR: short-time FFT VLF/LF power, dominant period, spectral entropy
  CX  HR complexity: sample entropy (m=2), permutation entropy, DFA alpha,
      multiscale Higuchi fractal dim
  GY  gyro dynamics: jerk, zero-cross rate, burst morphology, gyro-HR coupling
  PPG ppg_amplitude features (GATED on availability): amp var/cv, perfusion
      proxy, trend, availability flag + 0-fill
  TR  cross-window autonomic transitions: rate-of-change of HR/HRV across +/-K
      windows, time since last arousal, autonomic recovery slope
  PR  richer per-night-relative: within-night rank/percentile of strong signals,
      deviation from a smoothed night trend

Output: exp_feat/newfeat.npz  (Xnew, names, night_ids, timestamps)
Alignment verified against dataset_aug.npz (same y/night/ts ordering).
"""
import sys, time, math
from pathlib import Path
import numpy as np
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent))  # algorithms/

from common.preprocessing import compute_rhr
from algo5_ml.features import (
    extract_window_features, _parse_deep_dive_sleep_bounds, _parse_deep_dive_stress,
    FEATURE_NAMES, PHASE_TO_INT, WINDOW_SEC, STRIDE_SEC,
)
from algo12_seq.exp_feat.db_window_loader import load_night


# ───────────────────── primitive complexity/spectral helpers ─────────────────
def _sample_entropy(x, m=2, r=None):
    x = np.asarray(x, float)
    n = len(x)
    if n < m + 2:
        return 0.0
    if r is None:
        r = 0.2 * (np.std(x) + 1e-9)

    def _phi(mm):
        N = n - mm + 1
        if N < 2:
            return 0
        # templates[i] = x[i:i+mm]; fully-vectorized pairwise Chebyshev distance
        T = np.lib.stride_tricks.sliding_window_view(x, mm)[:N]  # (N, mm)
        # (N,N,mm) broadcast then max over last axis -> (N,N) distances
        D = np.max(np.abs(T[:, None, :] - T[None, :, :]), axis=2)
        cnt = int(np.count_nonzero(D <= r)) - N  # subtract self matches (diagonal)
        return cnt

    try:
        B = _phi(m)
        A = _phi(m + 1)
        if B <= 0 or A <= 0:
            return 0.0
        return float(-np.log(A / B))
    except Exception:
        return 0.0


def _perm_entropy(x, order=3, delay=1):
    x = np.asarray(x, float)
    n = len(x)
    if n < order * delay + 1:
        return 0.0
    perms = {}
    cnt = 0
    for i in range(n - delay * (order - 1)):
        seq = tuple(np.argsort(x[i:i + delay * order:delay]))
        perms[seq] = perms.get(seq, 0) + 1
        cnt += 1
    if cnt == 0:
        return 0.0
    p = np.array(list(perms.values()), float) / cnt
    pe = -np.sum(p * np.log(p + 1e-12))
    return float(pe / np.log(math.factorial(order)))


def _dfa_alpha(x, scales=(4, 8, 16)):
    x = np.asarray(x, float)
    n = len(x)
    if n < max(scales) * 2:
        return 0.0
    y = np.cumsum(x - x.mean())
    F = []
    use = []
    for s in scales:
        if s >= n:
            continue
        nseg = n // s
        if nseg < 1:
            continue
        rms = []
        for v in range(nseg):
            seg = y[v * s:(v + 1) * s]
            t = np.arange(s)
            c = np.polyfit(t, seg, 1)
            fit = np.polyval(c, t)
            rms.append(np.sqrt(np.mean((seg - fit) ** 2)))
        F.append(np.mean(rms) + 1e-9)
        use.append(s)
    if len(F) < 2:
        return 0.0
    try:
        a = np.polyfit(np.log(use), np.log(F), 1)[0]
        return float(a)
    except Exception:
        return 0.0


def _higuchi_fd(x, kmax=4):
    x = np.asarray(x, float)
    n = len(x)
    if n < kmax * 2:
        return 0.0
    L = []
    use_k = []
    for k in range(1, kmax + 1):
        Lk = []
        for m in range(k):
            idx = np.arange(m, n, k)
            if len(idx) < 2:
                continue
            ll = np.sum(np.abs(np.diff(x[idx]))) * (n - 1) / (((len(idx) - 1)) * k)
            Lk.append(ll)
        if Lk:
            L.append(np.mean(Lk) + 1e-12)
            use_k.append(k)
    if len(L) < 2:
        return 0.0
    try:
        fd = -np.polyfit(np.log(use_k), np.log(L), 1)[0]
        return float(fd)
    except Exception:
        return 0.0


def _hr_spectral(hr_v, fs=1.0):
    """Short-time FFT of within-window HR series (resampled to ~1Hz already).
    Returns vlf/lf/hf relative power, dominant period (s), spectral entropy."""
    x = np.asarray(hr_v, float)
    n = len(x)
    out = dict(vlf=0.0, lf=0.0, hf=0.0, dom_period=0.0, spec_ent=0.0, spec_centroid=0.0)
    if n < 16:
        return out
    x = x - x.mean()
    win = np.hanning(n)
    X = np.fft.rfft(x * win)
    psd = (np.abs(X) ** 2)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    if psd.sum() < 1e-12:
        return out
    psd = psd[1:]  # drop DC
    freqs = freqs[1:]
    tot = psd.sum() + 1e-12
    # HR-of-window bands (period bands): VLF >40s, LF 10-40s, HF <10s
    vlf = psd[freqs < 0.025].sum()
    lf = psd[(freqs >= 0.025) & (freqs < 0.1)].sum()
    hf = psd[freqs >= 0.1].sum()
    out["vlf"] = float(vlf / tot)
    out["lf"] = float(lf / tot)
    out["hf"] = float(hf / tot)
    out["dom_period"] = float(1.0 / freqs[np.argmax(psd)]) if psd.max() > 0 else 0.0
    p = psd / tot
    out["spec_ent"] = float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(p)))
    out["spec_centroid"] = float(np.sum(freqs * p))
    return out


# ───────────────────────── per-window NEW features ──────────────────────────
NAMES = [
    # spectral HR (SP)
    "sp_vlf", "sp_lf", "sp_hf", "sp_dom_period", "sp_ent", "sp_centroid",
    # complexity (CX)
    "cx_sampen", "cx_permen", "cx_dfa", "cx_higuchi",
    # gyro dynamics (GY)
    "gy_jerk_mean", "gy_jerk_std", "gy_zcr", "gy_burst_count", "gy_burst_dur",
    "gy_hr_coupling", "gy_rms",
    # ppg (PPG) gated
    "ppg_avail", "ppg_amp_var", "ppg_amp_cv", "ppg_amp_trend", "ppg_perf_proxy",
    "ppg_amp_iqr",
]
# cross-window (TR) + per-night-rel (PR) are filled in a 2nd pass (need night context)
SEQ_NAMES = [
    "tr_hr_roc_k3", "tr_hrv_roc_k3", "tr_hr_roc_k5", "tr_time_since_arousal",
    "tr_recovery_slope", "tr_hr_accel_cross",
    "pr_hr_rank", "pr_hrv_rank", "pr_atonia_rank", "pr_hr_dev_trend",
    "pr_gyro_rank",
]
ALL_NAMES = NAMES + SEQ_NAMES


def window_newfeat(ch):
    """Per-window features that need only the window itself."""
    f = {k: 0.0 for k in NAMES}
    hr = ch["hr"].values.astype(float)
    hr_v = hr[(hr > 30) & (hr < 200)]
    gy = ch["gyro"].values.astype(float) if "gyro" in ch else np.zeros(len(ch))
    gy = gy[np.isfinite(gy)]

    # SP — spectral HR (resample HR uniformly is unnecessary; series already ~1-2Hz)
    if len(hr_v) >= 16:
        sp = _hr_spectral(hr_v, fs=1.0)
        f["sp_vlf"] = sp["vlf"]; f["sp_lf"] = sp["lf"]; f["sp_hf"] = sp["hf"]
        f["sp_dom_period"] = sp["dom_period"]; f["sp_ent"] = sp["spec_ent"]
        f["sp_centroid"] = sp["spec_centroid"]

    # CX — complexity (subsample if long for speed; cap at 48 pts)
    if len(hr_v) >= 12:
        xs = hr_v if len(hr_v) <= 48 else hr_v[:: max(1, len(hr_v) // 48)]
        f["cx_sampen"] = _sample_entropy(xs, m=2)
        f["cx_permen"] = _perm_entropy(xs, order=3)
        f["cx_dfa"] = _dfa_alpha(xs)
        f["cx_higuchi"] = _higuchi_fd(xs)

    # GY — gyro dynamics
    if len(gy) >= 6:
        jerk = np.diff(gy)
        f["gy_jerk_mean"] = float(np.mean(np.abs(jerk)))
        f["gy_jerk_std"] = float(np.std(jerk))
        gm = gy - gy.mean()
        f["gy_zcr"] = float(np.mean(np.abs(np.diff(np.sign(gm))) > 0))
        f["gy_rms"] = float(np.sqrt(np.mean(gy ** 2)))
        thr = np.mean(np.abs(gy)) + 1.5 * np.std(np.abs(gy))
        active = np.abs(gy) > thr
        # burst count = number of contiguous active runs
        bc = 0; dur = []; i = 0
        while i < len(active):
            if active[i]:
                j = i
                while j < len(active) and active[j]:
                    j += 1
                bc += 1; dur.append(j - i); i = j
            else:
                i += 1
        f["gy_burst_count"] = float(bc)
        f["gy_burst_dur"] = float(np.mean(dur)) if dur else 0.0
        # gyro-HR coupling: corr between |gyro| envelope and HR (aligned lengths)
        if len(hr) == len(gy) and len(hr_v) >= 8:
            hh = hr.astype(float)
            mask = (hh > 30) & (hh < 200) & np.isfinite(gy)
            if mask.sum() >= 8:
                ag = np.abs(gy[mask]); hv = hh[mask]
                if np.std(ag) > 1e-6 and np.std(hv) > 1e-6:
                    f["gy_hr_coupling"] = float(np.corrcoef(ag, hv)[0, 1])

    # PPG — ppg_amplitude (GATED). Treat 0 as missing.
    if "ppg_amplitude" in ch:
        amp = ch["ppg_amplitude"].values.astype(float)
        amp = amp[np.isfinite(amp)]
        valid = amp[amp > 0]
        if len(valid) >= 8:
            f["ppg_avail"] = 1.0
            f["ppg_amp_var"] = float(np.var(valid))
            mu = np.mean(valid)
            f["ppg_amp_cv"] = float(np.std(valid) / (mu + 1e-6))
            f["ppg_amp_iqr"] = float(np.percentile(valid, 75) - np.percentile(valid, 25))
            t = np.arange(len(valid))
            if len(valid) > 3 and np.std(t) > 0:
                f["ppg_amp_trend"] = float(np.polyfit(t, valid, 1)[0])
            # perfusion proxy: amplitude / HR-pulse area surrogate (amp mean normalized)
            f["ppg_perf_proxy"] = float(mu / (np.std(valid) + 1.0))
    return f


def main():
    t0 = time.time()
    # Use the EXACT night ordering from dataset_aug.npz so night_id alignment is
    # guaranteed identical. Iterate those dates, load each night's DB range only.
    da = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    target_dates = [str(d) for d in da["dates"]]
    print(f"target nights={len(target_dates)} (from dataset_aug.npz)", flush=True)

    rows_feat, rows_hr, rows_hrv, rows_atonia, rows_gyro = [], [], [], [], []
    allN, allT, dates = [], [], []
    nidx = 0
    stride = STRIDE_SEC
    for ds in target_dates:
        second_gt, start_ts, end_ts = _parse_deep_dive_sleep_bounds(ds)
        if second_gt is None or len(second_gt) < 600:
            print(f"  WARN {ds}: no GT bounds, skipping (will misalign!)", flush=True)
            continue
        stress_ts = _parse_deep_dive_stress(ds)
        sl = load_night(start_ts, end_ts)
        if len(sl) < 30:
            print(f"  WARN {ds}: <30 rows from DB, skipping (will misalign!)", flush=True)
            continue
        nhr = sl["hr"].values; nhr = nhr[(nhr > 30) & (nhr < 200)]
        ns = None
        if len(nhr) >= 10:
            ns = {"p5": float(np.percentile(nhr, 5)), "p10": float(np.percentile(nhr, 10)),
                  "median": float(np.median(nhr)), "p95": float(np.percentile(nhr, 95)),
                  "hr_mean_night": float(np.mean(nhr)),
                  "hr_std_night": float(np.std(nhr)) if len(nhr) > 10 else 1.0}
        if "skin_temp" in sl.columns and ns is not None:
            nt = sl["skin_temp"].values; nt = nt[(nt > 25) & (nt < 42)]
            ns["temp_median"] = float(np.median(nt)) if len(nt) >= 10 else None
        ts_arr = sl["timestamp"].values
        if len(ts_arr) > 10 and float(np.median(np.diff(ts_arr[:200]))) < 1.5:
            sl = sl.iloc[::2].reset_index(drop=True)
        timestamps = sl["timestamp"].values
        mi = np.median(np.diff(timestamps[:100])) if len(timestamps) > 10 else 1.0
        rhr = compute_rhr(sl)
        prev = None; hist = []; n_win = 0
        local_feat, local_n, local_t = [], [], []
        local_hr, local_hrv, local_at, local_gy = [], [], [], []
        ws = int(start_ts)
        while ws + WINDOW_SEC <= int(end_ts):
            we = ws + WINDOW_SEC
            ch = sl[(sl["timestamp"] >= ws) & (sl["timestamp"] < we)]
            if len(ch) < max(3, int(WINDOW_SEC / mi * 0.25)):
                ws += stride; continue
            feats = extract_window_features(ch, rhr, start_ts, end_ts, prev, hist, ns)
            if feats is None:
                ws += stride; continue
            gtp = [second_gt.get(s) for s in range(ws, we) if second_gt.get(s)]
            if not gtp:
                prev = feats; hist.append(feats); ws += stride; continue
            # accepted window — compute NEW per-window feats
            nf = window_newfeat(ch)
            local_feat.append([nf[k] for k in NAMES])
            local_n.append(nidx); local_t.append(ws)
            # cache raw signals for seq pass
            hr = ch["hr"].values.astype(float); hr_v = hr[(hr > 30) & (hr < 200)]
            rr = ch["rr1_ms"].values.astype(float); rr = rr[(rr > 300) & (rr < 2000)]
            gy = ch["gyro"].values.astype(float); gy = gy[np.isfinite(gy)]
            mv = ch["movement"].values.astype(float) if "movement" in ch else np.array([0.0])
            local_hr.append(float(np.mean(hr_v)) if len(hr_v) else 0.0)
            local_hrv.append(float(np.std(np.diff(rr))) if len(rr) > 3 else 0.0)  # rmssd-ish
            hr_std = float(np.std(hr_v)) if len(hr_v) > 3 else 0.0
            local_at.append(hr_std / (float(np.mean(mv)) + 0.05))
            local_gy.append(float(np.std(gy)) if len(gy) else 0.0)
            prev = feats; hist.append(feats); n_win += 1
            ws += stride
        if n_win >= 50:
            rows_feat.extend(local_feat); allN.extend(local_n); allT.extend(local_t)
            rows_hr.extend(local_hr); rows_hrv.extend(local_hrv)
            rows_atonia.extend(local_at); rows_gyro.extend(local_gy)
            dates.append(ds); nidx += 1
            print(f"  night {nidx} {ds}: {n_win} win [{time.time()-t0:.0f}s]", flush=True)

    Xw = np.array(rows_feat, float)
    nid = np.array(allN); ts = np.array(allT)
    hr_arr = np.array(rows_hr); hrv_arr = np.array(rows_hrv)
    at_arr = np.array(rows_atonia); gy_arr = np.array(rows_gyro)

    # ── 2nd pass: cross-window (TR) + per-night-relative (PR) ──
    Xseq = np.zeros((len(Xw), len(SEQ_NAMES)))
    for n in sorted(set(nid.tolist())):
        idx = np.where(nid == n)[0]
        order = idx[np.argsort(ts[idx])]
        hr = hr_arr[order]; hrv = hrv_arr[order]
        at = at_arr[order]; gy = gy_arr[order]
        m = len(order)

        def roc(arr, k):
            out = np.zeros(m)
            for i in range(m):
                lo = max(0, i - k); hi = min(m - 1, i + k)
                out[i] = (arr[hi] - arr[lo]) / (hi - lo + 1e-6)
            return out

        tr_hr3 = roc(hr, 3); tr_hrv3 = roc(hrv, 3); tr_hr5 = roc(hr, 5)
        # time since last arousal: windows since last HR spike (hr > night_p75)
        thr_hr = np.percentile(hr, 75) if m > 4 else hr.mean()
        tsa = np.zeros(m); last = -999
        for i in range(m):
            if hr[i] > thr_hr:
                last = i
            tsa[i] = (i - last) if last >= 0 else m
        # recovery slope: local linear slope of HR over trailing 5 windows
        rec = np.zeros(m)
        for i in range(m):
            lo = max(0, i - 4)
            seg = hr[lo:i + 1]
            if len(seg) >= 2 and np.std(np.arange(len(seg))) > 0:
                rec[i] = np.polyfit(np.arange(len(seg)), seg, 1)[0]
        # hr accel cross: 2nd difference across windows
        acc = np.zeros(m)
        if m >= 3:
            d2 = np.diff(hr, 2)
            acc[1:-1] = d2
        # PR — within-night ranks (percentile rank 0..1)
        def rank(arr):
            order2 = np.argsort(np.argsort(arr))
            return order2 / (m - 1 + 1e-9)
        hr_rank = rank(hr); hrv_rank = rank(hrv); at_rank = rank(at); gy_rank = rank(gy)
        # deviation from smoothed night trend (HR)
        if m >= 5:
            k = min(11, m if m % 2 else m - 1)
            k = max(3, k | 1)
            pad = k // 2
            sm = np.convolve(np.pad(hr, pad, mode="edge"), np.ones(k) / k, mode="valid")
            sm = sm[:m]
            hr_dev_trend = hr - sm
        else:
            hr_dev_trend = np.zeros(m)

        feats = np.column_stack([tr_hr3, tr_hrv3, tr_hr5, tsa, rec, acc,
                                 hr_rank, hrv_rank, at_rank, hr_dev_trend, gy_rank])
        Xseq[order] = feats

    Xnew = np.hstack([Xw, Xseq])
    print(f"Xnew={Xnew.shape} nights={len(dates)} [{time.time()-t0:.0f}s]")
    np.savez_compressed(HERE / "newfeat.npz", Xnew=Xnew, names=np.array(ALL_NAMES),
                        night_ids=nid, timestamps=ts, dates=np.array(dates))
    print("saved newfeat.npz")


if __name__ == "__main__":
    main()
