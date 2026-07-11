"""Build per-2-min-window TRUE beat-to-beat HRV features from the FULL RR stream.

For each window [ts, ts+120) in algo12_seq/dataset.npz we gather every RR
interval (rr1Ms + rr2Ms, the only two columns with real physiological coverage)
from the unified DB whose row timestamp falls in the window, clean them with the
faithful OpenStrap clean_rr(), and compute a rich HRV feature block.

Output: algo12_seq/exp_rr/rr_feats.npz with
    R         (N, F) float64  raw RR features, row-aligned to dataset.npz X
    R_z       (N, F) float64  per-night z-scored copy of the SAME features
    feat_names list[str]
    ts, night_ids  (copied for sanity-check alignment)

Alignment: we iterate exactly the (night_id, timestamp) pairs of dataset.npz in
the SAME order, so R[i] corresponds to X[i]. No window leakage: features depend
only on RR inside that window; z-scoring is per-night (group=night_id), which is
a within-group transform and does NOT leak across the GroupKFold splits (it uses
only that night's own rows, and every fold keeps whole nights together).
"""
from __future__ import annotations
import sys, time, sqlite3
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent  # algorithms/
sys.path.insert(0, str(ROOT))
from algo_openstrap.engine import (
    clean_rr, time_domain_hrv, freq_domain_hrv, baevsky_si,
)

DB = ROOT / "data" / "raw" / "whoop_unified.db"
DATASET = Path(__file__).resolve().parent.parent / "dataset.npz"
OUT = Path(__file__).resolve().parent / "rr_feats.npz"
WINDOW_SEC = 120

# ── feature names ────────────────────────────────────────────────────────────
FEAT_NAMES = [
    "rr_n",          # number of clean RR intervals in window
    "rr_rmssd",
    "rr_sdnn",
    "rr_pnn50",
    "rr_meanhr",     # 60000/mean_rr
    "rr_lf",
    "rr_hf",
    "rr_lfhf",
    "rr_totpow",
    "rr_baevsky_si",
    "rr_sqrt_si",
    "rr_median",
    "rr_iqr",
    "rr_cvsd",       # rmssd / mean_rr  (normalized short-term variability)
    "rr_sampen",     # sample entropy (cheap, capped n)
]
N_FEAT = len(FEAT_NAMES)


def _sample_entropy(x, m=2, r_factor=0.2, max_n=300):
    x = np.asarray(x, dtype=float)
    N = len(x)
    if N < 12:
        return np.nan
    if N > max_n:
        x = x[:max_n]; N = max_n
    r = r_factor * np.std(x)
    if r < 1e-9:
        return 0.0
    def _count(mm):
        templ = np.array([x[i:i + mm] for i in range(N - mm)])
        c = 0
        for i in range(len(templ) - 1):
            d = np.max(np.abs(templ[i + 1:] - templ[i]), axis=1)
            c += np.sum(d < r)
        return c
    B = _count(m); A = _count(m + 1)
    if B == 0:
        return np.nan
    return float(-np.log(A / B)) if A > 0 else np.nan


def rr_window_features(rr_raw: list[float]) -> np.ndarray:
    out = np.full(N_FEAT, np.nan)
    rr = clean_rr([float(x) for x in rr_raw])
    out[0] = len(rr)
    if len(rr) < 8:
        return out
    arr = np.asarray(rr, dtype=float)
    td = time_domain_hrv(rr)
    if td["rmssd"] is not None:
        out[1] = td["rmssd"]; out[2] = td["sdnn"]; out[3] = td["pnn50"]
        out[4] = td["mean_hr"]
    fd = freq_domain_hrv(rr)
    if fd["lf"] is not None:
        out[5] = fd["lf"]; out[6] = fd["hf"]
        out[7] = fd["lf_hf"] if fd["lf_hf"] is not None else np.nan
        out[8] = fd["total_power"]
    bs = baevsky_si(rr)
    if bs["si"] is not None:
        out[9] = bs["si"]; out[10] = bs["sqrt_si"]
    out[11] = float(np.median(arr))
    out[12] = float(np.percentile(arr, 75) - np.percentile(arr, 25))
    mean_rr = float(arr.mean())
    if out[1] is not None and not np.isnan(out[1]) and mean_rr > 0:
        out[13] = out[1] / mean_rr
    out[14] = _sample_entropy(arr)
    return out


def main():
    t0 = time.time()
    d = np.load(DATASET, allow_pickle=True)
    ts = d["timestamps"].astype(np.int64)
    nid = d["night_ids"].astype(np.int64)
    N = len(ts)
    print(f"dataset rows={N} nights={len(set(nid.tolist()))}", flush=True)

    con = sqlite3.connect(str(DB))
    cur = con.cursor()

    R = np.full((N, N_FEAT), np.nan)
    # Process per night to bound DB queries; pull all RR rows in the night's
    # window span once, then slice per window in numpy.
    for night in sorted(set(nid.tolist())):
        sel = np.where(nid == night)[0]
        wts = ts[sel]
        lo = int(wts.min())
        hi = int(wts.max()) + WINDOW_SEC
        cur.execute(
            """SELECT timestamp, rr1Ms, rr2Ms FROM sensor_records
               WHERE timestamp >= ? AND timestamp < ?
               ORDER BY timestamp""", (lo, hi))
        rows = cur.fetchall()
        if not rows:
            continue
        rt = np.array([r[0] for r in rows], dtype=np.int64)
        r1 = np.array([r[1] if r[1] is not None else 0 for r in rows], dtype=float)
        r2 = np.array([r[2] if r[2] is not None else 0 for r in rows], dtype=float)
        for i, w in zip(sel, wts):
            m = (rt >= w) & (rt < w + WINDOW_SEC)
            if not m.any():
                R[i, 0] = 0.0
                continue
            # interleave rr1 then rr2 in time order to approximate the beat stream
            block = []
            for a, b in zip(r1[m], r2[m]):
                if a > 0:
                    block.append(a)
                if b > 0:
                    block.append(b)
            R[i] = rr_window_features(block)
    con.close()

    # ── per-night z-scoring of the SAME features (group = night) ──
    R_z = np.full_like(R, 0.0)
    for night in sorted(set(nid.tolist())):
        sel = np.where(nid == night)[0]
        block = R[sel]
        mu = np.nanmean(block, axis=0)
        sd = np.nanstd(block, axis=0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        z = (block - mu) / sd
        R_z[sel] = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    cov = np.mean(R[:, 0] >= 8)
    print(f"windows with >=8 clean RR: {cov*100:.1f}%  median rr_n={np.nanmedian(R[:,0]):.0f}")
    np.savez_compressed(OUT, R=R, R_z=R_z, feat_names=np.array(FEAT_NAMES),
                        ts=ts, night_ids=nid)
    print(f"saved {OUT}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
