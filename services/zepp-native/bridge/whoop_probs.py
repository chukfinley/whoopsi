"""Derive per-minute deep/REM/awake probability bytes for Zepp's algo record
from Whoop's rich raw signal (beat-to-beat RR -> HRV, HR, movement).

Zepp's band normally fills algo-record bytes 5 (deepProb) and 6 (remProb) from
on-band PPG/HRV. Whoop gives us the same underlying signal (RR intervals), so we
compute those probabilities ourselves and feed the phone algo in its intended
"smart band" mode. Empirically byte5 is consumed (feeding it lifts Deep recall
0%->82%); byte6/awake handling per STAGE_INPUT_SPEC.md.

All arrays are per-minute, indexed 0..N-1 from a base unix timestamp.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

DB = Path("/home/user/git/whoop/algorithms/data/raw/whoop_unified.db")


def load_beats(base_ts: int, n_min: int, db: Path = DB):
    """Return (sec_offset[], rr_ms[]) for all beats in [base_ts, base_ts+n_min*60)."""
    lo, hi = int(base_ts), int(base_ts + n_min * 60)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT timestamp, rr1Ms, rr2Ms, rr3Ms FROM sensor_records "
        "WHERE timestamp>=? AND timestamp<? AND rrCount>0", (lo, hi)).fetchall()
    con.close()
    ts, rr = [], []
    for t, a, b, c in rows:
        for v in (a, b, c):
            if v and 300 < v < 2000:   # plausible RR ms (30-200 bpm)
                ts.append(t); rr.append(v)
    return np.asarray(ts, float), np.asarray(rr, float)


def per_minute_rmssd(base_ts: int, n_min: int, win_min: int = 5, db: Path = DB):
    """Per-minute RMSSD (ms) over a centered win_min window; NaN where too few beats."""
    ts, rr = load_beats(base_ts, n_min, db)
    out = np.full(n_min, np.nan)
    if ts.size < 10:
        return out
    minute = ((ts - base_ts) // 60).astype(int)
    half = win_min // 2
    for i in range(n_min):
        sel = (minute >= i - half) & (minute <= i + half)
        w = rr[sel]
        if w.size < 6:
            continue
        # physiological window + light ectopic reject, then RMSSD of successive diffs
        m = np.median(w)
        w = w[(w >= 0.7 * m) & (w <= 1.5 * m)]
        if w.size < 5:
            continue
        d = np.diff(w)
        out[i] = float(np.sqrt(np.mean(d * d)))
    return out


def _znan(x):
    x = np.asarray(x, float)
    m = np.nanmean(x); s = np.nanstd(x)
    if not np.isfinite(s) or s < 1e-6:
        return np.zeros_like(x)
    z = (x - m) / s
    return np.nan_to_num(z, nan=0.0)


def deep_prob(hr, rmssd, w_hr=1.0, w_hrv=1.0, slope=1.3):
    """Per-minute deep-sleep probability byte (0..255).

    Deep sleep = HR well below the night baseline AND HRV (RMSSD) high.
    Uses per-night z-scores so it is subject/night agnostic.
    """
    hr = np.asarray(hr, float)
    hr_z = _znan(np.where((hr > 30) & (hr < 200), hr, np.nan))
    hrv_z = _znan(rmssd)
    score = w_hr * (-hr_z) + w_hrv * hrv_z          # high when low HR + high HRV
    p = 1.0 / (1.0 + np.exp(-slope * score))         # sigmoid -> 0..1
    return np.clip(p * 255, 0, 255).astype(np.uint8)


def rem_prob(hr, rmssd, hr_std, slope=1.3):
    """Per-minute REM probability byte (0..255).

    REM = HR closer to wake (not deep) + irregular HR (higher short-term std) +
    moderate/low HRV. Heuristic; refine per STAGE_INPUT_SPEC.md.
    """
    hr = np.asarray(hr, float)
    hr_z = _znan(np.where((hr > 30) & (hr < 200), hr, np.nan))
    std_z = _znan(hr_std)
    hrv_z = _znan(rmssd)
    score = 0.6 * hr_z + 1.0 * std_z - 0.5 * hrv_z
    p = 1.0 / (1.0 + np.exp(-slope * score))
    return np.clip(p * 255, 0, 255).astype(np.uint8)
