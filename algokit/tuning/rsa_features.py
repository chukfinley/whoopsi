"""Can respiration, recovered from beat-to-beat RR, separate REM from light?

The nearest-neighbour analysis showed 42.8% of REM windows sit among light
windows in the current feature space — they are not merely similar, they are
indistinguishable. Physiologically they are not: NREM breathing is regular,
REM breathing is irregular, and that irregularity is written into the RR series
as respiratory sinus arrhythmia.

The unified database carries real beat-to-beat RR (roughly 15-20k beats a
night). The shipped feature set uses it for RMSSD and SDNN, which measure the
*amount* of variability but not its *regularity in time* — exactly the part
that distinguishes the two stages.

This builds respiration-shaped features per 2-minute window and asks one
question: do they separate REM from light better than what we already have?
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/git/whoop/algokit/src")
from algokit.core import io
from algokit.core.types import Profile

WINDOW_S = 120


def rr_series(db, start, end):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query(
            "SELECT timestamp, rr1Ms, rr2Ms, rr3Ms FROM sensor_records "
            "WHERE timestamp >= ? AND timestamp < ? ORDER BY timestamp",
            con, params=(int(start), int(end)))
    finally:
        con.close()
    rows = []
    for c in ("rr1Ms", "rr2Ms", "rr3Ms"):
        m = (df[c] > 300) & (df[c] < 2000)
        if m.any():
            rows.append(pd.DataFrame({"ts": df.timestamp[m].astype(np.int64),
                                      "rr": df[c][m].astype(float)}))
    if not rows:
        return np.array([]), np.array([])
    out = pd.concat(rows).sort_values("ts")
    return out.ts.to_numpy(), out.rr.to_numpy()


def respiration_features(rr: np.ndarray) -> dict:
    """RR series -> breathing-shaped descriptors.

    The RR series is resampled onto an even time base (it is a beat series, not
    a time series) and the respiratory band, 0.15-0.40 Hz, is examined. What
    matters is not how much power is there but how *concentrated* it is: regular
    breathing puts its energy in a narrow peak, irregular breathing smears it.
    """
    n = len(rr)
    if n < 30:
        return {}
    t = np.cumsum(rr) / 1000.0
    fs = 4.0
    grid = np.arange(t[0], t[-1], 1.0 / fs)
    if len(grid) < 32:
        return {}
    x = np.interp(grid, t, rr)
    x = x - x.mean()
    if x.std() < 1e-9:
        return {}

    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win)) ** 2
    freq = np.fft.rfftfreq(len(x), 1.0 / fs)
    band = (freq >= 0.15) & (freq <= 0.40)
    if band.sum() < 3:
        return {}
    p = spec[band]
    f = freq[band]
    total = spec[(freq > 0.04) & (freq <= 0.40)].sum() + 1e-12
    resp_power = p.sum()
    peak_i = int(np.argmax(p))

    # spectral entropy of the respiratory band: low = one clean breathing rate,
    # high = smeared, which is the REM signature
    pn = p / (p.sum() + 1e-12)
    entropy = float(-(pn * np.log(pn + 1e-12)).sum() / np.log(len(pn)))
    # how much of the band sits in the peak
    concentration = float(p[peak_i] / (p.sum() + 1e-12))
    # breath-to-breath interval variability, from zero crossings
    zc = np.where(np.diff(np.signbit(x)))[0]
    if len(zc) > 3:
        ibi = np.diff(zc) * 2.0 / fs
        breath_cv = float(np.std(ibi) / (np.mean(ibi) + 1e-9))
    else:
        breath_cv = np.nan
    return {
        "resp_rate_hz": float(f[peak_i]),
        "resp_power_frac": float(resp_power / total),
        "resp_entropy": entropy,
        "resp_concentration": concentration,
        "breath_cv": breath_cv,
    }


gt = io.load_ground_truth()
days = [d for d in io.available_days(min_records=20000) if d in gt and gt[d].hypnogram]
print(f"building respiration features over {len(days)} nights\n")

recs = []
for d in days:
    g = gt[d].hypnogram
    gs, ge = g.start_ts, g.start_ts + len(g) * 60
    ts, rr = rr_series(io.DEFAULT_DB, gs, ge)
    if len(rr) < 500:
        continue
    for w0 in range(gs, ge - WINDOW_S, WINDOW_S):
        m = (ts >= w0) & (ts < w0 + WINDOW_S)
        if m.sum() < 30:
            continue
        f = respiration_features(rr[m])
        if not f:
            continue
        stage = g.at(w0 + WINDOW_S // 2)
        if stage is None:
            continue
        f["stage"] = stage
        recs.append(f)

df = pd.DataFrame(recs)
print(f"{len(df)} windows with usable RR\n")
print(df.groupby("stage")[["resp_rate_hz", "resp_power_frac", "resp_entropy",
                           "resp_concentration", "breath_cv"]].mean().round(4))

print("\nREM vs LIGHT separation (Cohen's d) — the pair the model cannot tell apart:")
a = df[df.stage == "rem"]
b = df[df.stage == "light"]
for c in ("resp_rate_hz", "resp_power_frac", "resp_entropy", "resp_concentration", "breath_cv"):
    x, y = a[c].dropna(), b[c].dropna()
    if len(x) < 50 or len(y) < 50:
        continue
    sd = np.sqrt((x.var() + y.var()) / 2)
    d_ = abs(x.mean() - y.mean()) / max(sd, 1e-12)
    print(f"  {c:<20} d={d_:.3f}")
print("\n  for reference, the best existing feature separates rem/light at d=0.06")
