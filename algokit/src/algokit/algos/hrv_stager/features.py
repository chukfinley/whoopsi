"""Per-epoch features, z-scored **within the night**.

Which features to use was not guessed. Measured over 34k epochs of 76 nights
against Whoop's own hypnogram, separation between stages (Cohen's d) came out:

                     deep/light   deep/rem   light/rem   wake/light
    rmssd_z             1.28        1.08        0.06        0.02
    hr_std_z            0.68        1.17        0.41        0.47
    hr_z                0.62        0.14        0.64        0.59
    motion_pctl         0.01        0.03        0.02        0.37

Two conclusions drive this algorithm:

  * Beat-to-beat variability inside the epoch is the strongest stage signal by
    a wide margin, and HR *level* is secondary.
  * Motion separates sleep from wake a little and separates sleep stages from
    each other **not at all** (d around 0.02). It is used only for wake.

Also worth stating plainly because it contradicts the obvious intuition: in
this data deep sleep does not have the lowest heart rate. Deep sits slightly
*above* the night's mean (hr_z +0.21) and light sits below it (-0.30). Any rule
built on "deep = heart rate at the floor" scores deep near zero here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ...core.types import Samples


@dataclass
class EpochFeatures:
    ts: np.ndarray
    valid: np.ndarray
    hr_z: np.ndarray
    hr_std_z: np.ndarray
    rmssd_z: np.ndarray
    motion_pctl: np.ndarray
    hr_mean: np.ndarray


def _z(x: np.ndarray) -> np.ndarray:
    m = np.isfinite(x)
    if m.sum() < 5:
        return np.zeros_like(x)
    mu, sd = float(np.mean(x[m])), float(np.std(x[m]))
    out = np.zeros_like(x)
    out[m] = (x[m] - mu) / max(sd, 1e-6)
    return out


def build(samples: Samples, start_ts: int, end_ts: int, epoch_s: int = 60) -> EpochFeatures:
    n = max(0, int((end_ts - start_ts) // epoch_s))
    ts = start_ts + np.arange(n) * epoch_s
    hr_mean = np.full(n, np.nan)
    hr_std = np.full(n, np.nan)
    rmssd = np.full(n, np.nan)
    motion = np.full(n, np.nan)

    df = samples.df
    if not df.empty and n:
        idx = ((df["ts"].to_numpy() - start_ts) // epoch_s).astype(int)
        ok = (idx >= 0) & (idx < n)
        idx = idx[ok]
        hr = df["hr"].to_numpy(dtype=float)[ok]
        mv = (np.abs(df["movement"].to_numpy(dtype=float)[ok])
              if "movement" in df else np.zeros(ok.sum()))
        good = np.isfinite(hr) & (hr > 25)
        if good.any():
            g = pd.DataFrame({"i": idx[good], "h": hr[good]}).groupby("i").h
            mu, sd = g.mean(), g.std()
            hr_mean[mu.index.values] = mu.values
            hr_std[sd.index.values] = np.nan_to_num(sd.values, nan=0.0)
        mok = np.isfinite(mv)
        if mok.any():
            g = pd.DataFrame({"i": idx[mok], "m": mv[mok]}).groupby("i").m.std()
            motion[g.index.values] = np.nan_to_num(g.values, nan=0.0)

    if not samples.rr.empty and n:
        from ..geniemax.hrv import clean_rr, rmssd as _rmssd
        ridx = ((samples.rr["ts"].to_numpy() - start_ts) // epoch_s).astype(int)
        ok = (ridx >= 0) & (ridx < n)
        vals = samples.rr["rr_ms"].to_numpy(dtype=float)[ok]
        for i, grp in pd.DataFrame({"i": ridx[ok], "v": vals}).groupby("i").v:
            rr = clean_rr(grp.to_numpy())
            if len(rr) >= 5:
                rmssd[i] = _rmssd(rr)

    # A missing RMSSD must not read as "very low" (which would mean deep), so
    # it lands at the night's own median instead of at zero.
    if np.isfinite(rmssd).sum() >= 5:
        rmssd = np.where(np.isfinite(rmssd), rmssd, np.nanmedian(rmssd))
    motion_pctl = pd.Series(motion).rank(pct=True).to_numpy()
    motion_pctl = np.where(np.isfinite(motion_pctl), motion_pctl, 0.5)

    return EpochFeatures(
        ts=ts,
        valid=np.isfinite(hr_mean),
        hr_z=_z(hr_mean),
        hr_std_z=_z(hr_std),
        rmssd_z=_z(rmssd),
        motion_pctl=motion_pctl,
        hr_mean=hr_mean,
    )
