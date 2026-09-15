"""Activity counts.

Every classic actigraphy algorithm is defined on "activity counts" — the
proprietary integer a Actiwatch/Actigraph emits per epoch. Counts are NOT a
physical unit: each vendor's band scales them differently, which is exactly
why a published threshold ported to new hardware needs recalibrating rather
than trusting.

We derive a count proxy from the accelerometer and expose the scale as an
explicit parameter instead of hiding it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...core.types import Samples


@dataclass
class CountParams:
    epoch_s: int = 60
    mode: str = "integral"   # "integral" (mean |movement|) or "zcm" (zero crossings)
    zcm_threshold: float = 0.01
    # Fixed counts-per-g scale. Only used when auto_scale is off.
    scale: float = 4000.0
    # Auto-calibration. Counts are not a physical unit, so a published
    # threshold cannot be ported without fixing the scale first.
    #
    # Two corrections, in this order:
    #   1. Floor removal. A real actigraph reads ~0 when the wrist is still.
    #      This band never does: its per-epoch motion sits well above zero even
    #      in deep sleep. Subtracting the night's own low quantile restores the
    #      "quiet means zero" property that every published threshold assumes.
    #      Without this, Cole-Kripke calls an entire night awake no matter how
    #      the scale is set.
    #   2. Scale. Then stretch so the night's `ref_quantile` lands on
    #      `ref_value`, putting the dynamic range where the 1992 constants live.
    auto_scale: bool = True
    floor_quantile: float = 0.10
    ref_quantile: float = 0.90
    ref_value: float = 60.0


def activity_counts(samples: Samples, start_ts: int, end_ts: int,
                    p: CountParams | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Returns (epoch_start_ts, counts). Epochs with no data get 0."""
    p = p or CountParams()
    n = max(0, int((end_ts - start_ts) // p.epoch_s))
    ts = start_ts + np.arange(n) * p.epoch_s
    counts = np.zeros(n, dtype=float)
    df = samples.df
    if df.empty or n == 0:
        return ts, counts

    mv = np.abs(df["movement"].to_numpy(dtype=float)) if "movement" in df else np.zeros(len(df))
    mv = np.nan_to_num(mv, nan=0.0)
    idx = ((df["ts"].to_numpy() - start_ts) // p.epoch_s).astype(int)
    ok = (idx >= 0) & (idx < n)
    idx, mv = idx[ok], mv[ok]

    import pandas as pd
    if p.mode == "zcm":
        g = pd.DataFrame({"i": idx, "m": (mv > p.zcm_threshold).astype(float)}).groupby("i").m.sum()
        counts[g.index.values] = g.values
        return ts, counts

    g = pd.DataFrame({"i": idx, "m": mv}).groupby("i").m.mean()
    raw = np.zeros(n, dtype=float)
    raw[g.index.values] = g.values

    if not p.auto_scale:
        return ts, raw * p.scale

    nz = raw[raw > 0]
    if len(nz) < 10:
        return ts, raw * p.scale
    floor = float(np.quantile(nz, p.floor_quantile))
    adj = np.clip(raw - floor, 0.0, None)
    ref = float(np.quantile(adj, p.ref_quantile))
    if ref <= 0:
        return ts, adj * p.scale
    return ts, adj * (p.ref_value / ref)
