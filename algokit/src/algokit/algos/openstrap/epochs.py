"""Per-minute rollups, the unit OpenStrap works in."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ...core.types import Samples


@dataclass
class Minute:
    ts: int
    hr_avg: float
    activity: float   # actigraphy = stddev of |accel|-1 (g) inside the minute
    wrist_on: bool


HR_MIN_WORN = 30.0


def build_minutes(samples: Samples, start_ts: int | None = None,
                  end_ts: int | None = None) -> list[Minute]:
    df = samples.df
    if df.empty:
        return []
    ts = df["ts"].to_numpy(dtype=np.int64)
    if start_ts is None:
        start_ts = int(ts[0])
    if end_ts is None:
        end_ts = int(ts[-1]) + 60
    n = max(0, int((end_ts - start_ts) // 60))
    if n == 0:
        return []

    hr = df["hr"].to_numpy(dtype=float)
    mv = np.abs(df["movement"].to_numpy(dtype=float)) if "movement" in df else np.zeros(len(df))
    idx = ((ts - start_ts) // 60).astype(int)
    ok = (idx >= 0) & (idx < n)
    idx, hr, mv = idx[ok], hr[ok], mv[ok]

    hr_avg = np.zeros(n)
    activity = np.zeros(n)
    worn = np.zeros(n, dtype=bool)

    valid_hr = np.isfinite(hr) & (hr > HR_MIN_WORN)
    if valid_hr.any():
        g = pd.DataFrame({"i": idx[valid_hr], "h": hr[valid_hr]}).groupby("i").h.mean()
        hr_avg[g.index.values] = g.values
        worn[g.index.values] = True
    valid_mv = np.isfinite(mv)
    if valid_mv.any():
        g = pd.DataFrame({"i": idx[valid_mv], "m": mv[valid_mv]}).groupby("i").m.std()
        vals = np.nan_to_num(g.values, nan=0.0)
        activity[g.index.values] = vals

    return [Minute(int(start_ts + i * 60), float(hr_avg[i]), float(activity[i]), bool(worn[i]))
            for i in range(n)]
