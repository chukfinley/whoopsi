"""The contract every metric module implements, plus shared helpers.

Each module under metrics/ exposes:

    def compute(ctx: DayContext) -> dict: ...

It returns a JSON-serializable dict for its slice of the day report. It MAY also
write intermediate results into ctx.extras[<name>] for downstream modules to use
(e.g. the sleep module publishes the detected sleep window + hypnogram, which
vitals/stress/recovery consume).

Module run order (set in pipeline.py) guarantees that producers run before
consumers:  sleep -> vitals -> stress -> calories -> steps -> recovery -> strain
-> (trends runs separately, across all days).
"""

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class DayContext:
    date: str                              # "2026-01-28" (local)
    day_df: pd.DataFrame                   # sensor rows for this local calendar day
    sensor_df: pd.DataFrame                # ALL sensor rows (for sleep window spanning midnight, baselines)
    gt: dict                               # Whoop ground truth for this date (may be {})
    # Filled by the sleep module, consumed by vitals/stress/recovery:
    sleep_df: pd.DataFrame | None = None   # sensor rows inside the detected sleep window
    extras: dict = field(default_factory=dict)  # cross-module shared outputs

    def night_df(self) -> pd.DataFrame:
        """Sensor rows from prev-day 18:00 to this-day 14:00 (epoch-based), the
        search span for sleep-window detection. Always available even before the
        sleep module runs."""
        ts0 = pd.Timestamp(self.date).timestamp() - 6 * 3600      # prev day 18:00 local
        ts1 = pd.Timestamp(self.date).timestamp() + 14 * 3600     # this day 14:00 local
        df = self.sensor_df
        return df[(df["timestamp"] >= ts0) & (df["timestamp"] < ts1)].copy()


def cmp_block(ours, whoop, *, round_to: int | None = None) -> dict:
    """Build the standard {value, whoop, delta} comparison block.
    delta = ours - whoop (None if either side missing)."""
    def _r(x):
        if x is None:
            return None
        return round(float(x), round_to) if round_to is not None else x
    o = _r(ours)
    w = _r(whoop)
    delta = None
    if o is not None and w is not None:
        delta = _r(o - w) if round_to is not None else (o - w)
    return {"value": o, "whoop": w, "delta": delta}
