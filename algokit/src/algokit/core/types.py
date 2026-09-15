"""Canonical data types every algorithm in this toolkit speaks.

An algorithm never touches a database, a BLE frame or a vendor API. It gets a
`DayInput` / `NightInput` and returns `DailyScores` / `Hypnogram`. That is the
whole contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal, Sequence

import numpy as np
import pandas as pd

Stage = Literal["wake", "light", "deep", "rem"]
STAGES: tuple[Stage, ...] = ("wake", "light", "deep", "rem")

Sex = Literal["male", "female"]


@dataclass(frozen=True)
class Profile:
    """Anthropometrics the published formulas need. Nothing here is optional
    in the source papers, so we keep explicit defaults and let the caller
    override them rather than silently guessing per-call."""

    age: float = 30.0
    weight_kg: float = 75.0
    height_cm: float = 178.0
    sex: Sex = "male"
    body_fat: float | None = None  # 0..1, enables Katch-McArdle

    @property
    def lean_mass_kg(self) -> float | None:
        if self.body_fat is None:
            return None
        return self.weight_kg * (1.0 - self.body_fat)


@dataclass
class Samples:
    """Per-second (or whatever the source gives) sensor samples for a window.

    Columns are canonical; an algorithm may use any subset. `ts` is unix
    seconds. `hr` is NaN when the band was not worn. `movement` is
    |accel| - 1 in g, already gravity-removed.
    """

    df: pd.DataFrame
    rr: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["ts", "rr_ms"]))

    COLUMNS = ("ts", "hr", "movement", "gyro", "spo2", "skin_temp")

    def __post_init__(self) -> None:
        missing = [c for c in ("ts", "hr") if c not in self.df.columns]
        if missing:
            raise ValueError(f"Samples.df missing required columns: {missing}")
        self.df = self.df.sort_values("ts").reset_index(drop=True)
        if not self.rr.empty:
            self.rr = self.rr.sort_values("ts").reset_index(drop=True)

    @property
    def empty(self) -> bool:
        return self.df.empty

    def between(self, start_ts: int, end_ts: int) -> "Samples":
        d = self.df[(self.df.ts >= start_ts) & (self.df.ts < end_ts)]
        r = self.rr[(self.rr.ts >= start_ts) & (self.rr.ts < end_ts)] if not self.rr.empty else self.rr
        return Samples(d.reset_index(drop=True), r.reset_index(drop=True))

    def rr_ms(self) -> np.ndarray:
        if self.rr.empty:
            return np.array([], dtype=float)
        return self.rr["rr_ms"].to_numpy(dtype=float)


@dataclass
class NightInput:
    """One sleep window handed to a sleep-staging algorithm."""

    day: date
    start_ts: int
    end_ts: int
    samples: Samples
    profile: Profile = field(default_factory=Profile)

    @property
    def duration_h(self) -> float:
        return (self.end_ts - self.start_ts) / 3600.0


@dataclass
class DayInput:
    """One calendar day handed to a daily-score algorithm.

    `night` is the sleep that *ended* on this day (i.e. last night).
    `history` carries the algorithm's own previously emitted scores, oldest
    first — that is how CTL/ATL/baselines get their memory without the
    algorithm reaching for global state.
    """

    day: date
    samples: Samples
    night: NightInput | None = None
    profile: Profile = field(default_factory=Profile)
    history: list["DailyScores"] = field(default_factory=list)


@dataclass
class Hypnogram:
    """Staged sleep. `epochs` are equal-length, `epoch_s` long, starting at
    `start_ts`."""

    start_ts: int
    epoch_s: int
    stages: list[Stage]

    def __len__(self) -> int:
        return len(self.stages)

    def durations_min(self) -> dict[str, float]:
        out = {s: 0.0 for s in STAGES}
        for s in self.stages:
            out[s] += self.epoch_s / 60.0
        return out

    def total_sleep_min(self) -> float:
        d = self.durations_min()
        return d["light"] + d["deep"] + d["rem"]

    def efficiency(self) -> float:
        total = len(self.stages) * self.epoch_s / 60.0
        return 0.0 if total == 0 else 100.0 * self.total_sleep_min() / total

    def at(self, ts: int) -> Stage | None:
        i = (ts - self.start_ts) // self.epoch_s
        if i < 0 or i >= len(self.stages):
            return None
        return self.stages[i]

    def resample(self, epoch_s: int) -> "Hypnogram":
        """Nearest-sample resampling onto a different epoch length."""
        if epoch_s == self.epoch_s:
            return self
        n = int(len(self.stages) * self.epoch_s / epoch_s)
        out: list[Stage] = []
        for i in range(n):
            src = int(i * epoch_s / self.epoch_s)
            out.append(self.stages[min(src, len(self.stages) - 1)])
        return Hypnogram(self.start_ts, epoch_s, out)


@dataclass
class DailyScores:
    """What a daily-score algorithm emits. Every field is optional — an
    algorithm reports only what it actually models, and the evaluator scores
    only what is present."""

    day: date
    recovery: float | None = None      # 0..100
    strain: float | None = None        # 0..21
    sleep_score: float | None = None   # 0..100
    readiness: float | None = None     # 0..100
    hrv_ms: float | None = None        # RMSSD
    rhr_bpm: float | None = None
    resp_rate: float | None = None
    efficiency: float | None = None    # 0..100
    calories_kcal: float | None = None
    vo2max: float | None = None
    fitness_age: float | None = None
    extra: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float | None]:
        d = {
            "recovery": self.recovery,
            "strain": self.strain,
            "sleep_score": self.sleep_score,
            "readiness": self.readiness,
            "hrv_ms": self.hrv_ms,
            "rhr_bpm": self.rhr_bpm,
            "resp_rate": self.resp_rate,
            "efficiency": self.efficiency,
            "calories_kcal": self.calories_kcal,
            "vo2max": self.vo2max,
            "fitness_age": self.fitness_age,
        }
        d.update(self.extra)
        return d


@dataclass
class GroundTruth:
    """Whoop's own published numbers for one day — the reference we score
    against. Same field names as DailyScores so comparison is trivial."""

    day: date
    recovery: float | None = None
    strain: float | None = None
    sleep_score: float | None = None
    hrv_ms: float | None = None
    rhr_bpm: float | None = None
    resp_rate: float | None = None
    efficiency: float | None = None
    stage_min: dict[str, float] = field(default_factory=dict)  # wake/light/deep/rem
    hypnogram: "Hypnogram | None" = None   # epoch-level truth, when available

    def as_dict(self) -> dict[str, float | None]:
        return {
            "recovery": self.recovery,
            "strain": self.strain,
            "sleep_score": self.sleep_score,
            "hrv_ms": self.hrv_ms,
            "rhr_bpm": self.rhr_bpm,
            "resp_rate": self.resp_rate,
            "efficiency": self.efficiency,
        }
