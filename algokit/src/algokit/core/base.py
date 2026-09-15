"""The two algorithm kinds. Every algorithm implements one or both."""
from __future__ import annotations

from abc import ABC, abstractmethod

from .types import DailyScores, DayInput, Hypnogram, NightInput


class Algorithm(ABC):
    """Common metadata. Subclass DailyScoreAlgorithm or SleepStageAlgorithm
    (or both) rather than this directly."""

    name: str = "unnamed"
    version: str = "0"
    source: str = ""       # where the math comes from (paper, repo, doc)
    license: str = ""

    def describe(self) -> str:
        kinds = []
        if isinstance(self, DailyScoreAlgorithm):
            kinds.append("daily")
        if isinstance(self, SleepStageAlgorithm):
            kinds.append("stages")
        return f"{self.name} v{self.version} [{'+'.join(kinds) or 'none'}] — {self.source}"


class DailyScoreAlgorithm(Algorithm):
    """Emits per-day numbers: recovery, strain, sleep score, ..."""

    @abstractmethod
    def score_day(self, day: DayInput) -> DailyScores:
        ...


class SleepStageAlgorithm(Algorithm):
    """Emits a hypnogram for one night."""

    epoch_s: int = 30

    @abstractmethod
    def stage_night(self, night: NightInput) -> Hypnogram:
        ...
