"""Create a new algorithm package from a template.

Extensibility is the point of this toolkit, so adding an algorithm should not
involve copying a neighbour and deleting the parts that do not apply.
"""
from __future__ import annotations

import re
from pathlib import Path

ALGOS_DIR = Path(__file__).resolve().parent / "algos"

ALGORITHM_PY = '''"""{title} — one-line description of what this models.

Source: {source}
"""
from __future__ import annotations

import numpy as np

from ...core.base import DailyScoreAlgorithm, SleepStageAlgorithm
from ...core.registry import register
from ...core.types import DailyScores, DayInput, Hypnogram, NightInput, Profile, Stage


@register
class {cls}({bases}):
    name = "{name}"
    version = "0.1"
    source = "{source}"
    license = ""
    epoch_s = 60

    def __init__(self, profile: Profile | None = None) -> None:
        self.profile = profile or Profile()
        self.reset()

    def reset(self) -> None:
        """Clear anything carried between days (baselines, rolling load)."""
        pass
{body}'''

STAGE_BODY = '''
    def stage_night(self, night: NightInput) -> Hypnogram:
        """Return one Stage per `self.epoch_s` seconds, starting at
        night.start_ts. Remember: thresholds on this band must be quantiles of
        the night itself, never absolute values."""
        n = max(0, (night.end_ts - night.start_ts) // self.epoch_s)
        stages: list[Stage] = ["wake"] * n
        # TODO: the actual model
        return Hypnogram(night.start_ts, self.epoch_s, stages)
'''

DAILY_BODY = '''
    def score_day(self, day: DayInput) -> DailyScores:
        """Report only what this algorithm actually models — every field is
        optional and the evaluator scores just the ones you fill in."""
        out = DailyScores(day=day.day)
        # TODO: the actual model
        return out
'''

INIT_PY = '''"""{title} — short description."""
from .algorithm import {cls}  # noqa: F401

__all__ = ["{cls}"]
'''


def _class_name(name: str) -> str:
    return "".join(p.capitalize() for p in re.split(r"[_\\-\\s]+", name) if p)


def create(name: str, kind: str = "both", source: str = "TODO: paper or repo") -> Path:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("name must be lower_snake_case, e.g. my_algo")
    target = ALGOS_DIR / name
    if target.exists():
        raise FileExistsError(f"{target} already exists")

    bases = {"stages": "SleepStageAlgorithm",
             "daily": "DailyScoreAlgorithm",
             "both": "DailyScoreAlgorithm, SleepStageAlgorithm"}[kind]
    body = ""
    if kind in ("stages", "both"):
        body += STAGE_BODY
    if kind in ("daily", "both"):
        body += DAILY_BODY

    cls = _class_name(name)
    title = name.replace("_", " ")
    target.mkdir(parents=True)
    (target / "algorithm.py").write_text(
        ALGORITHM_PY.format(title=title, cls=cls, bases=bases, name=name,
                            source=source, body=body))
    (target / "__init__.py").write_text(INIT_PY.format(title=title, cls=cls))

    _register_in_package_init(name)
    return target


def _register_in_package_init(name: str) -> None:
    """Add the new package to `algos/__init__.py` so the registry sees it."""
    init = ALGOS_DIR / "__init__.py"
    text = init.read_text()
    m = re.search(r"^from \. import (.+?)(\s+# noqa.*)?$", text, re.M)
    if not m:
        return
    mods = sorted(set([p.strip() for p in m.group(1).split(",")] + [name]))
    text = text[:m.start()] + f"from . import {', '.join(mods)}  # noqa: F401" + text[m.end():]
    text = re.sub(r"__all__ = \[[^\]]*\]",
                  "__all__ = [" + ", ".join(f'"{x}"' for x in mods) + "]", text)
    init.write_text(text)
