"""algo_sleepwindow — onset/offset only, and it is the good one.

The model lives in `algorithms/algo_sleepwindow/`. It answers a different
question from every stager here: not "what stage is this epoch" but "when did
the night start and end". Measured against the epoch-level Whoop hypnogram over
76 nights, its onset median error is -2 min with 92% inside +-30 min, where the
quiet-bout detector reconstructed for GenieMax sits at 90 min MAE.

That is why it is wired in as the toolkit's default window provider: every
stager was being handed the wrong six hours.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from ...core.io import DEFAULT_DB, REPO_ROOT
from ...core.types import Samples

SW_DIR = REPO_ROOT / "algorithms" / "algo_sleepwindow"


def _ensure_path() -> None:
    for p in (SW_DIR.parent, SW_DIR):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


@lru_cache(maxsize=1)
def _bundle():
    import joblib
    _ensure_path()
    from algo_sleepwindow import predict as P
    return joblib.load(P.MODEL_PATH)


@lru_cache(maxsize=1)
def _records(lo: int, hi: int):
    _ensure_path()
    from algo_sleepwindow import detect as D
    return D.load_records(str(DEFAULT_DB), lo, hi)


def detect_window(day_iso: str, search_lo: int, search_hi: int) -> tuple[int, int] | None:
    """Onset/offset for one night, or None when the model declines."""
    _ensure_path()
    from algo_sleepwindow import predict as P
    try:
        r = P.detect_night(_bundle(), _records(int(search_lo), int(search_hi)), day_iso)
    except Exception:
        return None
    if not r:
        return None
    return int(r["onset_ts"]), int(r["offset_ts"])


def available() -> bool:
    try:
        _ensure_path()
        from algo_sleepwindow import predict as P
        return Path(P.MODEL_PATH).exists()
    except Exception:
        return False
