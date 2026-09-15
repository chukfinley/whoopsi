"""algo12 — the project's champion stager, wrapped for this toolkit.

The model itself lives in `algorithms/algo12_seq/` and is not duplicated here:
this is an adapter so that algo12 is measured against the same ground truth,
through the same evaluator and in the same UI as everything else. Comparing it
to a number produced by a different harness is how you end up arguing about
methodology instead of about algorithms.

Upstream reports (see `algorithms/CLAUDE.md`): 77.28% OOF, 5-fold GroupKFold,
78 nights, min-recall 74.0%. Whatever this adapter measures is *not* that
number — it is out-of-the-box performance on whatever window it is handed.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

from ...core.base import SleepStageAlgorithm
from ...core.cache import disk_cached, source_fingerprint
from ...core.io import DEFAULT_DB, REPO_ROOT, load_raw_night
from ...core.registry import register
from ...core.types import Hypnogram, NightInput, Stage

ALGO12_DIR = REPO_ROOT / "algorithms" / "algo12_seq"
# algo12 emits 0=awake, 1=light, 2=deep, 3=rem.
#
# Its windows are WINDOW_SEC=120 wide but step STRIDE_SEC=60, so they overlap
# and a prediction lands every 60 seconds, not every 120. Binning them at 120
# collapses each pair onto one slot and silently discards half the timeline —
# which hurts wake most, since half of Whoop's wake bouts are a single minute
# long. The epoch here is the STRIDE, not the window width.
PHASE: dict[int, Stage] = {0: "wake", 1: "light", 2: "deep", 3: "rem"}
WINDOW_S = 60


def _ensure_path() -> None:
    for p in (ALGO12_DIR, ALGO12_DIR.parent):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


@register
class Algo12(SleepStageAlgorithm):
    name = "algo12"
    version = "v3"
    # The cache key for the base forward pass. Variants override `version` for
    # display but must NOT override this, or each one gets its own copy of an
    # identical prediction and the sharing is lost.
    base_version = "v3"
    source = "algorithms/algo12_seq (CascadeModelV3: base4 + gates + HSMM Viterbi)"
    license = "ours"
    epoch_s = WINDOW_S

    def __init__(self) -> None:
        self._model = None

    @property
    def model(self):
        if self._model is None:
            _ensure_path()
            from predict_v3 import CascadeModelV3
            self._model = CascadeModelV3()
        return self._model

    @staticmethod
    def _quiet():
        # The shipped boosters were fitted on named columns and are called with
        # a bare array; the warning fires once per window and drowns everything
        # else in a 76-night run.
        warnings.filterwarnings(
            "ignore", message="X does not have valid feature names",
            category=UserWarning)

    def _raw_predict(self, start_ts: int, end_ts: int):
        """Base model output for one window, cached.

        Every variant of algo12 runs this identical forward pass, and the
        feature extraction inside it dominates the runtime of a whole-dataset
        run. Caching it means a variant costs its post-processing and nothing
        else, which is what makes iterating on variants practical.
        """
        def compute():
            self._quiet()
            df = load_raw_night(start_ts, end_ts)
            if df.empty:
                return [], []
            ts, labels = self.model.predict(df, start_ts, end_ts)
            return [int(t) for t in ts], [int(v) for v in labels]

        return disk_cached("algo12_raw", int(start_ts), int(end_ts), self.base_version,
                           source_fingerprint(DEFAULT_DB), compute=compute)

    def stage_night(self, night: NightInput) -> Hypnogram:
        ts, labels = self._raw_predict(night.start_ts, night.end_ts)
        if not len(ts):
            return Hypnogram(night.start_ts, self.epoch_s, [])

        # algo12 strides its own windows and can skip sparse ones, so rebuild a
        # regular grid rather than assuming one label per epoch.
        start = int(ts[0])
        n = max(1, int((night.end_ts - start) // self.epoch_s))
        stages: list[Stage] = ["wake"] * n
        for t, lab in zip(ts, labels):
            i = int((int(t) - start) // self.epoch_s)
            if 0 <= i < n:
                stages[i] = PHASE.get(int(lab), "light")
        return Hypnogram(start, self.epoch_s, stages)
