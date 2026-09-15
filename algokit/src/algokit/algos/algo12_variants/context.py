"""algo12.4 — a context model over the posterior sequence, replacing Viterbi.

The 4-class posterior already holds the true label in its top two for 95.7% of
windows, and 82% of the argmax errors have the truth ranked second. A Viterbi
with a fixed transition matrix cannot use that: it knows which stage tends to
follow which, but nothing about what the surrounding *evidence* looks like.

This second stage sees each window's posteriors together with its neighbours'
within +-8 windows and decides from the shape of that neighbourhood. Out of
fold it scores 79.47% against the shipped decoder's 77.28%, with wake recall
held at 73.1% against 74.3% — the first change in this project's tuning that
does not simply move recall from one stage to another.

The base models are untouched; this replaces only the decode step.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ...core.base import SleepStageAlgorithm
from ...core.io import REPO_ROOT, load_raw_night
from ...core.registry import register
from ...core.types import Hypnogram, NightInput, Stage
from ..algo12.algorithm import PHASE, Algo12, _ensure_path

TUNING = REPO_ROOT / "algokit" / "tuning"
MODEL = TUNING / "ctx_model.joblib"


def _bundle():
    import joblib
    if str(TUNING) not in sys.path:
        sys.path.insert(0, str(TUNING))
    return joblib.load(MODEL)


# Per-stage minimum bout length, in 60s windows. The context model classifies
# each window on its own, so nothing stops it emitting one-window flicker — and
# measured, its bouts come out too *short*: REM median 4 windows against a truth
# of 10, the opposite of the Viterbi it replaced, whose REM ran to 24. Absorbing
# runs below these lengths into the longer neighbour takes REM to 12 and lifts
# both kappa and the weakest stage.
MIN_RUN = {0: 1, 1: 2, 2: 1, 3: 2}


def enforce_min_run(labels: np.ndarray, min_run: dict) -> np.ndarray:
    """Absorb too-short runs into whichever neighbour is longer."""
    out = np.asarray(labels).copy()
    n = len(out)
    if n == 0:
        return out
    changed = True
    while changed:
        changed = False
        i = 0
        while i < n:
            j = i
            while j + 1 < n and out[j + 1] == out[i]:
                j += 1
            length = j - i + 1
            need = min_run.get(int(out[i]), 1)
            if length < need:
                left_len = right_len = -1
                if i > 0:
                    k = i - 1
                    while k > 0 and out[k - 1] == out[i - 1]:
                        k -= 1
                    left_len = i - k
                if j + 1 < n:
                    k = j + 1
                    while k + 1 < n and out[k + 1] == out[j + 1]:
                        k += 1
                    right_len = k - j
                if left_len >= right_len and left_len > 0:
                    out[i:j + 1] = out[i - 1]
                    changed = True
                elif right_len > 0:
                    out[i:j + 1] = out[j + 1]
                    changed = True
            i = j + 1
    return out


@register
class Algo12Context(Algo12, SleepStageAlgorithm):
    name = "algo12_ctx"
    version = "v3+ctx"
    source = "algo12 posteriors + a context model over the posterior sequence"
    license = "ours"
    base_version = "v3"

    def __init__(self) -> None:
        super().__init__()
        self._ctx = None

    @property
    def ctx(self):
        if self._ctx is None and MODEL.exists():
            self._ctx = _bundle()
        return self._ctx

    def stage_night(self, night: NightInput) -> Hypnogram:
        if self.ctx is None:
            # no trained stacker on disk — fall back rather than invent one
            return super().stage_night(night)

        self._quiet()
        df = load_raw_night(night.start_ts, night.end_ts)
        if df.empty:
            return Hypnogram(night.start_ts, self.epoch_s, [])

        m = self.model
        _X115, Xaug, tss = m._windows(df, night.start_ts, night.end_ts)
        if len(tss) == 0:
            return Hypnogram(night.start_ts, self.epoch_s, [])
        Xz = np.nan_to_num(m._add_znight(Xaug), nan=0.0, posinf=0.0, neginf=0.0)
        p4 = m.base4.predict_proba(Xz)
        pa = m.gate_a.predict_proba(Xz)[:, 1]
        pr = m.gate_r.predict_proba(Xz)[:, 1]

        from train_ctx_model import context_features
        b = self.ctx
        # The stacker also reads a curated slice of the raw features. Xaug holds
        # the same 125 columns in the same order as the training dataset, so the
        # stored indices transfer directly. Appending *all* of them is worse
        # (overfitting on 78 nights) — the slice is the point.
        raw = None
        cols = b.get("raw_columns")
        if cols:
            raw = np.nan_to_num(Xaug[:, cols], nan=0.0, posinf=0.0, neginf=0.0)
        feats = context_features(p4, pa, pr, b["K"], raw)
        proba = b["model"].predict_proba(feats)
        labels = proba.argmax(1)
        # wake is 6.9% of the data, so it needs an explicit second chance or the
        # averaged loss quietly drops it
        thr = b.get("wake_threshold")
        if thr:
            labels = np.where(proba[:, 0] >= thr, 0, labels)
        labels = enforce_min_run(labels, b.get("min_run", MIN_RUN))

        start = int(tss[0])
        n = max(1, int((night.end_ts - start) // self.epoch_s))
        stages: list[Stage] = ["wake"] * n
        for t, lab in zip(tss, labels):
            i = int((int(t) - start) // self.epoch_s)
            if 0 <= i < n:
                stages[i] = PHASE.get(int(lab), "light")
        return Hypnogram(start, self.epoch_s, stages)
