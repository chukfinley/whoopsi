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
        feats = context_features(p4, pa, pr, b["K"])
        proba = b["model"].predict_proba(feats)
        labels = proba.argmax(1)
        # wake is 6.9% of the data, so it needs an explicit second chance or the
        # averaged loss quietly drops it
        thr = b.get("wake_threshold")
        if thr:
            labels = np.where(proba[:, 0] >= thr, 0, labels)

        start = int(tss[0])
        n = max(1, int((night.end_ts - start) // self.epoch_s))
        stages: list[Stage] = ["wake"] * n
        for t, lab in zip(tss, labels):
            i = int((int(t) - start) // self.epoch_s)
            if 0 <= i < n:
                stages[i] = PHASE.get(int(lab), "light")
        return Hypnogram(start, self.epoch_s, stages)
