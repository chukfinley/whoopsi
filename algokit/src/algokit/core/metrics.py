"""Scoring an algorithm against Whoop's own numbers.

Daily scores are continuous -> MAE / bias / Pearson r.
Hypnograms are categorical -> accuracy / Cohen's kappa / per-stage recall.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import STAGES, GroundTruth, DailyScores, Hypnogram, Stage


@dataclass
class Agreement:
    metric: str
    n: int
    mae: float
    bias: float
    r: float

    def __str__(self) -> str:
        return (f"{self.metric:<14} n={self.n:<4} MAE={self.mae:7.3f} "
                f"bias={self.bias:+7.3f} r={self.r:+.3f}")


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def compare_daily(pred: list[DailyScores], truth: dict, metrics: list[str] | None = None) -> list[Agreement]:
    """`truth` maps date -> GroundTruth."""
    if metrics is None:
        metrics = ["recovery", "strain", "sleep_score", "hrv_ms", "rhr_bpm", "resp_rate", "efficiency"]
    out: list[Agreement] = []
    for m in metrics:
        xs, ys = [], []
        for p in pred:
            g: GroundTruth | None = truth.get(p.day)
            if g is None:
                continue
            pv = p.as_dict().get(m)
            gv = g.as_dict().get(m)
            if pv is None or gv is None:
                continue
            xs.append(float(pv))
            ys.append(float(gv))
        if not xs:
            continue
        a, b = np.array(xs), np.array(ys)
        out.append(Agreement(m, len(a), float(np.mean(np.abs(a - b))), float(np.mean(a - b)), _pearson(a, b)))
    return out


@dataclass
class StageAgreement:
    n_epochs: int
    accuracy: float
    kappa: float
    recall: dict[str, float]
    precision: dict[str, float]
    confusion: np.ndarray

    def __str__(self) -> str:
        rec = "  ".join(f"{s}={self.recall[s]*100:.1f}%" for s in STAGES)
        return (f"epochs={self.n_epochs}  acc={self.accuracy*100:.2f}%  "
                f"kappa={self.kappa:.3f}\n  recall: {rec}")


def cohen_kappa(a: list[int], b: list[int], k: int) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    cm = np.zeros((k, k))
    for x, y in zip(a, b):
        cm[x, y] += 1
    po = np.trace(cm) / n
    pe = float((cm.sum(0) * cm.sum(1)).sum()) / (n * n)
    return float("nan") if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)


def compare_stages(pred: Hypnogram, truth: Hypnogram) -> StageAgreement:
    """Both hypnograms are resampled onto the coarser epoch and aligned on
    wall-clock time, so a 30 s model can be scored against a 2 min reference."""
    epoch = max(pred.epoch_s, truth.epoch_s)
    p, t = pred.resample(epoch), truth.resample(epoch)
    start = max(p.start_ts, t.start_ts)
    end = min(p.start_ts + len(p) * epoch, t.start_ts + len(t) * epoch)
    idx = {s: i for i, s in enumerate(STAGES)}
    pa, ta = [], []
    ts = start
    while ts < end:
        ps, tsg = p.at(ts), t.at(ts)
        if ps is not None and tsg is not None:
            pa.append(idx[ps])
            ta.append(idx[tsg])
        ts += epoch
    k = len(STAGES)
    cm = np.zeros((k, k), dtype=int)
    for x, y in zip(ta, pa):        # rows = truth, cols = predicted
        cm[x, y] += 1
    n = len(pa)
    acc = float(np.trace(cm)) / n if n else float("nan")
    recall, precision = {}, {}
    for s, i in idx.items():
        recall[s] = float(cm[i, i] / cm[i].sum()) if cm[i].sum() else float("nan")
        precision[s] = float(cm[i, i] / cm[:, i].sum()) if cm[:, i].sum() else float("nan")
    return StageAgreement(n, acc, cohen_kappa(ta, pa, k), recall, precision, cm)


def stage_durations_mae(pred: Hypnogram, truth_min: dict[str, float]) -> dict[str, float]:
    """Minutes-per-stage error — the number Whoop actually shows a user."""
    pm = pred.durations_min()
    return {s: abs(pm.get(s, 0.0) - truth_min.get(s, 0.0)) for s in STAGES if s in truth_min}


@dataclass
class SleepWakeAgreement:
    n_epochs: int
    accuracy: float
    sensitivity: float   # sleep correctly called sleep
    specificity: float   # wake correctly called wake
    kappa: float

    def __str__(self) -> str:
        return (f"epochs={self.n_epochs}  acc={self.accuracy*100:.2f}%  "
                f"sens(sleep)={self.sensitivity*100:.1f}%  "
                f"spec(wake)={self.specificity*100:.1f}%  kappa={self.kappa:.3f}")


def compare_sleep_wake(pred: Hypnogram, truth: Hypnogram) -> SleepWakeAgreement:
    """Collapse both hypnograms to asleep/awake. This is the only fair way to
    score a movement-only algorithm against a four-stage reference."""
    epoch = max(pred.epoch_s, truth.epoch_s)
    p, t = pred.resample(epoch), truth.resample(epoch)
    start = max(p.start_ts, t.start_ts)
    end = min(p.start_ts + len(p) * epoch, t.start_ts + len(t) * epoch)
    pa, ta = [], []
    ts = start
    while ts < end:
        ps, tsg = p.at(ts), t.at(ts)
        if ps is not None and tsg is not None:
            pa.append(0 if ps == "wake" else 1)
            ta.append(0 if tsg == "wake" else 1)
        ts += epoch
    n = len(pa)
    if n == 0:
        nan = float("nan")
        return SleepWakeAgreement(0, nan, nan, nan, nan)
    pa_, ta_ = np.array(pa), np.array(ta)
    acc = float(np.mean(pa_ == ta_))
    sleep_mask, wake_mask = ta_ == 1, ta_ == 0
    sens = float(np.mean(pa_[sleep_mask] == 1)) if sleep_mask.any() else float("nan")
    spec = float(np.mean(pa_[wake_mask] == 0)) if wake_mask.any() else float("nan")
    return SleepWakeAgreement(n, acc, sens, spec, cohen_kappa(ta, pa, 2))
