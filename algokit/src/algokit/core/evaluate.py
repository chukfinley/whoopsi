"""Run an algorithm over real days and score it against Whoop's own numbers."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from .base import DailyScoreAlgorithm, SleepStageAlgorithm
from .io import day_bounds, load_ground_truth, load_samples, night_bounds
from .metrics import (Agreement, SleepWakeAgreement, StageAgreement,
                      compare_daily, compare_sleep_wake, compare_stages,
                      stage_durations_mae)
from .types import DailyScores, DayInput, GroundTruth, Hypnogram, NightInput, Profile, STAGES


def default_window(day: date, search_lo: int, search_hi: int) -> tuple[int, int] | None:
    """The window every algorithm gets unless it brings its own.

    `algo_sleepwindow` is used because it is measurably the best at this one
    job (onset median error -2 min, 92% inside +-30 min), and because pointing
    six different stagers at six different windows makes their scores
    incomparable. Falls back to the quiet-bout detector when the model or its
    weights are not around.
    """
    try:
        from ..algos.sleepwindow import available, detect_window
    except Exception:
        return None
    if not available():
        return None
    return detect_window(day.isoformat(), int(search_lo), int(search_hi))


@dataclass
class RunResult:
    days: list[date] = field(default_factory=list)
    scores: list[DailyScores] = field(default_factory=list)
    hypnograms: dict[date, Hypnogram] = field(default_factory=dict)
    truth: dict[date, GroundTruth] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)

    def daily_agreement(self, metrics: list[str] | None = None) -> list[Agreement]:
        return compare_daily(self.scores, self.truth, metrics)

    def stage_duration_agreement(self) -> dict[str, float]:
        """Mean absolute error per stage, in minutes."""
        acc: dict[str, list[float]] = {s: [] for s in STAGES}
        for d, hyp in self.hypnograms.items():
            g = self.truth.get(d)
            if not g or not g.stage_min:
                continue
            for s, e in stage_durations_mae(hyp, g.stage_min).items():
                acc[s].append(e)
        return {s: (sum(v) / len(v) if v else float("nan")) for s, v in acc.items()}

    def stage_agreement(self) -> StageAgreement | None:
        """Epoch-level accuracy/kappa, pooled over every night that has an
        epoch-level reference hypnogram."""
        import numpy as np
        from .types import STAGES
        pairs = [(h, self.truth[d].hypnogram) for d, h in self.hypnograms.items()
                 if self.truth.get(d) and self.truth[d].hypnogram]
        if not pairs:
            return None
        k = len(STAGES)
        cm = np.zeros((k, k), dtype=int)
        n = 0
        for pred, truth in pairs:
            a = compare_stages(pred, truth)
            cm += a.confusion
            n += a.n_epochs
        if n == 0:
            return None
        acc = float(np.trace(cm)) / n
        recall, precision = {}, {}
        for i, s in enumerate(STAGES):
            recall[s] = float(cm[i, i] / cm[i].sum()) if cm[i].sum() else float("nan")
            precision[s] = float(cm[i, i] / cm[:, i].sum()) if cm[:, i].sum() else float("nan")
        po = acc
        pe = float((cm.sum(0) * cm.sum(1)).sum()) / (n * n)
        kappa = (po - pe) / (1 - pe) if abs(1 - pe) > 1e-12 else float("nan")
        return StageAgreement(n, acc, kappa, recall, precision, cm)

    def sleep_wake_agreement(self) -> SleepWakeAgreement | None:
        """Pooled asleep/awake agreement — the fair score for a movement-only
        algorithm."""
        import numpy as np
        pairs = [(h, self.truth[d].hypnogram) for d, h in self.hypnograms.items()
                 if self.truth.get(d) and self.truth[d].hypnogram]
        if not pairs:
            return None
        tot = corr = 0
        sens_n = sens_c = spec_n = spec_c = 0
        ta_all, pa_all = [], []
        for pred, truth in pairs:
            a = compare_sleep_wake(pred, truth)
            if a.n_epochs == 0:
                continue
            tot += a.n_epochs
            corr += a.accuracy * a.n_epochs
            if a.sensitivity == a.sensitivity:
                sens_n += a.n_epochs
                sens_c += a.sensitivity * a.n_epochs
            if a.specificity == a.specificity:
                spec_n += a.n_epochs
                spec_c += a.specificity * a.n_epochs
        if tot == 0:
            return None
        return SleepWakeAgreement(tot, corr / tot,
                                  sens_c / sens_n if sens_n else float("nan"),
                                  spec_c / spec_n if spec_n else float("nan"),
                                  float("nan"))

    def tst_agreement(self) -> tuple[int, float, float]:
        """(n, MAE minutes, mean bias minutes) for total sleep time."""
        errs, bias = [], []
        for d, hyp in self.hypnograms.items():
            g = self.truth.get(d)
            if not g or not g.stage_min:
                continue
            gt = sum(g.stage_min.get(s, 0.0) for s in ("light", "deep", "rem"))
            if gt <= 0:
                continue
            e = hyp.total_sleep_min() - gt
            errs.append(abs(e))
            bias.append(e)
        n = len(errs)
        return n, (sum(errs) / n if n else float("nan")), (sum(bias) / n if n else float("nan"))


def build_inputs(day: date, profile: Profile, window_finder=None,
                 oracle_window: tuple[int, int] | None = None
                 ) -> tuple[DayInput, NightInput | None]:
    """Load one day + the night that ended on it.

    `oracle_window` hands the algorithm Whoop's own sleep window instead of a
    detected one. That is cheating, and that is the point: it separates "this
    algorithm stages badly" from "this algorithm was pointed at the wrong six
    hours". Never use it to report a headline number.
    """
    ds, de = day_bounds(day)
    day_samples = load_samples(ds, de)

    ns, ne = night_bounds(day)
    night_samples = load_samples(ns, ne)
    night: NightInput | None = None
    if not night_samples.empty:
        win = oracle_window
        if win is None:
            win = window_finder(night_samples) if window_finder else None
        if win is None:
            win = default_window(day, ns, ne)
        if win is None:
            from ..algos.geniemax.sleep import find_sleep_window
            win = find_sleep_window(night_samples)
        if win is not None:
            s, e = win
            night = NightInput(day=day, start_ts=s, end_ts=e,
                               samples=night_samples.between(s, e), profile=profile)
    return DayInput(day=day, samples=day_samples, night=night, profile=profile), night


def run(algorithm, days: list[date], profile: Profile | None = None,
        truth: dict[date, GroundTruth] | None = None, verbose: bool = False,
        oracle_window: bool = False) -> RunResult:
    """Chronological run. Stateful algorithms rely on this order."""
    profile = profile or Profile()
    truth = truth if truth is not None else load_ground_truth()
    res = RunResult(truth=truth)
    if hasattr(algorithm, "reset"):
        algorithm.reset()

    for d in sorted(days):
        ow = None
        if oracle_window:
            g = truth.get(d)
            if g and g.hypnogram:
                ow = (g.hypnogram.start_ts,
                      g.hypnogram.start_ts + len(g.hypnogram) * g.hypnogram.epoch_s)
        try:
            day_in, night_in = build_inputs(d, profile, oracle_window=ow)
        except FileNotFoundError:
            raise
        except Exception as exc:  # a single bad day must not kill a 180-day run
            res.skipped[type(exc).__name__] = res.skipped.get(type(exc).__name__, 0) + 1
            if verbose:
                print(f"  {d}: skipped ({exc})")
            continue

        if night_in is not None and isinstance(algorithm, SleepStageAlgorithm):
            try:
                res.hypnograms[d] = algorithm.stage_night(night_in)
            except Exception as exc:
                res.skipped["stage:" + type(exc).__name__] = \
                    res.skipped.get("stage:" + type(exc).__name__, 0) + 1

        if isinstance(algorithm, DailyScoreAlgorithm):
            try:
                res.scores.append(algorithm.score_day(day_in))
                res.days.append(d)
            except Exception as exc:
                res.skipped["score:" + type(exc).__name__] = \
                    res.skipped.get("score:" + type(exc).__name__, 0) + 1
    return res
