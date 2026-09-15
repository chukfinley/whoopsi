"""algo12.3 — same models, retuned decoder.

Nothing is retrained. The base network and both gates are the shipped ones; only
the decoding step that turns their per-window probabilities into a hypnogram is
reconfigured, using the configuration that won the decoder search in
`algokit/tuning/`.

The search ranked by kappa under a hard constraint that no stage recall may
fall below the shipped baseline's. That constraint matters: an earlier objective
merely required the weakest stage to stay within 1.5pp of baseline, and every
run spent exactly that budget — each apparent winner was buying kappa out of
awake recall rather than finding anything.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ...core.base import SleepStageAlgorithm
from ...core.cache import disk_cached, source_fingerprint
from ...core.io import DEFAULT_DB, REPO_ROOT, load_raw_night
from ...core.registry import register
from ...core.types import Hypnogram, NightInput, Stage
from ..algo12.algorithm import ALGO12_DIR, PHASE, Algo12, _ensure_path

TUNED_CONFIG = REPO_ROOT / "algokit" / "tuning" / "best_config.json"


def load_tuned() -> dict | None:
    if not TUNED_CONFIG.exists():
        return None
    try:
        return json.loads(TUNED_CONFIG.read_text())
    except json.JSONDecodeError:
        return None


@register
class Algo12Tuned(Algo12, SleepStageAlgorithm):
    name = "algo12_tuned"
    version = "v3+tuned"
    source = "algo12 models, decoder reconfigured by the search in algokit/tuning"
    license = "ours"
    # The base forward pass is identical, so it shares algo12's cache.
    base_version = "v3"

    def __init__(self) -> None:
        super().__init__()
        self.cfg = load_tuned()

    def stage_night(self, night: NightInput) -> Hypnogram:
        if self.cfg is None:
            # No tuned configuration on disk yet — behave exactly like algo12
            # rather than silently inventing one.
            return super().stage_night(night)

        _ensure_path()
        import decode_v3 as H

        self._quiet()
        df = load_raw_night(night.start_ts, night.end_ts)
        if df.empty:
            return Hypnogram(night.start_ts, self.epoch_s, [])

        m = self.model
        X115, Xaug, tss = m._windows(df, night.start_ts, night.end_ts)
        if len(tss) == 0:
            return Hypnogram(night.start_ts, self.epoch_s, [])
        Xz = np.nan_to_num(m._add_znight(Xaug), nan=0.0, posinf=0.0, neginf=0.0)
        frac = np.nan_to_num(Xaug[:, m._frac_i], nan=0.0)
        p4 = m.base4.predict_proba(Xz)
        pa = m.gate_a.predict_proba(Xz)[:, 1]
        pr = m.gate_r.predict_proba(Xz)[:, 1]

        c = self.cfg
        alpha = c.get("rem_smooth_alpha", 0.0)
        if alpha > 0 and len(pr) > 1:
            pr = _ewma_sym(pr, alpha)

        log_em = H.build_emissions(p4, pa, pr, c["gate_w"], c["temp"],
                                   c.get("adaptive_gate", False),
                                   mode=c["em_mode"], aw_boost=c["aw_boost"],
                                   rem_boost=c["rem_boost"])
        log_em = H.apply_pos_prior(log_em, frac, m.pos_prior, c.get("prior_alpha", 0.0))

        lt = _shape_transitions(m.log_trans_full, c)
        labels = H.viterbi4(log_em, lt, m.log_init)

        start = int(tss[0])
        n = max(1, int((night.end_ts - start) // self.epoch_s))
        stages: list[Stage] = ["wake"] * n
        for t, lab in zip(tss, labels):
            i = int((int(t) - start) // self.epoch_s)
            if 0 <= i < n:
                stages[i] = PHASE.get(int(lab), "light")
        return Hypnogram(start, self.epoch_s, stages)


def _ewma_sym(p, alpha):
    f = np.empty_like(p)
    b = np.empty_like(p)
    f[0] = p[0]
    for i in range(1, len(p)):
        f[i] = alpha * p[i] + (1 - alpha) * f[i - 1]
    b[-1] = p[-1]
    for i in range(len(p) - 2, -1, -1):
        b[i] = alpha * p[i] + (1 - alpha) * b[i + 1]
    return 0.5 * (f + b)


def _shape_transitions(log_trans: np.ndarray, c: dict) -> np.ndarray:
    """Apply the tuned diagonal scaling and entry bonuses, same as the search."""
    lt = np.asarray(log_trans, dtype=float).copy()
    ds = np.asarray(c.get("diag_scale", (1, 1, 1, 1)), dtype=float)
    if not np.allclose(ds, 1.0):
        t = np.exp(lt)
        for s in range(4):
            t[s, s] *= ds[s]
        t = t / t.sum(axis=1, keepdims=True)
        lt = np.log(np.clip(t, 1e-12, None))
    eb = np.asarray(c.get("entry_bonus", (0, 0, 0, 0)), dtype=float)
    if not np.allclose(eb, 0.0):
        for tgt in range(4):
            for prev in range(4):
                if prev != tgt:
                    lt[prev, tgt] += eb[tgt]
        lt = lt - np.log(np.clip(np.exp(lt).sum(axis=1, keepdims=True), 1e-12, None))
    return lt
