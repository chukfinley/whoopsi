"""Fast decoder tuning for algo12, on cached out-of-fold probabilities.

The base models never change here. `oof_v2.npz` holds the out-of-fold 4-class
posteriors plus the awake and REM gate probabilities for all 38,450 windows of
the 78 training nights, so a decoder configuration can be scored in under a
second instead of retraining anything.

That matters because the visible failure is a *decoder* property. Whoop's
hypnogram has REM arriving in several short bouts across the night; algo12
emits fewer, longer blocks. Run length is governed by the Viterbi transition
matrix and the gate boosts, not by the features.

So this harness scores structure as well as accuracy: bout counts, bout
lengths, and per-stage recall, with the weakest stage tracked explicitly
because accuracy alone is meaningless on a dataset that is 9% wake.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

A12 = Path("/home/user/git/whoop/algorithms/algo12_seq")
for p in (str(A12), str(A12.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import decode_v3 as H  # noqa: E402

STAGES = ("awake", "light", "deep", "rem")


@dataclass
class Data:
    p4: np.ndarray
    pa: np.ndarray
    pr: np.ndarray
    y: np.ndarray
    night_ids: np.ndarray
    frac: np.ndarray
    timestamps: np.ndarray
    order: list = field(default_factory=list)

    @classmethod
    def load(cls) -> "Data":
        oof = np.load(A12 / "oof_v2.npz")
        ds = np.load(A12 / "dataset_aug.npz", allow_pickle=True)
        names = [str(n) for n in ds["feature_names"]]
        frac = ds["X"][:, names.index("fraction_of_night")].astype(float)
        nid = ds["night_ids"].astype(int)
        ts = ds["timestamps"].astype(np.int64)
        # Per-night index arrays, time-sorted — the shape decode_v3's
        # fit_transition / fit_init / fit_duration_logpmf expect.
        order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                 for n in sorted(set(nid.tolist()))]
        return cls(p4=oof["p4"], pa=oof["pa"], pr=oof["pr"],
                   y=ds["y"].astype(int), night_ids=nid,
                   frac=np.nan_to_num(frac), timestamps=ts, order=order)


def ewma_sym(p: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0 or len(p) < 2:
        return p
    f = np.empty_like(p)
    b = np.empty_like(p)
    f[0] = p[0]
    for i in range(1, len(p)):
        f[i] = alpha * p[i] + (1 - alpha) * f[i - 1]
    b[-1] = p[-1]
    for i in range(len(p) - 2, -1, -1):
        b[i] = alpha * p[i] + (1 - alpha) * b[i + 1]
    return 0.5 * (f + b)


@dataclass
class Config:
    gate_w: float = 4.0
    temp: float = 1.0
    prior_alpha: float = 0.0
    adaptive_gate: bool = False
    em_mode: str = "gate_prob"
    aw_boost: float = 3.5
    rem_boost: float = 1.3
    rem_smooth_alpha: float = 0.5
    # structural knobs: scale the diagonal (self-transition) of the learned
    # matrix per stage. Below 1 shortens runs of that stage, above 1 lengthens.
    diag_scale: tuple = (1.0, 1.0, 1.0, 1.0)
    # extra additive log-prob for entering a stage; negative makes entries rarer
    entry_bonus: tuple = (0.0, 0.0, 0.0, 0.0)
    # Explicit-duration HSMM. decode_v3 ships `hsmm_decode`, which models how
    # long a bout of each stage lasts instead of leaving dwell time to the
    # geometric tail of a self-transition. The shipped champion does NOT use it
    # — plain Viterbi won the original search, but that search ranked by
    # accuracy alone. Bout length is exactly what this models, so it is the
    # obvious lever for the "REM arrives as few long blocks" failure.
    use_hsmm: bool = False
    dur_mode: str = "nb"        # "nb" (negative binomial) or "hist"
    dur_w: float = 1.0
    Dmax: int = 45
    dur_smooth: float = 1.0

    def key(self) -> tuple:
        return (self.gate_w, self.temp, self.prior_alpha, self.adaptive_gate,
                self.em_mode, self.aw_boost, self.rem_boost,
                self.rem_smooth_alpha, self.diag_scale, self.entry_bonus,
                self.use_hsmm, self.dur_mode, self.dur_w, self.Dmax,
                self.dur_smooth)


def decode_all(d: Data, cfg: Config, log_trans: np.ndarray, log_init: np.ndarray,
               pos_prior: np.ndarray) -> np.ndarray:
    """Decode every night under one configuration; returns predictions."""
    lt = log_trans.copy()
    ds = np.asarray(cfg.diag_scale, dtype=float)
    if not np.allclose(ds, 1.0):
        # work in probability space so rows stay normalised
        t = np.exp(lt)
        for s in range(4):
            t[s, s] *= ds[s]
        t = t / t.sum(axis=1, keepdims=True)
        lt = np.log(np.clip(t, 1e-12, None))
    eb = np.asarray(cfg.entry_bonus, dtype=float)
    if not np.allclose(eb, 0.0):
        for s in range(4):
            for prev in range(4):
                if prev != s:
                    lt[prev, s] += eb[s]
        lt = lt - np.log(np.clip(np.exp(lt).sum(axis=1, keepdims=True), 1e-12, None))

    log_dur = None
    lt_nd = None
    if cfg.use_hsmm:
        # NOTE: hsmm_decode needs a no-diagonal transition matrix (dwell time is
        # the duration model's job). Earlier this was rebuilt from scratch here,
        # which silently discarded diag_scale and entry_bonus — they were inert
        # under the HSMM and any result using them was really a default run.
        # They are applied to the off-diagonal matrix below instead.
        # Duration model is fitted on the labels, matching how the shipped
        # pipeline fits its transition matrix. Transitions must exclude the
        # diagonal here: dwell time is the duration model's job, not the
        # self-transition's.
        log_dur = _duration_cache(d, cfg.Dmax, cfg.dur_mode, cfg.dur_smooth)
        counts = H.fit_transition(d.y, d.order)
        lt_nd = H.trans_nodiag(counts)
        eb_h = np.asarray(cfg.entry_bonus, dtype=float)
        if not np.allclose(eb_h, 0.0):
            # diag_scale stays meaningless here by construction: there is no
            # self-transition to scale once the diagonal is removed.
            for tgt in range(4):
                for prev in range(4):
                    if prev != tgt:
                        lt_nd[prev, tgt] += eb_h[tgt]
            row = np.exp(lt_nd).sum(axis=1, keepdims=True)
            lt_nd = lt_nd - np.log(np.clip(row, 1e-12, None))

    # Emissions are built per night (cheap), then all nights are decoded in one
    # vectorised recursion — see fast.py. Verified bit-identical to the
    # per-night reference loop, 10x faster.
    ems = []
    out = np.empty_like(d.y)
    for idx in d.order:
        pr = d.pr[idx]
        if cfg.rem_smooth_alpha > 0:
            pr = ewma_sym(pr, cfg.rem_smooth_alpha)
        log_em = H.build_emissions(d.p4[idx], d.pa[idx], pr, cfg.gate_w, cfg.temp,
                                   cfg.adaptive_gate, mode=cfg.em_mode,
                                   aw_boost=cfg.aw_boost, rem_boost=cfg.rem_boost)
        log_em = H.apply_pos_prior(log_em, d.frac[idx], pos_prior, cfg.prior_alpha)
        if cfg.use_hsmm:
            # The HSMM has no batched form here; its duration recursion is the
            # expensive part and it is only used by one line of research.
            out[idx] = H.hsmm_decode(log_em, lt_nd, log_init, log_dur,
                                     cfg.Dmax, cfg.dur_w)
        else:
            ems.append((idx, log_em))

    if ems:
        from fast import pack, viterbi_batch
        packed, mask = pack([e for _, e in ems])
        paths = viterbi_batch(packed, mask, lt, log_init)
        for (idx, _), path in zip(ems, paths):
            out[idx] = path
    return out


_DUR_CACHE: dict = {}


def _duration_cache(d: Data, Dmax: int, mode: str, smooth: float) -> np.ndarray:
    """Fitting the duration pmf is the slow part; it depends only on the
    labels, so it is memoised across configurations."""
    key = (Dmax, mode, smooth)
    if key not in _DUR_CACHE:
        _DUR_CACHE[key] = H.fit_duration_logpmf(d.y, d.order, Dmax, mode=mode,
                                                smooth=smooth)
    return _DUR_CACHE[key]


def bout_stats(seq: np.ndarray, night_ids: np.ndarray, order: list) -> dict:
    """How many bouts of each stage, and how long are they (in windows)."""
    counts = {s: [] for s in range(4)}
    lengths = {s: [] for s in range(4)}
    for idx in order:
        s = seq[idx]
        if len(s) == 0:
            continue
        per = {k: 0 for k in range(4)}
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1] == s[i]:
                j += 1
            per[int(s[i])] += 1
            lengths[int(s[i])].append(j - i + 1)
            i = j + 1
        for k in range(4):
            counts[k].append(per[k])
    return {
        "bouts_per_night": {STAGES[k]: float(np.mean(counts[k])) if counts[k] else 0.0
                            for k in range(4)},
        "median_bout_len": {STAGES[k]: float(np.median(lengths[k])) if lengths[k] else 0.0
                            for k in range(4)},
    }


def score(d: Data, pred: np.ndarray) -> dict:
    y = d.y
    acc = float((pred == y).mean())
    recall = {}
    for k in range(4):
        m = y == k
        recall[STAGES[k]] = float((pred[m] == k).mean()) if m.any() else float("nan")
    cm = np.zeros((4, 4))
    for a, b in zip(y, pred):
        cm[a, b] += 1
    n = cm.sum()
    pe = float((cm.sum(0) * cm.sum(1)).sum()) / (n * n)
    kappa = (acc - pe) / (1 - pe) if abs(1 - pe) > 1e-12 else float("nan")
    return {"acc": acc, "kappa": kappa, "recall": recall,
            "min_recall": float(min(recall.values()))}


def structure_gap(d: Data, pred: np.ndarray) -> dict:
    """How far the predicted bout structure is from the truth's."""
    pb = bout_stats(pred, d.night_ids, d.order)
    tb = bout_stats(d.y, d.night_ids, d.order)
    gap = {s: pb["bouts_per_night"][s] - tb["bouts_per_night"][s] for s in STAGES}
    return {"pred": pb, "truth": tb, "bout_count_gap": gap}
