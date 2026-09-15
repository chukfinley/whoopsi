"""Shared harness for context-stacker experiments.

Everything here scores the same way so results from different experiments are
comparable: 5-fold cross-validation grouped by night, and a record written to
`ctx_leaderboard.json`.

Why grouped by night: windows inside one night are heavily correlated, so a
random split leaks and flatters every number.

The reference points, measured:
  shipped Viterbi decoder   77.28%  kappa 0.6623  weakest stage 74.0%
  plain argmax of p4        76.57%
  context +-8, wake wt 3    79.47%  kappa 0.6860  weakest stage 72.1%
  truth inside top-2 of p4  95.72%   <- the ceiling any decoder plays against
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold

from harness import Data

HERE = Path(__file__).resolve().parent
BOARD = HERE / "ctx_leaderboard.json"
LAB = {0: "awake", 1: "light", 2: "deep", 3: "rem"}

BASELINE = {"acc": 0.7728, "kappa": 0.6623, "min_recall": 0.740}
CONTEXT_REF = {"acc": 0.7947, "kappa": 0.6860, "min_recall": 0.721}

_D = None


def data() -> Data:
    global _D
    if _D is None:
        _D = Data.load()
    return _D


def posteriors() -> np.ndarray:
    """(n, 6): the four class posteriors plus the awake and REM gate probs."""
    d = data()
    return np.column_stack([d.p4, d.pa, d.pr]).astype(np.float32)


def context_features(P: np.ndarray, offsets) -> np.ndarray:
    """Stack a night's posteriors with its neighbours' at the given offsets.

    `offsets` is any iterable of integers, so an experiment can use a symmetric
    window, an asymmetric one, or a sparse multi-scale set such as
    (-30,-8,-2,0,2,8,30) without changing anything here.
    """
    m, c = P.shape
    offs = list(offsets)
    out = np.zeros((m, c * len(offs) + 2), dtype=np.float32)
    for j, off in enumerate(offs):
        src = np.clip(np.arange(m) + off, 0, m - 1)
        out[:, j * c:(j + 1) * c] = P[src]
    out[:, -2] = np.arange(m) / max(m - 1, 1)
    srt = np.sort(P[:, :4], axis=1)
    out[:, -1] = srt[:, -1] - srt[:, -2]        # top-1 minus top-2 margin
    return out


def build(offsets, extra: np.ndarray | None = None) -> np.ndarray:
    """Full design matrix over all nights. `extra` adds per-window columns."""
    d = data()
    P = posteriors()
    blocks = []
    n_cols = None
    X = None
    for idx in d.order:
        f = context_features(P[idx], offsets)
        if X is None:
            n_cols = f.shape[1]
            X = np.zeros((len(d.y), n_cols), dtype=np.float32)
        X[idx] = f
    if extra is not None:
        X = np.hstack([X, extra.astype(np.float32)])
    return X


def evaluate(X: np.ndarray, wake_weight: float = 3.0,
             wake_threshold: float | None = 0.30, n_splits: int = 5,
             model_kwargs: dict | None = None) -> dict:
    """Night-grouped CV. Returns accuracy, kappa and per-stage recall."""
    d = data()
    y, groups = d.y, d.night_ids
    kw = {"max_iter": 300, "random_state": 0}
    kw.update(model_kwargs or {})
    proba = np.zeros((len(y), 4))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        sw = np.ones(len(tr))
        sw[y[tr] == 0] = wake_weight
        clf = HistGradientBoostingClassifier(**kw)
        clf.fit(X[tr], y[tr], sample_weight=sw)
        proba[te] = clf.predict_proba(X[te])
    pred = proba.argmax(1)
    if wake_threshold:
        pred = np.where(proba[:, 0] >= wake_threshold, 0, pred)
    acc = float((pred == y).mean())
    kap = float(cohen_kappa_score(y, pred))
    rec = {LAB[k]: float((pred[y == k] == k).mean()) for k in range(4)}
    return {"acc": acc, "kappa": kap, "recall": rec,
            "min_recall": float(min(rec.values())),
            "n_features": int(X.shape[1]),
            "beats_context_ref": bool(acc > CONTEXT_REF["acc"]),
            "beats_shipped": bool(acc > BASELINE["acc"])}


def record(experiment: str, hypothesis: str, result: dict, config: dict,
           notes: str = "") -> None:
    for _ in range(3):
        rows = []
        if BOARD.exists():
            try:
                rows = json.loads(BOARD.read_text())
            except json.JSONDecodeError:
                rows = []
        rows.append({"experiment": experiment, "hypothesis": hypothesis,
                     "config": config, "result": result, "notes": notes,
                     "ts": time.time()})
        try:
            fd, tmp = tempfile.mkstemp(dir=str(BOARD.parent), suffix=".tmp")
            with os.fdopen(fd, "w") as fh:
                json.dump(rows, fh, indent=1, default=str)
            os.replace(tmp, BOARD)
            return
        except OSError:
            time.sleep(0.2)


def show(label: str, r: dict) -> None:
    print(f"{label:<36} acc={r['acc']*100:6.2f}%  kappa={r['kappa']:.4f}  "
          f"min_recall={r['min_recall']*100:5.1f}%  feats={r['n_features']}")
    print(f"{'':36} " + "  ".join(f"{k}={v*100:.1f}%" for k, v in r["recall"].items()))
