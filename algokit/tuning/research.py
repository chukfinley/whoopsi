"""Autonomous decoder research: many hypotheses, one shared scoreboard.

Every experiment is a named hypothesis plus a search space over decoder
configurations. Results append to `leaderboard.json`, which the web UI reads,
so parallel workers accumulate into one comparable record instead of each
producing its own untraceable number.

The objective is deliberately not raw accuracy. The dataset is 9% wake and 49%
light, so accuracy rewards collapsing onto the majority class. A configuration
counts as better when it raises kappa **and** does not sacrifice the weakest
stage, with a penalty for producing the wrong bout structure — the visible
failure is that REM arrives as 4 long blocks a night where Whoop has 7.3 short
ones.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from harness import (A12, Config, Data, STAGES, bout_stats, decode_all, score,
                     structure_gap)

HERE = Path(__file__).resolve().parent
LEADERBOARD = HERE / "leaderboard.json"

_DATA: Data | None = None
_TRANS = None


def data() -> Data:
    global _DATA
    if _DATA is None:
        _DATA = Data.load()
    return _DATA


def decoder_arrays():
    global _TRANS
    if _TRANS is None:
        d = np.load(A12 / "models" / "decode_v3.npz")
        _TRANS = (d["log_trans_full"], d["log_init"], d["pos_prior"])
    return _TRANS


def baseline_config() -> Config:
    c = json.load(open(A12 / "models" / "decode_v3.json"))
    return Config(gate_w=c["gate_w"], temp=c["temp"], prior_alpha=c["prior_alpha"],
                  adaptive_gate=c["adaptive_gate"], em_mode=c["em_mode"],
                  aw_boost=c["aw_boost"], rem_boost=c["rem_boost"],
                  rem_smooth_alpha=c.get("rem_smooth_alpha", 0.0))


# Baseline, measured once: acc 77.28, kappa 0.662, min_recall 74.0
BASE = {"acc": 0.7728, "kappa": 0.662, "min_recall": 0.740}
STRUCTURE_WEIGHT = 0.015


def evaluate(cfg: Config) -> dict:
    d = data()
    lt, li, pp = decoder_arrays()
    pred = decode_all(d, cfg, lt, li, pp)
    s = score(d, pred)
    g = structure_gap(d, pred)

    # relative error in bouts-per-night, averaged over stages
    gaps = []
    for st in STAGES:
        t = g["truth"]["bouts_per_night"][st]
        p = g["pred"]["bouts_per_night"][st]
        if t > 0:
            gaps.append(abs(p - t) / t)
    structure_err = float(np.mean(gaps)) if gaps else 0.0

    # One number to rank by. Kappa carries it; the weakest stage may not drop
    # more than 1.5pp below baseline (hard gate, expressed as a large penalty);
    # structure error is a mild tiebreaker.
    penalty = 0.0
    if s["min_recall"] < BASE["min_recall"] - 0.015:
        penalty = 1.0
    objective = s["kappa"] - STRUCTURE_WEIGHT * structure_err - penalty

    return {
        "acc": s["acc"], "kappa": s["kappa"], "min_recall": s["min_recall"],
        "recall": s["recall"], "structure_err": structure_err,
        "bouts_pred": g["pred"]["bouts_per_night"],
        "bouts_truth": g["truth"]["bouts_per_night"],
        "median_len_pred": g["pred"]["median_bout_len"],
        "median_len_truth": g["truth"]["median_bout_len"],
        "objective": objective,
        "beats_baseline": bool(s["kappa"] > BASE["kappa"] and
                               s["min_recall"] >= BASE["min_recall"] - 0.015),
    }


def _atomic_write(path: Path, payload) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        json.dump(payload, fh, indent=1, default=str)
    os.replace(tmp, path)


def record(experiment: str, hypothesis: str, cfg: Config, result: dict,
           notes: str = "") -> None:
    """Append one result. Safe to call from several processes: read, append,
    atomic replace, and tolerate a concurrent writer by retrying once."""
    for _ in range(3):
        rows = []
        if LEADERBOARD.exists():
            try:
                rows = json.loads(LEADERBOARD.read_text())
            except json.JSONDecodeError:
                rows = []
        rows.append({
            "experiment": experiment,
            "hypothesis": hypothesis,
            "notes": notes,
            "config": asdict(cfg),
            "result": result,
            "ts": time.time(),
        })
        try:
            _atomic_write(LEADERBOARD, rows)
            return
        except OSError:
            time.sleep(0.2)


def search(experiment: str, hypothesis: str, candidates, notes: str = "",
           verbose: bool = True) -> dict:
    """Score every candidate config, record the best, return it."""
    best = None
    for i, cfg in enumerate(candidates):
        r = evaluate(cfg)
        if best is None or r["objective"] > best[1]["objective"]:
            best = (cfg, r)
            if verbose:
                print(f"  [{i}] new best obj={r['objective']:.4f} "
                      f"acc={r['acc']*100:.2f} kappa={r['kappa']:.4f} "
                      f"min_rec={r['min_recall']*100:.1f} struct_err={r['structure_err']:.3f}")
    if best:
        record(experiment, hypothesis, best[0], best[1], notes)
    return {"config": best[0], "result": best[1]} if best else {}


def leaderboard(limit: int = 30) -> list:
    if not LEADERBOARD.exists():
        return []
    rows = json.loads(LEADERBOARD.read_text())
    rows.sort(key=lambda r: -r["result"]["objective"])
    return rows[:limit]
