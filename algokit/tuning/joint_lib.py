"""Shared helpers for the joint (multi-factor) decoder search.

One evaluate() is ~1s, so a few hundred configs per run needs parallelism.
Data + fitted arrays are loaded once in the parent, then fork gives each
worker a copy-on-write view. Nothing here mutates harness/research state.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import replace

import numpy as np

import research as R
from harness import Config

NPROC = int(os.environ.get("JOINT_NPROC", "8"))


def _warm():
    R.data()
    R.decoder_arrays()


def _one(cfg: Config) -> dict:
    return R.evaluate(cfg)


_POOL = None


def pmap(cfgs):
    """Evaluate configs in parallel, preserving order."""
    global _POOL
    cfgs = list(cfgs)
    if len(cfgs) == 1:
        return [_one(cfgs[0])]
    if _POOL is None:
        _warm()
        _POOL = mp.get_context("fork").Pool(NPROC)
    chunk = max(1, len(cfgs) // (NPROC * 4))
    return _POOL.map(_one, cfgs, chunksize=chunk)


def fmt(r: dict) -> str:
    return (f"obj={r['objective']:.4f} acc={r['acc']*100:.2f} k={r['kappa']:.4f} "
            f"minrec={r['min_recall']*100:.1f} serr={r['structure_err']:.3f}")


def cfg_brief(c: Config) -> str:
    return (f"gw={c.gate_w:.2f} T={c.temp:.2f} pa={c.prior_alpha:.2f} "
            f"ag={int(c.adaptive_gate)} em={c.em_mode} aw={c.aw_boost:.2f} "
            f"rb={c.rem_boost:.2f} rs={c.rem_smooth_alpha:.2f} "
            f"ds={tuple(round(x,3) for x in c.diag_scale)} "
            f"eb={tuple(round(x,3) for x in c.entry_bonus)}"
            + (f" HSMM dw={c.dur_w:.2f} dm={c.dur_mode} D={c.Dmax} sm={c.dur_smooth:.2f}"
               if c.use_hsmm else ""))


# ── continuous search space ────────────────────────────────────────────────
SPACE = {
    "gate_w":           (0.8, 12.0, "log"),
    "temp":             (0.5, 2.2, "log"),
    "prior_alpha":      (0.0, 1.2, "lin"),
    "aw_boost":         (1.0, 9.0, "log"),
    "rem_boost":        (0.5, 4.0, "log"),
    "rem_smooth_alpha": (0.15, 1.0, "lin"),
}
DIAG_RANGE = (0.3, 2.2)      # log-uniform per stage
ENTRY_RANGE = (-1.2, 1.2)    # linear per stage


def sample(rng: np.random.Generator, hsmm: bool = False) -> Config:
    kw = {}
    for k, (lo, hi, sc) in SPACE.items():
        if sc == "log":
            kw[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else:
            kw[k] = float(rng.uniform(lo, hi))
    kw["adaptive_gate"] = bool(rng.random() < 0.25)
    kw["em_mode"] = "gate_prob" if rng.random() < 0.75 else "blend"
    lo, hi = DIAG_RANGE
    kw["diag_scale"] = tuple(float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
                             for _ in range(4))
    lo, hi = ENTRY_RANGE
    kw["entry_bonus"] = tuple(float(rng.uniform(lo, hi)) for _ in range(4))
    if hsmm:
        kw["use_hsmm"] = True
        kw["dur_mode"] = "nb" if rng.random() < 0.6 else "hist"
        kw["dur_w"] = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
        kw["Dmax"] = int(rng.choice([30, 45, 60]))
        kw["dur_smooth"] = float(rng.choice([0.5, 1.0, 2.0]))
    return Config(**kw)


# ── local perturbation for coordinate descent / refinement ────────────────
CONT_KEYS = list(SPACE.keys())


def jitter(cfg: Config, rng: np.random.Generator, scale: float = 0.15) -> Config:
    kw = {}
    for k, (lo, hi, sc) in SPACE.items():
        v = getattr(cfg, k)
        if sc == "log":
            v = v * float(np.exp(rng.normal(0, scale)))
        else:
            v = v + float(rng.normal(0, scale * (hi - lo)))
        kw[k] = float(np.clip(v, lo, hi))
    ds = np.asarray(cfg.diag_scale, float) * np.exp(rng.normal(0, scale, 4))
    kw["diag_scale"] = tuple(float(x) for x in np.clip(ds, *DIAG_RANGE))
    eb = np.asarray(cfg.entry_bonus, float) + rng.normal(0, scale * 1.5, 4)
    kw["entry_bonus"] = tuple(float(x) for x in np.clip(eb, *ENTRY_RANGE))
    if cfg.use_hsmm:
        kw["use_hsmm"] = True
        kw["dur_mode"] = cfg.dur_mode
        kw["Dmax"] = cfg.Dmax
        kw["dur_smooth"] = cfg.dur_smooth
        kw["dur_w"] = float(np.clip(cfg.dur_w * np.exp(rng.normal(0, scale)), 0.2, 4.0))
    return replace(cfg, **kw)
