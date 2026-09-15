"""REM fragmentation, step 8: exploit the two distinct regimes.

The search found two separate optima, not one:

  A "sticky-short"  : gate_w 2.7, every diag_scale < 1. Best kappa (0.6769),
                      but REM structure barely moves (4.05 bouts vs 4.0).
  B "fragmenting"   : gate_w 1.26, temp 0.64, diag_scale[rem] 2.9 but
                      entry_bonus[rem] +2.48. structure_err 0.141 vs 0.264 and
                      REM 6.04 bouts / median 14 -- it actually fixes the
                      hypothesis -- at kappa 0.6622.

Regime B is where REM fragmentation genuinely happens, and it was reached by
ENTRY bonus, not by shortening the self-transition. Refine both.

Usage: python3 rem_08_final.py <0|1>
"""
from dataclasses import replace, asdict
import json
import sys
import time
from pathlib import Path

import numpy as np

import research as R
import rem_hsmm_fix
from harness import Config

rem_hsmm_fix.apply()
BASE_OBJ = 0.6583871158417144
GATE = 0.740 - 0.015
_cache = {}


def cfg_from(d):
    d = dict(d)
    d["diag_scale"] = tuple(d["diag_scale"])
    d["entry_bonus"] = tuple(d["entry_bonus"])
    return Config(**d)


def ev(cfg):
    k = cfg.key()
    if k not in _cache:
        _cache[k] = (cfg, R.evaluate(cfg))
    return _cache[k][1]


def fmt(r):
    return (f"obj={r['objective']:.4f} acc={r['acc']*100:.2f} kap={r['kappa']:.4f} "
            f"minrec={r['min_recall']*100:.1f} serr={r['structure_err']:.3f} "
            f"remB={r['bouts_pred']['rem']:.2f} remLen={r['median_len_pred']['rem']:.0f}")


def perturb(cfg, rng, scale):
    def lg(v, lo, hi, s):
        return float(np.clip(v * np.exp(rng.normal(0, s * scale)), lo, hi))

    def ad(v, lo, hi, s):
        return float(np.clip(v + rng.normal(0, s * scale), lo, hi))

    return replace(
        cfg,
        gate_w=lg(cfg.gate_w, 0.2, 12.0, 0.22),
        temp=lg(cfg.temp, 0.4, 2.0, 0.10),
        prior_alpha=ad(cfg.prior_alpha, 0.0, 1.0, 0.06),
        aw_boost=lg(cfg.aw_boost, 0.3, 8.0, 0.14),
        rem_boost=lg(cfg.rem_boost, 0.2, 4.0, 0.14),
        rem_smooth_alpha=ad(cfg.rem_smooth_alpha, 0.0, 1.0, 0.10),
        diag_scale=tuple(lg(v, 0.01, 10.0, 0.28) for v in cfg.diag_scale),
        entry_bonus=tuple(ad(v, -4.0, 4.0, 0.28) for v in cfg.entry_bonus),
    )


p = json.loads(Path("rem_07_winner.json").read_text())
WHICH = [("regime_A_kappa", cfg_from(p["best_objective"]["config"])),
         ("regime_B_structure", cfg_from(p["best_structure"]["config"]))]

i = int(sys.argv[1])
tag, seed = WHICH[i]
rng = np.random.default_rng(7000 + i)
t0 = time.time()
cur = seed
curr = ev(cur)
best, bestr = cur, curr
print(f"[{tag}] seed {fmt(curr)}")
sys.stdout.flush()

budget = 760.0
it = 0
while time.time() - t0 < budget:
    it += 1
    f = (time.time() - t0) / budget
    scale = 0.9 if f < 0.4 else (0.45 if f < 0.75 else 0.2)
    c = perturb(cur, rng, scale)
    r = ev(c)
    if r["objective"] > curr["objective"]:
        cur, curr = c, r
        if r["objective"] > bestr["objective"]:
            best, bestr = c, r
            print(f"  [{tag} it{it}] {fmt(r)}")
            sys.stdout.flush()
    elif rng.random() < 0.03:
        cur, curr = c, r

rows = [(c, r) for c, r in _cache.values() if r["min_recall"] >= GATE]
bs = min(rows, key=lambda cr: cr[1]["structure_err"])
Path(f"rem_08_{tag}.json").write_text(json.dumps(
    {"best_objective": {"config": asdict(best), "result": bestr},
     "best_structure": {"config": asdict(bs[0]), "result": bs[1]}},
    indent=1, default=str))
print(f"[{tag}] BEST {fmt(bestr)} delta={bestr['objective']-BASE_OBJ:+.4f}")
print(f"[{tag}] BEST-STRUCT {fmt(bs[1])}")
print(f"[{tag}] {it} iters, {len(_cache)} evals, {time.time()-t0:.0f}s")
