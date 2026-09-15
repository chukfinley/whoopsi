"""REM fragmentation, step 6: parallel annealing refinement.

Usage: python3 rem_06_anneal.py <seed_index>

Coordinate descent from the shipped baseline converged to obj 0.6731 with
diag_scale=(0.53, 0.50, 0.18, 0.30) -- i.e. it shortened EVERY stage, not just
REM. That is the shape of the answer: the decoder is globally too sticky, and
REM is only the most visible symptom.

This step perturbs all axes at once (coordinate descent cannot cross the
diagonal valleys created by the min_recall cliff) and checkpoints to JSON so a
kill never loses the run. One process per seed, run in parallel.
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


def ev(cfg):
    k = cfg.key()
    if k not in _cache:
        _cache[k] = (cfg, R.evaluate(cfg))
    return _cache[k][1]


def fmt(r):
    return (f"obj={r['objective']:.4f} acc={r['acc']*100:.2f} kap={r['kappa']:.4f} "
            f"minrec={r['min_recall']*100:.1f} serr={r['structure_err']:.3f} "
            f"B={r['bouts_pred']['awake']:.1f}/{r['bouts_pred']['light']:.1f}/"
            f"{r['bouts_pred']['deep']:.1f}/{r['bouts_pred']['rem']:.1f} "
            f"remLen={r['median_len_pred']['rem']:.0f}")


CD_WINNER = Config(
    gate_w=2.65778033203125, temp=1.0, prior_alpha=0.0, adaptive_gate=False,
    em_mode='gate_prob', aw_boost=3.5, rem_boost=1.17,
    rem_smooth_alpha=0.46596875,
    diag_scale=(0.53169875, 0.50274799, 0.1845, 0.30),
    entry_bonus=(-0.465, 0.0, -1.1349125, -0.22575))

base = R.baseline_config()
SEEDS = [
    ("cd_winner", CD_WINNER),
    ("cd_winner_hsmm", replace(CD_WINNER, use_hsmm=True, dur_w=1.5)),
    ("short_all", replace(base, gate_w=3.0, diag_scale=(0.6, 0.5, 0.2, 0.3),
                          rem_smooth_alpha=0.3)),
    ("light_entry", replace(base, gate_w=3.0, aw_boost=4.0,
                            entry_bonus=(0.0, 1.0, 0.0, 0.5),
                            diag_scale=(0.7, 1.0, 0.3, 0.4))),
]


def perturb(cfg, rng, scale):
    def lg(v, lo, hi, s):
        return float(np.clip(v * np.exp(rng.normal(0, s * scale)), lo, hi))

    def ad(v, lo, hi, s):
        return float(np.clip(v + rng.normal(0, s * scale), lo, hi))

    return replace(
        cfg,
        gate_w=lg(cfg.gate_w, 0.5, 12.0, 0.25),
        temp=lg(cfg.temp, 0.5, 2.0, 0.09),
        prior_alpha=ad(cfg.prior_alpha, 0.0, 1.0, 0.06),
        aw_boost=lg(cfg.aw_boost, 0.5, 8.0, 0.14),
        rem_boost=lg(cfg.rem_boost, 0.3, 4.0, 0.14),
        rem_smooth_alpha=ad(cfg.rem_smooth_alpha, 0.0, 1.0, 0.10),
        diag_scale=tuple(lg(v, 0.01, 8.0, 0.30) for v in cfg.diag_scale),
        entry_bonus=tuple(ad(v, -4.0, 4.0, 0.30) for v in cfg.entry_bonus),
    )


def main(i):
    tag, seed = SEEDS[i]
    out = Path(f"rem_06_seed{i}_{tag}.json")
    rng = np.random.default_rng(1000 + i)
    t0 = time.time()
    cur = seed
    curr = ev(cur)
    best, bestr = cur, curr
    print(f"[{tag}] seed {fmt(curr)}")
    sys.stdout.flush()

    budget = 780.0                     # seconds of search, leaves room to dump
    it = 0
    while time.time() - t0 < budget:
        it += 1
        frac = (time.time() - t0) / budget
        scale = 1.0 if frac < 0.45 else (0.5 if frac < 0.8 else 0.22)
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
    bk = max(rows, key=lambda cr: cr[1]["kappa"])
    bs = min(rows, key=lambda cr: cr[1]["structure_err"])
    br_rem = min(rows, key=lambda cr: abs(cr[1]["bouts_pred"]["rem"] - 7.32))

    payload = {
        "tag": tag, "iters": it, "evals": len(_cache),
        "best_objective": {"config": asdict(best), "result": bestr},
        "best_kappa": {"config": asdict(bk[0]), "result": bk[1]},
        "best_structure": {"config": asdict(bs[0]), "result": bs[1]},
        "closest_rem_bouts": {"config": asdict(br_rem[0]), "result": br_rem[1]},
    }
    out.write_text(json.dumps(payload, indent=1, default=str))
    print(f"[{tag}] BEST {fmt(bestr)}  delta={bestr['objective']-BASE_OBJ:+.4f}")
    print(f"[{tag}] best_kappa {fmt(bk[1])}")
    print(f"[{tag}] best_struct {fmt(bs[1])}")
    print(f"[{tag}] done: {it} iters, {len(_cache)} evals, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]))
