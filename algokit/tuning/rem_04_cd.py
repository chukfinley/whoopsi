"""REM fragmentation, step 4: joint coordinate descent.

Single-axis sweeps top out at obj 0.6619 (diag_scale[awake]=0.7). The reason
is the hard min_recall gate: every lever that raises kappa a lot (light entry
bonus, low gate_w, low aw_boost) does it by starving AWAKE, which is the
weakest stage. So the levers must move together — trade REM/light structure
for kappa while paying awake back with aw_boost / diag_scale[awake].
"""
from dataclasses import replace
import itertools
import sys
import time

import numpy as np

import research as R
import rem_hsmm_fix
from harness import Config

rem_hsmm_fix.apply()

BASE_OBJ = 0.6583871158417144
_cache = {}


def ev(cfg):
    k = cfg.key()
    if k not in _cache:
        _cache[k] = R.evaluate(cfg)
    return _cache[k]


def fmt(r):
    return (f"obj={r['objective']:.4f} acc={r['acc']*100:.2f} kap={r['kappa']:.4f} "
            f"minrec={r['min_recall']*100:.1f} serr={r['structure_err']:.3f} "
            f"B={r['bouts_pred']['awake']:.1f}/{r['bouts_pred']['light']:.1f}/"
            f"{r['bouts_pred']['deep']:.1f}/{r['bouts_pred']['rem']:.1f} "
            f"remLen={r['median_len_pred']['rem']:.0f}")


SCALARS = [
    ("gate_w",           [0.5, 0.75, 1.0, 1.25, 1.5], "mul", (0.5, 12.0)),
    ("temp",             [0.9, 0.95, 1.0, 1.05, 1.12], "mul", (0.5, 2.0)),
    ("prior_alpha",      [-0.15, -0.05, 0.0, 0.05, 0.15], "add", (0.0, 1.0)),
    ("aw_boost",         [0.7, 0.85, 1.0, 1.15, 1.35], "mul", (0.5, 8.0)),
    ("rem_boost",        [0.75, 0.9, 1.0, 1.1, 1.3], "mul", (0.3, 4.0)),
    ("rem_smooth_alpha", [-0.25, -0.1, 0.0, 0.1, 0.25], "add", (0.0, 1.0)),
]
TUPLES = [
    ("diag_scale",  [0.3, 0.55, 0.8, 1.0, 1.25, 1.8, 3.0], "mul", (0.01, 8.0)),
    ("entry_bonus", [-1.5, -0.7, -0.3, 0.0, 0.3, 0.7, 1.5], "add", (-4.0, 4.0)),
]


def coord_descent(start: Config, rounds=4, tag=""):
    cur = start
    best = ev(cur)
    for rd in range(rounds):
        improved = False
        shrink = 0.55 ** rd
        for name, steps, kind, (lo, hi) in SCALARS:
            v0 = getattr(cur, name)
            cands = []
            for s in steps:
                v = v0 * (1 + (s - 1) * shrink) if kind == "mul" else v0 + s * shrink
                v = float(np.clip(v, lo, hi))
                if v != v0:
                    cands.append(v)
            for v in dict.fromkeys(cands):
                c = replace(cur, **{name: v})
                r = ev(c)
                if r["objective"] > best["objective"] + 1e-6:
                    cur, best, improved = c, r, True
        for name, steps, kind, (lo, hi) in TUPLES:
            for i in range(4):
                t0 = list(getattr(cur, name))
                cands = []
                for s in steps:
                    v = t0[i] * (1 + (s - 1) * shrink) if kind == "mul" else t0[i] + s * shrink
                    v = float(np.clip(v, lo, hi))
                    if v != t0[i]:
                        cands.append(v)
                for v in dict.fromkeys(cands):
                    t = list(getattr(cur, name))
                    t[i] = v
                    c = replace(cur, **{name: tuple(t)})
                    r = ev(c)
                    if r["objective"] > best["objective"] + 1e-6:
                        cur, best, improved = c, r, True
        print(f"  {tag} round {rd}: {fmt(best)}  (evals={len(_cache)})")
        sys.stdout.flush()
        if not improved:
            break
    return cur, best


t0 = time.time()
base = R.baseline_config()
starts = {
    "from_baseline": base,
    "diag_awake0.7": replace(base, diag_scale=(0.7, 1.0, 1.0, 1.0)),
    "gatew3+deep0.2": replace(base, gate_w=3.0, diag_scale=(1.0, 1.0, 0.2, 1.0)),
    "lightentry+awb": replace(base, entry_bonus=(0.0, 1.0, 0.0, 0.0), aw_boost=4.2),
    "remfrag": replace(base, diag_scale=(0.7, 1.0, 0.3, 0.4),
                       entry_bonus=(0.0, 0.0, 0.0, 1.0), rem_smooth_alpha=0.3),
}

results = {}
for tag, s in starts.items():
    print(f"[{tag}] start: {fmt(ev(s))}")
    cfg, r = coord_descent(s, rounds=4, tag=tag)
    results[tag] = (cfg, r)
    print(f"[{tag}] FINAL {fmt(r)}")
    print(f"   cfg={cfg}\n")
    sys.stdout.flush()

bt, (bc, br) = max(results.items(), key=lambda kv: kv[1][1]["objective"])
print(f"BEST START: {bt}  {fmt(br)}")
print(f"cfg={bc}")
print(f"baseline obj={BASE_OBJ:.4f}  delta={br['objective']-BASE_OBJ:+.4f}")
print(f"\nelapsed {time.time()-t0:.1f}s, evals={len(_cache)}")

import json, pathlib
pathlib.Path("rem_04_best.json").write_text(json.dumps(
    {k: {"config": v[0].__dict__, "result": v[1]} for k, v in results.items()},
    indent=1, default=str))
