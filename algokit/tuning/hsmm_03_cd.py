"""HSMM step 3: coordinate descent from several seeds.

The axis scan shows the HSMM trades awake recall against light recall. Awake
is the binding constraint (min_recall gate at 72.5%), so any config that buys
kappa by dropping awake is dead. Coordinate descent lets the emission knobs
(gate_w, temp, aw_boost, rem_boost, prior_alpha) rebalance the two while the
duration knobs (Dmax, dur_w, dur_mode) set the bout structure.

Seeds cover the three regimes seen in the scan:
  A  Dmax 45 / dur_w 1.5 — highest kappa under HSMM
  B  Dmax 60 — kappa at baseline level, awake recall too low
  C  Dmax 30 / dur_w 1.0 — best structure, kappa 0.013 short
"""
from dataclasses import replace
import time

import research as R

base = R.baseline_config()
BASE_OBJ = 0.6583871158417144
T_START = time.time()
BUDGET = 780.0

_seen = {}


def ev(cfg):
    k = cfg.key()
    if k not in _seen:
        _seen[k] = R.evaluate(cfg)
    return _seen[k]


def fmt(r):
    return (f"obj={r['objective']:.4f} acc={r['acc']*100:.2f} kap={r['kappa']:.4f} "
            f"minrec={r['min_recall']*100:.1f} serr={r['structure_err']:.3f} "
            f"B={r['bouts_pred']['awake']:.1f}/{r['bouts_pred']['light']:.1f}/"
            f"{r['bouts_pred']['deep']:.1f}/{r['bouts_pred']['rem']:.1f} "
            f"med={r['median_len_pred']['awake']:.0f}/{r['median_len_pred']['light']:.0f}/"
            f"{r['median_len_pred']['deep']:.0f}/{r['median_len_pred']['rem']:.0f}")


AXES = [
    ("gate_w", [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.5]),
    ("aw_boost", [2.6, 3.0, 3.2, 3.5, 3.8, 4.1, 4.5]),
    ("rem_boost", [1.1, 1.2, 1.3, 1.4, 1.5, 1.65]),
    ("temp", [0.7, 0.85, 1.0, 1.2, 1.45, 1.8]),
    ("prior_alpha", [0.0, 0.1, 0.2, 0.35, 0.5]),
    ("rem_smooth_alpha", [0.0, 0.35, 0.5, 0.7]),
    ("dur_w", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]),
    ("Dmax", [25, 30, 35, 40, 45, 55, 70]),
    ("dur_mode", ["nb", "hist"]),
]

SEEDS = {
    "A": replace(base, use_hsmm=True, dur_mode="nb", dur_w=1.5, Dmax=45,
                 gate_w=3.0, rem_smooth_alpha=0.0),
    "B": replace(base, use_hsmm=True, dur_mode="nb", dur_w=1.5, Dmax=60,
                 gate_w=3.0, aw_boost=4.0, rem_smooth_alpha=0.0),
    "C": replace(base, use_hsmm=True, dur_mode="nb", dur_w=1.0, Dmax=30,
                 gate_w=3.0, rem_smooth_alpha=0.0),
}

overall = None
for name, seed in SEEDS.items():
    cur, cur_r = seed, ev(seed)
    print(f"\n### seed {name}: {fmt(cur_r)}", flush=True)
    for sweep in range(3):
        improved = False
        for field, vals in AXES:
            if time.time() - T_START > BUDGET:
                print("  budget reached"); break
            best_v, best_r = getattr(cur, field), cur_r
            for v in vals:
                if v == getattr(cur, field):
                    continue
                r = ev(replace(cur, **{field: v}))
                if r["objective"] > best_r["objective"] + 1e-6:
                    best_v, best_r = v, r
            if best_v != getattr(cur, field):
                cur = replace(cur, **{field: best_v})
                cur_r = best_r
                improved = True
                print(f"  s{sweep} {field}->{best_v}: {fmt(cur_r)}", flush=True)
        if not improved or time.time() - T_START > BUDGET:
            break
    print(f"  seed {name} final: {fmt(cur_r)}"
          f"{'  *BEATS BASELINE*' if cur_r['objective'] > BASE_OBJ else ''}", flush=True)
    if overall is None or cur_r["objective"] > overall[1]["objective"]:
        overall = (cur, cur_r)

print(f"\n=== best over seeds ===\n{overall[0]}\n{fmt(overall[1])}")
print(f"recalls {overall[1]['recall']}")
print(f"evals={len(_seen)} elapsed={time.time()-T_START:.0f}s")
