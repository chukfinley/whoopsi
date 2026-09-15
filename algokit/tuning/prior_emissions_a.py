"""Stage A: how much authority should the gates have?

Sweep em_mode x adaptive_gate x gate_w at temp=1, then temp for the best of each
mode. 'blend' adds gate_w * gate_loglik to log(p4) (unbounded, so it needs a much
smaller gate_w than 'gate_prob', which mixes with weight gate_w/(1+gate_w) and
saturates near 1).
"""
import time
from dataclasses import replace

import research as R

base = R.baseline_config()
t0 = time.time()
rb = R.evaluate(base)
print(f"one evaluate = {time.time()-t0:.2f}s; baseline obj={rb['objective']:.4f}\n")

BEST = {}
for mode, gws in (("gate_prob", [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 14, 20]),
                  ("blend", [0.1, 0.25, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0])):
    for ag in (False, True):
        rows = []
        for gw in gws:
            cfg = replace(base, em_mode=mode, adaptive_gate=ag, gate_w=gw)
            r = R.evaluate(cfg)
            rows.append((cfg, r))
            flag = "" if r["min_recall"] >= 0.725 else " GATED"
            print(f"{mode:10s} ag={int(ag)} gw={gw:<5} acc={r['acc']*100:.2f} "
                  f"k={r['kappa']:.4f} minr={r['min_recall']*100:.1f} "
                  f"st={r['structure_err']:.3f} obj={r['objective']:.4f}{flag}")
        c, r = max(rows, key=lambda t: t[1]["objective"])
        BEST[(mode, ag)] = (c, r)
        print(f"  -> best {mode} ag={ag}: gw={c.gate_w} obj={r['objective']:.4f}\n")

print("=== temp sweep on each mode/ag best ===")
for k, (c, _) in BEST.items():
    rows = []
    for temp in [0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0]:
        cfg = replace(c, temp=temp)
        r = R.evaluate(cfg)
        rows.append((cfg, r))
        flag = "" if r["min_recall"] >= 0.725 else " GATED"
        print(f"{k[0]:10s} ag={int(k[1])} gw={c.gate_w} temp={temp:<5} "
              f"acc={r['acc']*100:.2f} k={r['kappa']:.4f} minr={r['min_recall']*100:.1f} "
              f"st={r['structure_err']:.3f} obj={r['objective']:.4f}{flag}")
    cc, rr = max(rows, key=lambda t: t[1]["objective"])
    print(f"  -> best {k}: gw={cc.gate_w} temp={cc.temp} obj={rr['objective']:.4f}\n")
