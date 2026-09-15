"""Bank the joint-search results on the shared leaderboard."""
import json
from pathlib import Path

import research as R
from joint_02_refine import to_cfg

HERE = Path(__file__).resolve().parent
HYP = ("The decoder levers interact, so single-factor sweeps cannot reach the "
       "optimum: emission temperature rescales every emission, which the "
       "transition edits (diag_scale, entry_bonus) then have to be rebalanced "
       "against, and gate_w trades directly against aw_boost.")

ROWS = [
 ("joint_cons.json",
  "RECOMMENDED. Joint random search (1604 draws over the full continuous space) "
  "-> soft-constraint (1+lambda) ES refinement, ~9k evaluations. Ranked by a "
  "SOFT objective during the climb because the real one has a 1.0 cliff at "
  "min_recall 0.7246 and only 15/1604 random draws landed feasible, so a hard "
  "ranking gives the climber no gradient. This run held a raised floor "
  "(min_recall >= 74.6%), ABOVE baseline's 74.0%, deliberately trading ~0.002 "
  "objective for margin. Robustness: 40/40 single-axis perturbations still beat "
  "baseline; 120 neighbours at 5% jitter all beat baseline and none tripped the "
  "gate; at 10% jitter kappa-minus-structure stays above baseline 100% of the "
  "time and 19% trip the gate. Per-night: better on 49/78 nights, +0.0095 / "
  "+0.0121 mean kappa delta on the two night halves. No single lever moved from "
  "the baseline reproduces it: 7 of the 8 differing fields break the min_recall "
  "gate on their own, and greedy accumulation stays infeasible until the last "
  "field is added."),
 ("joint_refined.json",
  "Edge-optimal variant: higher objective (0.6727 vs 0.6709) but it sits ON the "
  "min_recall cliff at 72.5% against a 72.46% gate. Its KAPPA is just as robust "
  "(gate-free score above baseline for 100% of jittered neighbours) but 49% of "
  "5%-jitter neighbours fall through the constraint, versus 0% for the "
  "recommended config. Recorded as the unconstrained optimum, not as a shipping "
  "candidate."),
 ("joint_hsmm.json",
  "Best explicit-duration HSMM found by the SAME joint search (308 configs + "
  "refinement, gate/boost/transition levers free rather than pinned at the "
  "shipped values). It reproduces the earlier probe's finding under joint "
  "tuning: the HSMM buys the best bout structure of anything tested "
  "(structure_err 0.225 vs 0.264 baseline) but gives back kappa, so it loses to "
  "plain Viterbi at equal tuning effort. The duration model is not the lever."),
]

for f, notes in ROWS:
    p = HERE / f
    if not p.exists():
        continue
    cfg = to_cfg(json.loads(p.read_text())[0]["config"])
    res = R.evaluate(cfg)
    R.record("joint_search", HYP, cfg, res, notes)
    print(f"recorded {f}: obj={res['objective']:.4f} acc={res['acc']*100:.2f} "
          f"kappa={res['kappa']:.4f} minrec={res['min_recall']*100:.1f} "
          f"serr={res['structure_err']:.3f}")
