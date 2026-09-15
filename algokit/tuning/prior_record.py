"""Record the prior_and_emissions results on the shared leaderboard.

Three rows: the positional-prior negative result, the best config found, and a
conservative variant whose weakest stage is not traded away.
"""
from dataclasses import replace
import research as R

base = R.baseline_config()
EXP = "prior_and_emissions"

ROWS = [
    (
        replace(base, prior_alpha=0.05),
        "prior_alpha is 0.0 in the shipped config and a fitted pos_prior (10 bins "
        "x 4 stages) is loaded but unused; sleep stages are strongly position "
        "dependent, so switching the prior on should be free kappa.",
        "REFUTED as a lever on its own. Swept prior_alpha 0 -> 4 with everything "
        "else at the shipped values. The optimum is alpha=0.05 and it is worth "
        "+0.0006 objective (kappa 0.6623 -> 0.6629), i.e. noise. From 0.1 upward "
        "every metric falls monotonically and min_recall breaks the gate at 0.75. "
        "The prior is redundant with information the gates already carry: p4 has "
        "fraction_of_night as a feature, so position is priced in twice. It was "
        "not left at 0.0 by oversight.",
    ),
    (
        replace(base, em_mode="blend", gate_w=0.7, aw_boost=8.0, rem_boost=1.3,
                temp=1.0, rem_smooth_alpha=0.25, prior_alpha=0.05),
        "em_mode is the real emission knob. 'gate_prob' rebuilds a 4-prob from "
        "the gates and mixes it in at weight gate_w/(1+gate_w) = 0.8, which "
        "saturates; 'blend' adds gate_w * gate_loglik to log(p4), so the gate "
        "evidence stays unbounded and gate_w becomes a genuine dial.",
        "BEST. blend at its own scale (gate_w 0.7 instead of 4.0) is worth "
        "kappa 0.6623 -> 0.6760. The catch: aw_boost=3.5 was fitted for "
        "gate_prob, where the gate carries the awake channel; in blend the awake "
        "channel only gets gate_w*log(pa), so at aw_boost=3.5 awake recall "
        "collapses to 60% and the config is gated. Raising aw_boost to ~8 "
        "restores it. Honest caveat: awake recall lands at 72.6%, 1.4pp under "
        "baseline and just inside the 1.5pp gate, so part of this gain is bought "
        "from the weakest stage. temp did nothing (1.0 optimal at every point), "
        "adaptive_gate is destructive in both modes (z-scoring the gates "
        "destroys their calibration: gate_prob collapses to kappa 0.00 by "
        "gate_w=10).",
    ),
    (
        replace(base, em_mode="blend", gate_w=0.6, aw_boost=9.0, rem_boost=1.3),
        "Same blend lever, but require the weakest stage to stay at or above the "
        "baseline's 74.0% rather than merely inside the 1.5pp gate.",
        "SAFE VARIANT. Buys nothing from awake recall (74.3%, above baseline's "
        "74.0%) and still beats the baseline on kappa (0.6707 vs 0.6623), "
        "accuracy (78.02 vs 77.28) and objective (0.6667 vs 0.6584). Prefer this "
        "one if the champion should not regress any stage.",
    ),
]

for cfg, hyp, notes in ROWS:
    r = R.evaluate(cfg)
    R.record(EXP, hyp, cfg, r, notes)
    print(f"recorded obj={r['objective']:.4f} acc={r['acc']*100:.2f} "
          f"k={r['kappa']:.4f} minr={r['min_recall']*100:.1f} "
          f"st={r['structure_err']:.3f}  {notes[:40]}...")

print("\n--- leaderboard top 8 ---")
for row in R.leaderboard(8):
    res = row["result"]
    print(f"{res['objective']:.4f}  k={res['kappa']:.4f} minr={res['min_recall']*100:.1f} "
          f"[{row['experiment']}]")
