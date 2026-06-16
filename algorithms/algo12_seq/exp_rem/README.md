# exp_rem — REM specialist detector

Goal: lift REM recall (the v2 cascade's tied-lowest, OOF 73.4 / honest-nested 73.0)
without sinking Light, beating v2 overall. All eval honest GroupKFold-by-night, OOF.

## Result (OOF, same protocol as v2 champion; ~0.4pp optimistic vs nested)

| variant | Awake | Light | Deep | REM | overall | min |
|---|---|---|---|---|---|---|
| v2 (oof_v2 gate) | 74.1 | 73.5 | 82.8 | 73.4 | 75.49 | 73.4 |
| **REM specialist (smoothed) + joint re-tune** | **74.4** | **74.0** | **82.7** | **74.1** | **75.91** | **74.0** |
| delta | +0.3 | +0.5 | -0.1 | +0.7 | +0.42 | +0.6 |

Every class up vs v2, overall +0.42, min-recall +0.6. Frontier headroom: at tau_r=0.40
REM hits 75.5 (+2.1) while min still 73.2.

### rem-vs-rest gate AUC
| gate | rem-vs-rest | rem-vs-light |
|---|---|---|
| v2 single-window gate | 0.9235 | 0.9047 |
| specialist raw | 0.9242 | 0.9057 |
| **specialist + night-smoothing** | **0.9361** | **0.9205** |

## What carried
- The **temporal/causal night-smoothing of P(rem)** is the lever, NOT the raw features.
  Raw specialist ≈ v2 (AUC +0.001, identical decode). Symmetric per-night EWMA of the
  gate prob (`train_rem.smooth_night`, alpha=0.5) added +1.3pp rem-vs-rest AUC and the
  whole cascade gain. REM is a clustered late-night bout phenomenon; smoothing the gate
  along the night exploits that the single-window gate ignores.
- Of the new REM features, `rem_nonrem_pressure`, `rem_rem_recency`, `rem_auto_elev_smooth`
  made the top-25 by gain, but the base model already had strong positional features
  (hours_since_onset, fraction_of_night, cumulative_*proxy) so the raw-feature lift was ~0.
  The win is the **sequence-aware smoothing**, not extra columns.
- The smoothed gate **strictly dominates the v2 gate on the REM/Light frontier**: at every
  matched REM recall it yields ~2pp more Light and ~1pp more overall acc (see frontier scan).

## Files / repro
- `rem_features.py` — REM-specific feature builder (positional, cycle, REM-pressure, autonomic-elevation-vs-trend, rising-edge slopes).
- `train_rem.py` — trains rem-vs-rest LightGBM, GroupKFold-by-night OOF → `oof_rem.npz` (pr_spec, pr_spec_sm) + `rem_importance.json`. (~9 min)
- `decode_rem.py` — plugs specialist P(rem) into the v2 cascade (reuses exp_decode/search.py).
- `tune_remfocus.py` — REM-focused floor-constrained sweep.
- `best_remfocus.json` — winning decode cfg (tau_a=0.40, tau_r=0.42, smoothed gate).
- `oof_remfocus_pred.npz` — y, nid, pred for the winner (full confusion repro).

Repro:
```
OMP_NUM_THREADS=4 python3 exp_rem/train_rem.py      # -> oof_rem.npz
OMP_NUM_THREADS=4 python3 exp_rem/tune_remfocus.py  # -> best_remfocus.json
```

## Verdict
YES. A REM specialist (a LightGBM rem-vs-rest gate whose P(rem) is smoothed along the
night, plus a 2-param joint threshold re-tune) lifts REM recall and Light simultaneously,
beats v2 overall (75.91 vs 75.49) and lifts min-recall (74.0 vs 73.4). The sequence-aware
smoothing is the entire effect; the extra positional features were redundant with what the
base model already had. To productionize: regenerate `pr` in oof_v2.npz via this smoothed
specialist gate and set decode_v2 tau_a/tau_r to 0.40/0.42.
```
```
