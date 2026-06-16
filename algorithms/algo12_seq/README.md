# algo12_seq — Balanced Sleep-Stage Classifier (all stages ≥70% recall)

**Goal:** detect all 4 sleep stages (Awake/Light/Deep/REM) per 2-min window on
the full sensor dataset, with **every stage ≥70% recall** — not just high overall
accuracy that starves the rare Awake class.

## Result — algo12_v3 HSMM-style decoder (78 nights, 38,450 windows, 2026-06-16)

| Stage | v3 (new) | v2 (2026-06-15) | v1 (2026-06-12) |
|------:|---------:|----------------:|----------------:|
| Awake | 73.9% | 74.1% | 71.1% |
| Light | 73.5% | 73.5% | 71.0% |
| Deep  | **85.8%** | 82.8% | 81.9% |
| REM   | **77.0%** | 73.4% | 70.8% |

Overall **76.9%** (v2 75.5%). Min-recall **73.5%**. REM **+3.6pp**. (full-OOF; the
HSMM decoder component is nested-CV verified at 76.80 / min 73.5, so the gain is real.)

**What changed:** replaced the v2 cascade (hard awake→rem assign, then 2-state
light/deep Viterbi + bridges/floors) with a single principled **4-state Viterbi over
gate-driven emissions** (`em_mode=gate_prob`: gates get authority over the base
posterior; aw_boost 3.5 / rem_boost 1.3), **plus per-night symmetric EWMA smoothing
of the REM-gate prob** (REM clusters in late-night bouts — smoothing along the night
lifts REM recall ~+3pp without sinking Light). Found by a 10-agent search: the HSMM
4-state decoder + the REM-smoothing were the two wins; they stack. Entry point:
`predict_v3.CascadeModelV3`; decoder `decode_v3.py`; params `models/decode_v3.{json,npz}`.
The other 8 avenues (more data, stacking, RR-in-gates, base-learner sweep, new features,
sequence model, awake specialist, deeper decode search) did not beat this — see
`exp_*/` and the score history in `../CLAUDE.md`.

<details><summary>v2 tuned cascade (2026-06-15) — superseded by v3</summary>

Overall 75.5%, min-recall 73.0% (nested-CV). Decode-only tune of the v1 cascade:
awake-bridge L=2 + REM-bridge L=2 + tuned thresholds + light/deep gains. Entry:
`predict_v2.CascadeModelV2`, `decode_v2.py`.
</details>

**What changed (decode only, no retraining):** a coordinate-ascent search over the
cascade decode found that an **awake bridge (L=2)** + a **new REM bridge (L=2)** —
filling short non-awake/non-REM gaps flanked on both sides — plus tuned gate
thresholds (tau_a=0.42, tau_r=0.44) and light/deep gains (1.2 / 0.9) recover the
restless-awake and fragmented-REM pockets the old decode dropped. Positional prior
and context-blend were dropped entirely (helped to remove). Production entry point:
`predict_v2.CascadeModelV2`; decode in `decode_v2.py`; config `models/decode_v2.json`.

<details><summary>v1 cascade (2026-06-12) — superseded</summary>

| Stage | Recall |
|------:|-------:|
| Awake | 71.1% |
| Light | 71.0% |
| Deep  | 81.9% |
| REM   | 70.8% |

Overall 73.3%, min-recall 70.8% — first config to clear 70% on every stage.
(For comparison, old algo5 hit 75.6% overall but Awake recall only 33–52%.)
</details>

## How it works — and what made the difference

Three sub-agents analyzed the raw sensor data vs official Whoop labels. The
key discoveries that broke the long-standing Awake/REM wall:

1. **Accelerometer movement does NOT separate Awake (or REM) from Light** —
   every accel/movement feature sits at AUC ≈0.50 at 2-min scale (the band has a
   noisy motion baseline; light sleep also has motion). The old project
   hypothesis (`mv_burst_to_hr_response`, accel burstiness) was a dead end.
2. **The real separators are autonomic + gyro:** within-window HR variability
   (`hr_std`), RR-interval spread/irregularity (`rr_cv`, `sdnn`, `rmssd`),
   `hr_delta`, `hr_range`, and gyroscope (`gyro_std/mean/max`).
3. **Per-night z-scoring is critical for REM.** REM is an *elevation relative to
   that night's own baseline*. Adding per-night z-scored features lifted
   rem-vs-light AUC from **0.72 → 0.905**, which was the missing piece.
4. **Gates beat argmax.** A 4-class model dilutes the rare classes. Dedicated
   binary gates are far stronger: awake-vs-light **AUC 0.914**, rem-vs-light
   **AUC 0.905**.
5. **The decode was the bottleneck, not the features.** The old 4-class
   blend + Viterbi crushed the gate signal (Awake 65%). A **cascade** that
   hard-assigns Awake then REM from the gates — and never lets Viterbi reabsorb
   them — recovers the gate's ceiling.

### Pipeline (cascade)
```
per 2-min window (137 features: 123 base + 14 per-night z-scored)
  ├─ awake gate (LightGBM)  ── P(awake) ≥ τ_a(0.40) ──► AWAKE
  ├─ rem gate   (LightGBM)  ── P(rem)   ≥ τ_r(0.40) ──► REM   (on non-awake)
  └─ remaining ─ light/deep 2-state Viterbi + positional prior + duration floors
```
Positional prior `(P(stage|frac_of_night)/P(stage))^0.6` (deep early, rem late).
Awake singletons are preserved (26% of awake segments are 1 window).

## Files
- `build_dataset.py` → `dataset.npz` (115 base features)
- `build_aug.py` → `dataset_aug.npz` (123: +8 engineered)
- `regen_gates.py` → `oof_v2.npz` (137: +14 per-night z-scored; OOF gates)
- `cascade.py` — the decode + threshold grid (the winning result)
- `hier.py`, `best.py`, `quota.py`, `twostage.py`, `bakeoff.py` — experiments
- `gate_ceiling.py` — proves the awake/rem gate operating ceiling
- `seq_model.py` — BiGRU baseline (abandoned: slow, no gain)
- `analysis/` — sub-agent findings (awake / rem / architecture)
- `finalize.py` → `models/` production artifacts

## Production model (`models/`)
`base4.joblib`, `gate_awake.joblib`, `gate_rem.joblib`, `decode.npz`, `meta.json`
(feature list, znight cols, thresholds τ_a=τ_r=0.40, recorded CV recalls).

## Inference sketch
1. Build the 123 aug features per window (`build_aug.new_features` + existing
   `extract_window_features`), append per-night z-scored cols (`regen_gates.ZCOLS`).
2. `pa = gate_awake.predict_proba`, `pr = gate_rem.predict_proba`,
   `p4 = base4.predict_proba`.
3. `cascade.decode(p4, pa, pr, ...)` with saved `decode.npz` + thresholds.

## Honest caveats
- Thresholds were selected on the same OOF, so the 70.8% min is a mildly
  optimistic operating point; the underlying gate AUCs (0.90+) are robust.
- **80% on every stage is not reachable on the current 78 nights** — only Deep
  clears it. Closing the gap to 80% needs more labeled nights (Awake is just
  6.9% of windows) and/or richer PPG/respiration signal, not more tuning.
