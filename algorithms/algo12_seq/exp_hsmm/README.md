# exp_hsmm — duration-aware decoders for algo12_v2 sleep staging

Replaces the v2 cascade's ad-hoc **Viterbi + duration-floors + awake/REM bridges**
with two principled decoders, both run on the leakage-safe OOF arrays
(`../oof_v2.npz`: `p4` 4-class posterior, `pa` awake-gate, `pr` rem-gate — all
GroupKFold-by-night out-of-fold). NO retraining; decode-only, like exp_decode.

## Decoders (`hsmm.py`)
- **`viterbi4`** — standard 4-state Viterbi over gate-blended emissions
  (geometric dwell = the "no explicit duration model" control).
- **`hsmm_decode`** — 4-state explicit-duration Hidden Semi-Markov Model:
  per-state dwell-time distribution (NB moment-matched or smoothed empirical
  histogram) + non-self transition matrix + initial dist + positional priors.
  Segmental Viterbi, O(T·S·Dmax), duration loop vectorized.

Emissions (`build_emissions`, mode `gate_prob`) give the gates authority:
`awake=pa`, `rem=(1-pa)·pr`, light/deep split the remainder by p4's light:deep
ratio, then geometrically mixed with raw p4 (weight `gate_w`), with explicit
`aw_boost`/`rem_boost` log-odds and temperature. This is the dominant lever.

## Empirical dwell-time distributions (`dwell_analysis.py`, 1 win = 2 min)
| stage | n_bouts | median | mean | p90 | NB (r, p) |
|-------|--------:|-------:|-----:|----:|-----------|
| awake | 652 | 3 | 4.05 | 8 | (1.27, 0.24) |
| light | 1354 | 9 | 14.47 | 32 | (1.13, 0.07) |
| deep | 583 | 12 | 14.01 | 28 | (2.04, 0.13) |
| rem | 571 | 10 | 14.11 | 32 | (1.26, 0.08) |

Awake bouts are short (mean 8 min), the sleep stages long (~28 min) and
over-dispersed → NB is a good fit. This is exactly what the cascade approximated
with hard floors + bridges.

## Results — honest nested-CV (GroupKFold-by-night, 5-fold), 78 nights
Outer fold tunes a lean grid on TRAIN OOF, fits dwell/transition/prior on TRAIN,
applies to held-out; pooled held-out = the operating point (same protocol as
exp_decode/nested_cv.py and the v2 baseline).

| decoder | overall | Awake | Light | Deep | REM | min-recall |
|---------|--------:|------:|------:|-----:|----:|-----------:|
| **v2 cascade (champion)** | 75.5 | 73.0 | 73.2 | 84.0 | 73.0 | 73.0 |
| **viterbi4 (gate emis, per-fold tuned)** | **76.8** | 74.1 | 73.5 | 85.9 | 76.5 | **73.5** |
| viterbi4 (gate emis, fixed cfg) | 76.7 | 74.1 | 73.2 | 85.8 | 76.6 | 73.2 |
| **HSMM (NB durations, fixed cfg)** | **76.7** | 73.4 | 73.4 | 86.0 | 76.4 | **73.4** |
| HSMM (empirical-hist durations) | 76.5 | 72.6 | 73.5 | 85.0 | 76.5 | 72.6 |

Two honest protocols: (a) `nested_cv.py` re-tunes hyperparameters per fold
(viterbi4 only — HSMM too slow); (b) `nested_fixed.py` fixes the hyperparameters
to the best full-OOF config and re-fits only the data-driven params (dwell /
transition / prior) per train fold. Both give the same operating point within
noise.

**Optimism**: viterbi4 full-OOF (76.68 / 73.2) vs honest (76.67-76.80 / 73.2-73.5)
≈ 0 gap. HSMM full-OOF (76.75 / 73.5) vs honest (76.70 / 73.4) ≈ 0.05pp acc /
0.1pp min. Threshold optimism is negligible — the gate emissions don't overfit
the held-out nights, unlike the cascade's many bridge/floor knobs.

NB durations beat empirical histograms (73.4 vs 72.6 min): the smooth parametric
form generalizes; the noisy per-state histogram slightly overfits.

## Attribution
- **Gate-emission blend** = the win: viterbi4 (no duration model) already lifts
  overall +1.3pp and REM +3.5pp over the v2 cascade. The gates carry the
  awake/REM signal far better than p4's argmax, and feeding them as soft
  emissions into a 4-state Viterbi beats the cascade's hard threshold-gates.
- **Explicit duration modeling (HSMM)** adds only marginally over viterbi4 at
  full-OOF (+0.07pp acc, +0.3 min). The geometric self-transition of a plain
  4-state Viterbi, combined with strong emissions, already captures most of the
  dwell structure the floors/bridges were hand-coding.

## Files
- `hsmm.py` — decoders + param fitting + emissions
- `dwell_analysis.py` → `dwell_stats.json` — empirical dwell distributions
- `run.py` — full-OOF coord-ascent search → `fulloof_results.json`
- `nested_cv.py <decoder> <dur_mode>` → `nested_<decoder>_<dur_mode>.json` (honest)
- `repro.py` — reproduce `best_hsmm.json` on full OOF
- `best_viterbi4.json` / `best_hsmm.json` — winning configs

## Repro
```bash
OMP_NUM_THREADS=4 python3 dwell_analysis.py
OMP_NUM_THREADS=4 python3 repro.py                 # full-OOF (mildly optimistic)
OMP_NUM_THREADS=2 python3 nested_cv.py viterbi4 nb # honest, ~8 min
OMP_NUM_THREADS=2 python3 nested_cv.py hsmm nb     # honest, ~80 min (slow decode)
```
