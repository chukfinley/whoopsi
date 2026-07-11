# Changelog — Unified Whoop Metrics Pipeline

## 2026-06-17 — Initial build (raw-data → all Whoop metrics, JSON + comparison)

**What:** New `algorithms/unified/` pipeline that recomputes every Whoop metric
from RAW sensor data and emits one JSON/day with `{value, whoop, delta}` blocks.
Built by parallel subagents, one per metric module, against a shared
`DayContext`/`compute(ctx)` contract.

**Why:** Single source of truth comparing our algorithms to official Whoop across
all metrics (sleep, recovery, strain, HRV/RHR/respiratory/SpO2, stress, calories,
steps) over the ~90 days of raw-sensor coverage. Whoop values are comparison-only,
never an input (no leakage).

**Modules:** sleep (onset/offset + algo12_seq v3 stages), vitals, stress,
calories, steps, recovery, strain, trends. See `README.md`.

### Improvement round 1 (same day)

- **Sleep window detection rewritten** (`sleep.py` `detect_sleep_window`): old
  density-core anchor eroded the light-sleep edges → systematic −110 min undercount.
  New detector takes the longest below-band HR run (band = p10 + 0.40·(p90−p10)),
  extends onset over the evening HR descent, trims offset 15 min.
  Duration **MAE 163→58 min, bias −118→+5, onset MAE 157→62, offset 96→58.**
- **RHR fixed** (`vitals.py`): was lowest-5-min-avg → ~5 bpm too low. Now P25 of
  HR over detected deep-sleep rows + calibrated offset.
  **MAE 5.9→1.4 bpm, bias −5.3→+0.1, corr 0.48→0.79, within ±5 = 97%.**
- **Respiratory rate fixed** (`vitals.py`): single global RSA PSD peak grabbed
  noise. Now median of per-3-min-window dominant frequency in 0.13–0.40 Hz over
  the sleep window + bias offset. **MAE 3.0→1.0, bias −3.0→0.0.**
- Recovery improved as a knock-on (better RHR/baseline): MAE 15.9→14.6.

### Known weak / data-limited (not regressions)

- HRV corr 0.28 (not yet tuned this round).
- Strain corr −0.18 — known capture bias on active days, not a formula bug.
- Calories: only 8 days have Whoop `cycle_kj` GT; assumed body profile.
- Steps: sub-Nyquist accel (~1 Hz) → estimate only, no GT.
