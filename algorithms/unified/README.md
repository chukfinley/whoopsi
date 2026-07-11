# Unified Whoop Metrics Pipeline

Recomputes **every Whoop metric from RAW sensor data only** and writes one JSON
per day with our value next to the official Whoop value and the delta.

```
raw sensor data (whoop_unified.db: HR, RR intervals, accel, gyro, SpO2, skin_temp)
        │
        ▼   our algorithms (metric modules)
   per-day result  ──►  { value, whoop, delta }   (whoop = comparison ONLY, never an input)
```

## Run

```bash
cd algorithms
OMP_NUM_THREADS=4 .venv/bin/python -m unified.pipeline --date 2026-05-20   # one day
OMP_NUM_THREADS=4 .venv/bin/python -m unified.pipeline --all               # all days w/ coverage
```

Output → `unified/out/`:
- `<date>.json` — one full report per day
- `all_days.json` — every day report in a list
- `trends.json` — cross-day timeseries, 7/30-day rolling means, monthly aggregates,
  per-metric **accuracy summary** (MAE/bias/corr/within-tol vs Whoop), and a health/baseline block

## Architecture

| File | Role |
|---|---|
| `io.py` | load sensor (`data.db_loader`) + ground truth (`data.loader`), per-day slicing, caching |
| `contract.py` | `DayContext` dataclass + `compute(ctx)` interface + `cmp_block(ours, whoop)` helper |
| `pipeline.py` | orchestrator; runs modules per day in dependency order, assembles JSON |
| `metrics/sleep.py` | onset/offset detection (raw HR drop + low motion), duration/efficiency/WASO, algo12_seq **v3** hypnogram (stages), sleep performance |
| `metrics/vitals.py` | HRV (RMSSD/SDNN/pNN50), RHR (deep-sleep P25), respiratory rate (windowed RSA), SpO2, skin temp |
| `metrics/stress.py` | daytime LF/HF autonomic stress timeline + daily summary |
| `metrics/calories.py` | energy expenditure (Keytel HR model + Mifflin-St Jeor basal) |
| `metrics/steps.py` | step ESTIMATE from accel (sub-Nyquist @1Hz → cadence×duration proxy, confidence "low") |
| `metrics/recovery.py` | recovery 0-100 (algo4 calibrated formula over RAW vitals + trailing baseline) |
| `metrics/strain.py` | cardiovascular strain 0-21 (HR-zone load, log compression) |
| `metrics/trends.py` | `compute_all(reports)` cross-day analytics + accuracy table |

Module run order (producers before consumers): `sleep → vitals → stress → calories → steps → recovery → strain`, then `trends` over all days. The sleep module publishes `ctx.sleep_df` / `ctx.extras['sleep_window']` / `ctx.extras['hypnogram']`, which vitals/stress/recovery consume.

## Accuracy snapshot (90 days, 2026-01-28 → 2026-06-03)

| metric | n | MAE | bias | corr | within tol |
|---|--:|--:|--:|--:|--:|
| RHR | 77 | 1.4 bpm | +0.1 | 0.79 | 97% (±5) |
| Respiratory rate | 77 | 1.0 | 0.0 | — | 77% (±1.5) |
| Sleep duration | 80 | 58 min | +5 | 0.81 | 48% (±30) |
| Sleep performance | 77 | 11.6 | −5.2 | 0.40 | 68% (±10) |
| Recovery | 77 | 14.6 | −4.8 | 0.52 | 39% (±10) |
| HRV (RMSSD) | 77 | 12.9 ms | +2.1 | 0.28 | 48% (±10) |
| Strain | 81 | 3.5 | −0.9 | −0.18 | 38% (±2) |
| Calories | 8 | 522 | +396 | — | 38% (±300) |

## Honest limits

- **Steps**: strap accel is ~1 Hz → sub-Nyquist for ~2 Hz gait. NOT a true pedometer; cadence×active-duration estimate, confidence hard-coded "low". No Whoop step ground truth to validate.
- **Calories**: only 8 days have Whoop `cycle_kj` ground truth; assumed body profile (75 kg / 30 y / male) since none is known.
- **Strain**: weak/negative correlation — known data-capture bias on active days (see memory `project_strain_data_limit`), not a formula bug.
- **SpO2**: raw 0x2F SpO2 is uncalibrated PPG contact noise; filtered to 85-100% band, reported value-only (no Whoop GT).
- **Sleep duration** residual error is dominated by ~14 nights where Whoop's onset/offset falls in a sensor-coverage gap (unrecoverable from raw).
- Chronological **age** is not derivable from sensor data (`health.age = null`).
