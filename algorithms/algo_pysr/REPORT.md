# algo_pysr — Symbolic Regression Results

PySR (SymbolicRegression.jl) was used to discover closed-form formulas
for Whoop's published Recovery, Sleep, and day-Strain scores. Inputs are
the contributor metrics that Whoop itself shows in the deep-dive tiles.

Data source: `whoop_backup/deep_dive/*.json`  (n≈259 days)

## Recovery
- Rows used: 200
- Features: `['hrv', 'rhr', 'resp_rate', 'sleep_perf', 'hrv_baseline', 'rhr_baseline']`
- Baseline (algo4_calibrated) MAE: **2.76**

| Complexity | MAE | Equation |
|---:|---:|---|
| 13 | 6.203 | `(hrv - ((((hrv_baseline + hrv_baseline) - sleep_perf) * 0.6819538) + -44.30289)) * 1.0649501` |
| 11 | 6.334 | `hrv - ((((hrv_baseline + hrv_baseline) - sleep_perf) * 0.69324726) + -49.78291)` |
| 9 | 6.597 | `hrv - (hrv_baseline - ((sleep_perf * 0.66825694) + 13.764116))` |
| 7 | 6.828 | `(hrv - hrv_baseline) - (sleep_perf * -0.84390324)` |
| 5 | 8.67 | `(hrv - hrv_baseline) + 65.99886` |

**Best equation (cx=13, MAE=6.203):**

```
recovery_score ≈ (hrv - ((((hrv_baseline + hrv_baseline) - sleep_perf) * 0.6819538) + -44.30289)) * 1.0649501
```

Vs `algo4_calibrated` (MAE 2.76): Δ = +3.44  → worse than baseline.


## Sleep
- Rows used: 200
- Features: `['hours_vs_needed', 'consistency', 'efficiency', 'stress_pct']`
- Baseline (algo4_calibrated) MAE: **1.99**

| Complexity | MAE | Equation |
|---:|---:|---|
| 20 | 3.33 | `(-6.3975234 * ((-0.408493 * sqrt(stress_pct + ((consistency + stress_pct) - log(0.4976853)))) - sqrt(hours_vs_needed))) - (stress_pct - -0.408493)` |
| 15 | 3.333 | `(-6.3975234 * ((-0.408493 * sqrt((stress_pct + consistency) + stress_pct)) - sqrt(hours_vs_needed))) - stress_pct` |
| 13 | 3.341 | `(-6.3975234 * ((-0.408493 * sqrt(consistency + stress_pct)) - sqrt(hours_vs_needed))) - stress_pct` |
| 12 | 3.366 | `(((stress_pct + consistency) / 4.861045) - (sqrt(hours_vs_needed) * -7.221121)) - stress_pct` |
| 11 | 3.401 | `(((sqrt(consistency) * -0.36695516) - sqrt(hours_vs_needed)) * -6.5630584) - stress_pct` |

**Best equation (cx=20, MAE=3.33):**

```
sleep_score ≈ (-6.3975234 * ((-0.408493 * sqrt(stress_pct + ((consistency + stress_pct) - log(0.4976853)))) - sqrt(hours_vs_needed))) - (stress_pct - -0.408493)
```

Vs `algo4_calibrated` (MAE 1.99): Δ = +1.34  → worse than baseline.


## Strain
- Rows used: 200
- Features: `['zone13_min', 'zone45_min', 'strength_min', 'steps']`

| Complexity | MAE | Equation |
|---:|---:|---|
| 14 | 1.04 | `sqrt((zone45_min + -13.808401) + (zone13_min + sqrt(steps / 1.8087504))) + sqrt(zone45_min)` |
| 12 | 1.125 | `sqrt((zone13_min + -13.534345) + sqrt(steps / 1.8202815)) + sqrt(zone45_min)` |
| 10 | 1.304 | `log(steps * (sqrt(zone13_min) + 0.10525264)) + sqrt(zone45_min)` |
| 9 | 1.399 | `sqrt(zone45_min) + log(steps * (0.10525264 + zone13_min))` |
| 8 | 1.434 | `sqrt(sqrt(steps)) + (sqrt(zone45_min) + -1.8535168)` |

**Best equation (cx=14, MAE=1.04):**

```
strain ≈ sqrt((zone45_min + -13.808401) + (zone13_min + sqrt(steps / 1.8087504))) + sqrt(zone45_min)
```


## Interpretation Notes

- For **Recovery**, expect a roughly weighted combination of `hrv` (positive),
  `rhr` (negative), `resp_rate` (slight negative), `sleep_perf` (positive).
  If PySR converges on something like `a*hrv - b*rhr + c*sleep_perf + d`
  that's the linearised form of Whoop's calibrated formula.
- For **Sleep**, the four contributors are essentially Whoop's own component scores;
  the formula is expected to be close to a weighted mean (MAE near 0).
- For **Strain**, since it's published as a 0-21 log-scaled load, expect a
  `log(...)` term over weighted zone times.
