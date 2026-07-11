# Bevel / Superset — Fitness algorithms

Method: binary strings + Swift metadata + Bevel's own in-app help text. Key realization that the
brief over-scoped this: **most "fitness" numbers Bevel shows are imported, not computed.**

| Metric | Bevel computes it? | Source |
|---|---|---|
| **Cardio Load** | YES | ATL/CTL training-load model — `PhoneCardioLoadDataService.swift`, `CardioLoadBreakdown` |
| **HR zones** | YES | boundaries from maxHR / HR-reserve / LTHR — `HeartRateZonesService.swift`, `HrZoneCalc{percentMaxHr,percentHrr,percentLthr,manual}` |
| **HR recovery** | YES (classify) | 1-min HR drop → `HrRecoveryZone{poor,fair,good,excellent,superior}` |
| **VO2max** | NO — imported | Apple Health `HKQuantityTypeIdentifierVO2Max` (feature research + no compute fn in binary) |
| **Workout calories** | NO — imported | HealthKit/Garmin active energy (`totalEnergyBurned` field on WorkoutData) |
| **Per-workout strain** | YES | TRIMP — see `workout_strain.md` |
| **TDEE (daily kcal)** | YES | Mifflin–St Jeor — see `tdee.md` |

## Cardio Load — HIGH on structure, MED on EWMA constants
Bevel's in-app help text (verbatim from the binary):
> "Cardio Load helps you gauge whether you're overtraining, detraining or maintaining a balanced
> workout routine. This metric shows your **short-term load (ATL) from the last 7 days**, within an
> optimal range that considers your **long-term load (CTL) over the last 6 weeks**."

⇒ Classic **Banister ATL/CTL** model:
- daily load = per-day training load (the per-workout strain / TRIMP, see workout_strain.py)
- **ATL** = EWMA, τ ≈ 7 days; **CTL** = EWMA, τ ≈ 42 days (6 weeks)
- "optimal range" = ATL relative to CTL (acute:chronic workload ratio). Status bands in fitness.py
  follow the ACWR convention (<0.8 detraining, 0.8–1.3 balanced, >1.5 overreaching).
- The exact EWMA decay was NOT byte-confirmed (the data service is async/runtime-driven); standard
  Banister τ used. The 7-day / 6-week windows ARE confirmed (help text).

## HR zones — MED
`HeartRateZonesService` builds 5 zones from a reference via `HrZoneCalc`:
`percentMaxHr` (default), `percentHrr` (Karvonen: restingHR + p·(maxHR−restingHR)), `percentLthr`,
or `manual`. Default boundary percentages (Z1..Z5 = 50/60/70/80/90/100%) are the common convention;
Bevel lets the user override maxHR and method, so exact defaults are configuration, not a fixed formula.

## HR recovery — MED
1-minute HR drop after peak exertion classified into `HrRecoveryZone{poor,fair,good,excellent,superior}`.
Band thresholds in fitness.py follow standard HRR fitness cutoffs (<12 poor … ≥40 superior); the exact
in-binary cutoffs were not isolated.

## Whoop-data coverage
- Cardio Load: YES (feed per-day strain from our pipeline).
- HR zones: YES (maxHR + RHR from our data).
- HR recovery: YES if we capture post-workout HR.
- VO2max / workout kcal: not applicable (Bevel imports these; not algorithms).
