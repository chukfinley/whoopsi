# Bevel (Superset) Algorithm Reverse-Engineering — Findings

App: `com.supersethealth.superset` v3.0.8 (decrypted IPA). Single arm64 Swift Mach-O,
all logic statically linked. Scores computed **on-device** (API only sync/pull-push +
Oura/Garmin raw ingest — no server compute endpoint).

Source of model below: Swift reflection metadata (`__swift5_types` / `__swift5_fieldmd`),
parsed by `/tmp/swiftmeta.py`. Formula weights pending disassembly (Ghidra).

## Score types
`ScoreType` enum = { strain, recovery, sleep }. `ScoreCalculator` / `SleepCalculator`
enums (no stored fields) = static-method holders → the formula functions.

`DailyScores` = { recoveryScore, sleepScore, strainScore, strainZScore, targetStrainBounds }

---

## 1. Recovery Score
`RecoveryMetrics` = { recoveryScore, metricMeasurements, missingData }
`RecoveryDashboardHeaderData` = { recoveryScore, **hrv**, **rhr**, typicalRecoveryBounds }
`RecoveryNavigationPayload` = { recoveryScore, hrv, rhr, typicalRecoveryMin, typicalRecoveryMax }

Coding keys present → inputs:
- RecoveryHRV + RecoveryHRVBaseline
- RecoveryRHR + RecoveryRHRBaseline
- RecoverySleepScore
- RespiratoryRate

→ Recovery = f(today HRV vs HRV baseline, today RHR vs RHR baseline, sleep score, resp rate).
Whoop-style. **Maps directly to our Whoop data** (RR intervals→HRV, RHR, sleep).

## 2. Strain Score
`StrainZone` = { resting, zone1, zone2, zone3, zone4, zone5 }
`StrainZoneMetric` = { percentage, durationMinutes, strainZone, zoneBpmMin, zoneBpmMax }
`HeartRateZoneSettings` = { zone1..zone5, maxHR, methodPayload }
`HrZoneCalc` = { custom, percentMaxHr, percentHrr, percentLthr, invalid }
`HeartRateZoneMethod` = { maxHR, hrReserve, lactateThreshold, manual }
+ `strainZScore`, `targetStrainBounds`

`SleepNeeded` (drives target strain / recovery loop) = { sleepGoalSeconds,
recentStrainNeedSeconds, sleepDebtSeconds, sleepNeededSeconds, sleepBankMinutes,
sleepEfficiencyAdjustmentSeconds, timeToFallAsleepSeconds }

→ Strain = accumulation over time-in-HR-zone (TRIMP-like), z-scored. Whoop strain analog.

## 3. Sleep Score
`SleepScoreComponent` enum (6 inputs):
- asleepRatio
- heartRateDipPercentage
- remSleepRatio
- deepSleepRatio
- sleepEfficiency
- sleepContinuity

`SleepScoreComponentResult` = { score, percentOfTarget, status }
`SleepContributorStatus` = { excellent, good, fair, poor, noData }

→ Sleep score = weighted combine of 6 components, each scored vs a target → percentOfTarget
→ status. **Maps to our algo12 sleep-phase outputs** (REM/deep ratios, efficiency).

---

---

## Full algorithm inventory (expanded scope — port ALL of it)
From `__swift5_types` (enum = static-method/formula holder, class = stateful service):

### Directly applicable to Whoop data (HR, RR/HRV, sleep, accel, gyro, temp, spo2)
| Type | Kind | What it computes | Whoop inputs available? |
|------|------|------------------|--------------------------|
| `ScoreCalculator` | enum | recovery/strain/sleep daily scores | yes |
| `SleepCalculator` | enum | sleep score + 6 components | yes (algo12 phases) |
| `StrengthWorkoutClassifier` | class | classify strength workout / exercises | partial (accel/gyro) |
| `HKWorkoutCompletionDetector` | class | auto workout-completion detection | partial |
| `TDEECalculator` | class | total daily energy expenditure (kcal) | yes (HR) |
| `TemperatureBaselineDefaultCalculator` | class | skin-temp baseline | yes (skin_temp) |
| `EnergyBankDerivedMetrics` | struct | "energy bank" charge/drain budget | yes |
| activity-classifier (`api/training/activity-classifier`) | — | workout TYPE detection (cardio) | partial — verify on-device vs server |

### Bio-age family (needs blood biomarkers — only partial from Whoop)
`BioAgeCalculator`, `PhenoAgeCalculator`, `BioAgeProjectionCalculator`, `BioBenchmarkCalculator`,
`PhysioHazardRatioCalculator`, `LifestyleHazardRatioCalculator`,
`{Physio,Blood,Lifestyle,Nutrition,Smoking,Alcohol}ConfidenceCalculator`,
`DerivedAgeScore` = { chronologicalAge, bloodEstimate, bioEstimate, ... }

### Workout auto-detection signals seen
- `HKWorkoutCompletionDetector` { detectedWorkouts, endDate }
- `StrengthWorkoutClassifier` { canonicalSeries }
- riv assets: activity-cycling, activity-swimming → activity type set
- `WorkoutData` struct fields (from strings): activityType, strainScore, strainZones,
  cardioFocus, heartRateRecoveryPayload, cardioLoadImpact, distanceMetrics, maxHeartRate

## EXTRACTED FORMULAS (2026-06-17) — see recovery_strain.md / sleep.md + .py ports

### Sleep Score @0x1010d6330 — HIGH confidence, complete
```
sleep = 100 * Σ_i w_i·min(1,(ratio_i/target_i)^exp_i) / Σ_i w_i      clamp [0,100]
```
| component | target | weight | exp |
|---|--:|--:|--:|
| asleepRatio | 1.0 | 0.35 | 3 |
| heartRateDip | T_dip(age) | 0.20 | 2 |
| remSleepRatio | 0.20 | 0.20 | 2 |
| deepSleepRatio | T_deep(age) | 0.10 | 3 |
| sleepEfficiency | 0.97 | 0.075 | 15 |
| sleepContinuity | 1.0 | 0.075 | 10 |
Age targets: <30→dip .15/deep .30; 30s→.14/.29; 40s→.13/.28; 50+→.12/.27. REM target 0.20.
Status cutoffs on (r/t)^exp: >.90 excellent, >.67 good, >.34 fair, else poor.

### Recovery Score @0x1010b5484 — HIGH constants, MED input↔weight mapping
```
sub_metric = clamp((dev*0.5+0.5)*100, floor 0 if dev<-1); dev=(today-base)/scale (RHR inverted)
recovery = 0.40·subA + 0.30·subB + 0.30·subC + (sleepScore-50)·0.20
           + max(atan(resp_dev/10)·30, -30)                          clamp [1,100]
```
Core weights 0.40/0.30/0.30 sum to 1.0 (HRV/RHR/Sleep in some order — which gets 0.40 is MED,
resolve empirically vs ground truth). Resp = bounded ±30 modifier.

### Strain Score @0x1010d8720 — distribution-relative, NO fixed coefficient
Buckets time-in-HR-zone (zoneSettings bpm bounds), /60→minutes, percentages, SUMS per-workout
strainScore (computed upstream), then **z-scores vs rolling baseline** → strainZScore.
⇒ Confirms our own `project_strain_data_limit`: Bevel strain is distribution-relative, not closed-form.
Per-workout strainScore helper (the HR→strain math) still TODO — separate function.

## EXTRACTED FORMULAS (2026-06-17, batch 2) — see tdee.md / temp_baseline.md + .py

### TDEE / calories — TDEEService.swift (FUN_100137438/1001376a8) — HIGH
- BMR = **Mifflin–St Jeor**: `10*kg + 6.25*cm - 5*age + (5 male / -161 female)`
  (FUN_1013adb40, constants inline — confirmed). Output unit = kcal (Measurement<UnitEnergy>).
- Active term = Atwater macros (FUN_1013adff8): grams averaged (gate 0.8) then
  `carbs*4*0.25 + protein*4*0.07 + fat*9*0.03`. Constants @0x10437a7b8 (4,9),
  @0x10437a7c0 (0.07,0.03). Macro index→nutrient order = MED ambiguity.
- TDEE = 3 branches: no-data→**2500.0**; BMR-only→**BMR*1.4**;
  full→`round(BMR + active + (BMR+active)*0.1)` (extra mult 0.1 @0x1042b9460).

### TemperatureBaselineDefaultCalculator (FUN_100fa4454) — HIGH structure
- Class has ONE field (`userAttributesService`), NO temp history → it is a
  **static sex-based default**, NOT a rolling mean.
- Returns Fahrenheit baseline by biological sex: **97.9 / 98.1 °F**
  (table @0x104359130), with **95.7 °F** stale-data fallback when date-diff ≥ 65
  (`cmp,0x41`). Male-vs-female 97.9/98.1 assignment = MED. Deviation = measured − baseline (°F).

## EXTRACTED (2026-06-17) — workout_strain.md/.py + energy_bank.md/.py

### Strain intensity transform @0x1010dfb50 — HIGH (byte-verified)
The `atanf` saturating curve that `calculateDayStrainScore` calls. Constants from disasm:
```
passiveCardioScore = atan(totalSteps / 7000) * 16          # 7000=0x45dac000, 16=0x41800000
workoutUnits       = 16 + 16 + Σ muscularStrainUnits + Σ cardioStrainUnits
workoutCardio      = atan(workoutUnits / 20000) * 66        # 20000=0x469c4000, 66=0x42840000
StrainScore        = passiveCardioScore + workoutCardio     # scale ~0..130, log-saturating
```
Per-workout cardioStrainUnits == the persisted `trimp` Decimal (Core Data migration
`Superset_v5_20231219_AddTrimp`); muscularStrainUnits from strength `effortScore`. The per-workout
HR→TRIMP math is computed at ingest & stored, NOT inline (LOW) — `workout_strain.py` ships a Banister/
Edwards reference for it.

### EnergyBank charge/drain @0x10103c0ec — HIGH (byte-verified)
The brief's 3 funcs (101032160/10102e478/10102e750) are LOGGING STUBS, no math. Real math:
```
delta = energyValue[t] - energyValue[t-1]
delta>0 -> energyCharged += delta ;  delta<0 -> energyDrained += abs(delta)   # NaN 0x7fc00000 = gap
```
(`fsub/fabs/fcmp/fcsel` at 0x10103c8d4). Rising runs → ChargeOverlay, falling runs → ActivityOverlay.
Bank charged by recovery+sleep (`metricHistories`), drained by activity/strain (`activityHistory`),
anchored to `typicalChargeAtTime`. Per-sample energyValue generator coefficients runtime-driven (MED/LOW).

## EXTRACTED (2026-06-17) — nutrition.md / nutrition.py

### Food Quality Score @0x100122168 — HIGH (byte-confirmed)
`qualityScore = clamp(50 + Σ contributorImpact, 1, 100)`. Additive points-around-50, NOT a
convex mean. 10 contributors (enum strings @0x104579f20), per-contributor (weight, ±cap) from
descriptor `FUN_1000d2248` + table @0x1042bd5c0:
- beneficial (+10 cap): nutsSeedsLegumes .10, vegetables .06, fruit .05, wholeGrains .06,
  fishSeafood .03, healthyOilUse .07
- detrimental: redMeat .09(−5), processedMeat .05(−10), excessSugar .10(−10, thresh .05),
  excessSodium .06(−5; grams 1.5/2.3) [case10 alt −10, 0/14g]
weight→impact transform (×100·pct, capped) = MED (inferred from weight≈cap/100).
preFoodQualityScore/postFoodQualityScore = score before/after a logged food (per-food impact).

### Glucose Score @0x1000b6dd0 — metrics HIGH, mapping LOW
3 contributors = Peak / Exposure(AUC) / Delta. AUC summation byte-confirmed (4-sample trapezoid
blocks @0x1000b84c4). Final metric→score vs glucoseBaselines NOT in binary (baseline/config
driven; no constant table). nutrition.py ships a placeholder (lower-is-better mean).

### Overall DayNutritionScore @0x1000b6dd0 — MED
Builds {overallScore, glucoseScore, qualityScore}. Combine = mean(quality, glucose) assumed
(split unresolved); quality-only when no CGM. NutritionScoreCategory{low,fair,optimal} cutoffs
NOT isolated as binary constants (label switches consume an already-computed 0/1/2 enum) —
placeholder <50/50-80/≥80.

## TODO (remaining algorithms)
- [ ] Glucose metric→score mapping + baseline band edges (live in config/baseline data)
- [ ] DayNutrition overall combine split (quality vs glucose) + category cutoffs (empirical)
- [ ] Food-quality weight→impact transform: confirm ×100·deviation reading vs ground truth
- [ ] Per-workout TRIMP HR→cardioStrainUnits exact formula (computed at ingest; not in day-strain fn)
- [ ] BioAge family
- [ ] The REAL (non-Default) measured temperature-baseline provider (rolling mean lives elsewhere)
- [ ] Resolve recovery 0.40-vs-0.30 metric assignment empirically against Whoop ground truth
