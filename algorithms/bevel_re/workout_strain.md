# Bevel / Superset — Strain intensity math (per-workout → day strain)

Binary: `/home/user/git/whoop/bevel/extracted/Payload/Superset.app/Superset` (arm64, decrypted).
Method: located via Swift method-name / debug-format strings, decompiled the callee tree of
`calculateDayStrainScore` @ `0x1010d8720` (recovery_strain.md already covered the bucketing wrapper),
and disassembled the one callee that does the actual intensity math with `r2`. Every constant below
was read from instruction bytes (`movz/movk → fmov`, `fmov #imm`), not guessed.

---

## Where the math lives

The day-strain pipeline is two functions:

| addr | role |
|---|---|
| `0x1010d8720` `calculateDayStrainScore(workouts:exerciseHeartRateSessions:passiveHeartRateSegments:totalSteps:zoneSettings:isToday:)` | buckets HR time-in-zone, sums per-zone seconds, `/60` → minutes, builds `StrainZoneMetric[]`, then **calls the transform below**. (recovery_strain.md) |
| **`0x1010dfb50`** | **the actual strain intensity transform** — the `atanf` saturating curve that turns step-count + summed workout strain-units into the displayed Strain Score. **(this doc)** |

`0x1010dfb50` reconstructs exactly the app's debug log (cstrings at `0x1045d7380…0x1045d7460`):

```
Strain Score Calculation:
  Steps: totalSteps=<S>, passiveCardioScore=<P>
  Workouts: [...]
  Strain Units: exerciseCardio=<C>, workoutCardio=<W>, muscularUnits=<M>
  Scores: workoutStrainScore=<...>
  Strain Score: <STRAIN>
```

---

## The formula (HIGH confidence — every constant verified in disasm)

Raw disasm of `0x1010dfb50` (`r2 -q -c 's 0x1010dfb50; af; pdf'`):

```
0x1010dfbf8  fmov s0, w8        ; w8 = 0x45dac000 = 7000.0
0x1010dfbfc  fdiv s0, s12, s0   ; s12 = totalSteps  →  steps / 7000
0x1010dfc00  bl   atanf         ; atanf(steps/7000)
0x1010dfd10  fmov s0, 16.0      ; 0x41800000
0x1010dfd14  fmul s9, s8, s0    ; passiveCardioScore = atanf(steps/7000) * 16
 ...
 fVar25 = 16.0 + 16.0 + muscularUnits + cardioUnits   ; two 16.0 base credits + summed workout units
0x1010e00a8  movk w8, 0x469c<<16; w8 = 0x469c4000 = 20000.0
0x1010e00b0  fdiv s0, s8, s0    ; fVar25 / 20000
0x1010e00b4  bl   atanf         ; atanf(fVar25/20000)
 ...                            ; * 66.0  (0x42840000)
 STRAIN = passiveCardioScore + atanf(fVar25/20000) * 66.0
```

In closed form:

```
passiveCardioScore = atan( totalSteps / 7000 ) * 16
workoutUnitsTotal  = 16 + 16 + Σ muscularStrainUnits + Σ cardioStrainUnits
workoutCardio      = atan( workoutUnitsTotal / 20000 ) * 66
Strain Score       = passiveCardioScore + workoutCardio
```

`atan` is in **radians** (the binary calls libm `atanf`). Both terms are **logarithmic-saturating**
(atan flattens as the argument grows) — this is literally the app help text:
*"Strain rises logarithmically, not linearly. So the higher your Strain, the harder it is to increase."*

Saturation ceilings (atan→π/2):
- passive max  = (π/2)·16 ≈ **25.1**
- workout max  = (π/2)·66 ≈ **103.7**
- total max    ≈ **128.8**

So Bevel strain is on a **0–~130** scale, dominated by workout cardio.

### Verified float constants
| value | hex (float32) | role |
|---|---|---|
| 7000.0 | `0x45dac000` | step normaliser (passive) |
| 16.0 | `0x41800000` | passive gain **and** the two base workout credits |
| 20000.0 | `0x469c4000` | workout-unit normaliser |
| 66.0 | `0x42840000` | workout gain |
| 60.0 | `0x42700000` | seconds→minutes (in `0x1010d8720`, zone durations) |

---

## What feeds the workout units (the per-workout strain)

The `Σ muscularStrainUnits` and `Σ cardioStrainUnits` summed inside `0x1010dfb50` are **per-workout
fields**, not recomputed here. Confirmed from Swift reflection metadata (`__swift5_reflstr`) and
`__objc_methname`:

- `cardioStrainUnits` (getter/setter present) — the **cardio** strain contribution of a workout.
  Backed by the **`trimp`** field (`WorkoutData.trimp : NSDecimalNumber?`; Core Data migration string
  `Superset_v5_20231219_AddTrimp`). I.e. **cardioStrainUnits ≈ TRIMP** (time-in-HR-zone exertion).
- `muscularStrainUnits` — the **strength/muscular** strain contribution; built from the strength
  workout (`effortScore:` parameter in `StrengthWorkoutSummaryBuilder` /
  `build(hkWorkout:strengthSession:title:zoneSettings:runningHeartRates:)`).

The day function sums these two unit families across all workouts, adds two 16.0 base credits, and
feeds them through the `atan(.../20000)*66` saturator.

### Per-workout TRIMP itself (cardioStrainUnits) — NOT cleanly inline (LOW)
The exact HR→TRIMP math that produces each workout's `trimp`/`cardioStrainUnits` value is **not an
inline closed-form** reachable from `calculateDayStrainScore`. It is computed at workout-ingest time
(HealthKit / Garmin / Oura import path) and **persisted** as the `trimp` Decimal. The strap-side day
function only consumes it. The app description pins the intent: *"based on your time spent in
personalized heart rate zones set from your max heart rate. … The higher and longer your elevated HR,
the more Strain accrues."* — i.e. a **time-in-HR-zone weighted accumulation (TRIMP-like)**, consistent
with `StrainZoneMetric{percentage,durationMinutes,zoneBpmMin,zoneBpmMax}` and
`HeartRateZoneSettings{zone1..zone5,maxHR}`.

`workout_strain.py` therefore provides:
1. `day_strain_score(...)` — the **exact, verified** day-level saturating transform.
2. `trimp_banister(...)` — a **reference** Banister/Edwards TRIMP estimator for the per-workout
   `cardioStrainUnits` from an HR series + zone settings, to be calibrated against the persisted
   `trimp` values when ground truth is available (clearly marked as an *estimate*, not extracted).

---

## Confidence summary

| Part | Confidence | Evidence |
|---|---|---|
| Day strain = `atan(steps/7000)*16 + atan(workoutUnits/20000)*66` | **HIGH** | exact disasm bytes at `0x1010dfbf8…0x1010e00b4`; debug-string labels at `0x1045d7380…7460` |
| Constants 7000 / 16 / 20000 / 66 / 60 | **HIGH** | float32 immediates verified |
| `workoutUnits = 16 + 16 + Σmuscular + Σcardio` | **HIGH** | the two `16.0` fmovs + the two array sum-reductions (`fVar28`,`fVar30`) at `0x1010dfe40…0x1010e0090` |
| `cardioStrainUnits == trimp` (TRIMP-backed) | **MED-HIGH** | reflstr + objc_methname + `AddTrimp` migration; both are per-workout Decimals summed here |
| per-workout TRIMP HR→value formula | **LOW** | computed at ingest, persisted; not inline in the day function. `trimp_banister` is a *reference estimate* only |
