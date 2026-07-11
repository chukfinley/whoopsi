# Bevel / Superset — Recovery & Strain Score Reconstruction

Binary: `/home/user/git/whoop/bevel/extracted/Payload/Superset.app/Superset` (arm64, decrypted).
Method: located the real on-device functions by their Swift method-name metadata strings, found the
enclosing functions via ADRP-page xref clustering + prologue scan, and disassembled the float math
with `r2`. Every numeric constant below was decoded from the actual instruction bytes
(`movz/movk → fmov`, or inline `fmov #imm`), not guessed.

---

## ⚠️ Correction to the brief / FINDINGS

The brief pointed at `FUN_1000b6dd0` ("ScoreCalculator.swift, contains *14.0 and *0.3") and a cluster of
callees (`1000d2248`, `100122168`, …) as the recovery/strain math. **Those are the wrong cluster.**

- `1000b6dd0` references the file string at vaddr `0x104579ac0`, which is literally
  **`Superset/GlucoseScoreCalculator.swift`** — it is the *glucose* score calculator. Its body is full
  of `NSUnitMass::grams`, `NSUnitEnergy::kilocalories`, and body-composition lookup tables. The `*14.0`
  and `*0.3` there build kilocalorie `Measurement`s (TDEE / energy-bank), **not** strain.
- `100122168` / `1000d2248` / `100121f60` are the generic Bevel "weighted-score over a Set" template
  used by the body-composition / glucose path. The weight table `@0x1042bd5c0`
  (`[0.05,0.1,0.05,0.09,0.07,0.03,0.06,0.1, …]`) belongs to that path. Their `[-10,-5,1.5,2.3,10,14]`
  constants are body-comp recommendation ranges (grams), not recovery/strain.

The real functions are in a different module (`0x1010a…–0x1010e…`, same module as `SleepCalculator`
`0x1010c2bcc`):

| Score | Function (vaddr) | Identified via metadata string |
|---|---|---|
| **Recovery** | `0x1010b5484` (~32 KB) | `calculateRecoveryMetricsForDay(selectedDay:sleepHistory:metricHistories:baselines:…)` @ `0x1045d6a30`; "Recovery Score for … - Missing Data:" @ `0x1045d6930` |
| **Strain** | `0x1010d8720` (size `0x3ec0`) | `calculateDayStrainScore(workouts:exerciseHeartRateSessions:passiveHeartRateSegments:totalSteps:zoneSettings:isToday:)` @ `0x1045d7480`; "Scores: workoutStrainScore=…, workoutCardio=" @ `0x1045d7421` |

---

## 1. RECOVERY SCORE — `0x1010b5484`

### Inputs (confirmed from FINDINGS metadata + math shape)
- `RecoveryHRV` and `RecoveryHRVBaseline`
- `RecoveryRHR` and `RecoveryRHRBaseline`
- `RecoverySleepScore`
- `RespiratoryRate` (drives the `atan` adjustment term)

### Per-component sub-score (confirmed, HIGH)
Each baseline-driven metric is turned into a 0–100 sub-score by a **clamped linear deviation map**,
not a sigmoid. Disassembled at `0x1010b5cf0…0x1010b5d6c` and `0x1010b6370…0x1010b63f4`:

```
dev   = (today - baseline) / scale          ; "direct"  metric (higher = better, e.g. HRV)
dev   = (baseline - today) / scale          ; "inverted" metric (lower = better, e.g. RHR)
                                            ;  0x1010b63a8: fsub s1, s2(baseline), s1(today)
if scale == 0: dev = 0                       ; fcmp scale,0 ; fcsel
dev   = min(dev, 1.0)                         ; cap at +1   (fcmp 1.0 ; fcsel gt)
sub   = (dev * 0.5 + 0.5) * 100.0            ; map [-1,1] → [0,100]
if (today - baseline)/scale < -1.0: sub = 0  ; hard floor (fcmp -1.0 ; fcsel mi → 0)
```

Constants decoded inline: `0.5` (`fmov s,0.5`), `100.0` (`0x42c80000`), `-1.0`, `1.0`.
The divisor `scale` is loaded from the baseline/metric struct at runtime (one of the values held in
`s9 = 50.0` is used as a scale/center in the orchestration; see below). The literal **50.0**
(`0x42480000`) and **-50.0** (`0xc2480000`) appear as a center constant.

### Final weighted combine (confirmed, HIGH for weights/clamp; MED for input↔weight mapping)
Disassembled at `0x1010b69b8…0x1010b6b14`. Six contributions are summed then clamped to **[1, 100]**:

```
term_center = (s9 - 50.0) * 0.20            ; 0x1010b69bc: +(-50.0); 0x1010b69c8: *0.2 (0x3e4ccccd)
                                            ; conditionally zeroed if a "missing data" flag is set
term_resp   = max( atanf(x / 10.0) * 30.0 , -30.0 )   ; 0x1010b6a3c..a64
                                            ;   x = a stored value (resp-rate adjustment), x≥0 gated
term_a      = sub_a * 0.40                   ; 0x1010b6abc: 0.4 (0x3ecccccd) ; sub_a from [x19,0x78]
term_b      = sub_b * 0.30                   ; 0x1010b6ad0: 0.3 (0x3e99999a) ; sub_b = s13
term_c      = sub_c * 0.30                   ; 0x1010b6ae0: 0.3            ; sub_c = s11 ([x19,0x210])
term_extra  = s2                             ; carried-in term (0 when its source is absent)

score = term_a + term_b + term_c + term_center + term_extra + term_resp
score = max(score, 1.0)                      ; 0x1010b6afc: fcsel ls  → floor 1
score = min(score, 100.0)                    ; 0x1010b6b0c: fcsel gt  → cap 100
return score                                 ; → roundedRecoveryScore
```

**Decoded weights (HIGH confidence — exact bit patterns):**
`0.20` = `0x3e4ccccd`, `0.40` = `0x3ecccccd`, `0.30` = `0x3e99999a` (used twice).
**Floor/cap:** `[1.0, 100.0]` (HIGH).
**Resp/atan adjustment:** `atan(x/10)·30`, floored at −30 (HIGH that it exists; MED which exact input is
`x` — strongly consistent with respiratory-rate deviation).

**Confidence on input↔weight assignment (MED):** the three weighted sub-scores (0.4, 0.3, 0.3) are the
HRV, RHR and Sleep components in some order; the 0.4-weighted one is stored at `[x19,0x78]`. Because the
sub-scores are computed in helper blocks and shuffled through stack slots, I could not pin *which*
metric is 0.4 vs 0.3 with certainty without dynamic tracing. The `(value-50)*0.2` center term and the
`atan/10*30` term are additive adjustments on top of the 0.4/0.3/0.3 weighted core.

> Note the three core weights sum to **1.0** (0.4 + 0.3 + 0.3), which is the expected normalized
> weighting; the 0.2-center and atan terms are bounded nudges. This matches a Whoop-style recovery
> where HRV/RHR/sleep dominate and respiratory rate is a smaller modifier.

---

## 2. STRAIN SCORE — `0x1010d8720`

### Inputs (confirmed from the Swift signature)
`calculateDayStrainScore(workouts:, exerciseHeartRateSessions:, passiveHeartRateSegments:,
totalSteps:, zoneSettings:, isToday:)`
→ Day strain = aggregation over **workout strain scores + passive HR segments**, bucketed into HR zones
defined by `zoneSettings` (`HeartRateZoneSettings` { zone1..zone5, maxHR, methodPayload }).

### What the function actually does (confirmed, HIGH)
1. Iterates HR sessions/segments, accumulates **time-in-zone in seconds** per `StrainZone`
   (resting, zone1..zone5). Per-zone accumulators are `s12, s13, s14, s15, …` (e.g. `0x1010d9950`,
   `0x1010d9ab4`, `0x1010db4ac`).
2. There is an early vectorized **sum-reduction over an array** (`0x1010d8d34…0x1010d8d9c`, lanes of
   `q0/q1` added into `s8`) — summing per-segment contributions (per-workout strain / per-zone totals).
3. Builds the per-zone **`StrainZoneMetric`** values for display:
   - `durationMinutes = seconds / 60.0`  — the only inline float constant in the whole function is
     **60.0** (`0x42700000`), used as both `*60.0` (min→sec, `0x1010da8cc`, `0x1010da90c`) and
     `/60.0` (sec→min, `0x1010dba20`, `0x1010dba50`, `0x1010dbb90`, `0x1010dbbc0`, `0x1010dbbf0`,
     `0x1010dbc20`). The enum tags written alongside (`0x13,0x14,0x15,0x1b,0x1c,0x1d`) are the
     `StrainZoneMetric` field cases.
   - percentage = zone_seconds / total_seconds (the `fdiv` blocks).
4. Emits the `StrainZoneMetric[]` array and the scalar **workoutStrainScore** (logged by the
   "Scores: workoutStrainScore=…, workoutCardio=" debug string at `0x1045d7421`).

### What I could NOT pin down (LOW / not in this function)
- The **scalar strain coefficient** (the analogue of Whoop's per-zone strain weighting / TRIMP
  coefficient) is **not an inline constant** in `calculateDayStrainScore`. The only literal is `60.0`
  (unit conversion). The per-workout `strainScore` values are computed upstream (per-workout, in the
  activity/training service — `WorkoutData.strainScore` exists in metadata) and merely **summed** here.
- **`strainZScore`** and **`targetStrainBounds`** (from `DailyScores`) are produced by a separate
  step (a z-scoring of the day strain against a rolling baseline). I did not locate a function with the
  z-score mean/std constants inline; consistent with them being computed from a runtime history buffer
  (mean/σ of recent day-strains), not fixed coefficients.

### Practical implication
Bevel's strain is **not** a fixed closed-form over zone-minutes with baked-in coefficients the way
recovery is. It is: (per-workout strain, computed elsewhere) **summed** + passive contribution, then
**z-scored** against the user's own recent-strain distribution to yield `strainZScore` and the displayed
strain. The zone-time bucketing (with `zoneSettings` bpm bounds) and the `/60` minute conversion are the
only on-device math fully visible here.

> This aligns with the project's own finding (`project_strain_data_limit`, PySR result
> `log(steps·(√zone13+0.105)) + √zone45`): strain is dominated by zone-time + steps and is
> distribution-relative, which is why a fixed-coefficient reconstruction never matched Whoop well.

---

## Confidence summary

| Part | Confidence | Notes |
|---|---|---|
| Recovery: per-component clamped-linear deviation map `(dev·0.5+0.5)·100`, floor at dev<−1 → 0 | **HIGH** | exact instructions at `0x1010b5cf0`, `0x1010b6370` |
| Recovery: core weights 0.40 / 0.30 / 0.30 | **HIGH** | exact bit patterns `0x3ecccccd`, `0x3e99999a` |
| Recovery: center term `(x−50)·0.20` | **HIGH** | `0xc2480000`, `0x3e4ccccd` |
| Recovery: resp `max(atan(x/10)·30, −30)` adjustment | **HIGH (exists) / MED (which input)** | `0x1010b6a3c…a64` |
| Recovery: final clamp `[1, 100]` | **HIGH** | `0x1010b6afc`, `0x1010b6b0c` |
| Recovery: *which* metric gets 0.4 vs 0.3 | **MED** | needs dynamic trace to disambiguate stack slots |
| Strain: zone-time bucketing + `/60` minutes + percentages | **HIGH** | `60.0` = `0x42700000`, fdiv blocks |
| Strain: scalar strain coefficient / TRIMP weight | **LOW** | not inline; per-workout strain summed from upstream |
| Strain: `strainZScore` = z-score vs rolling baseline | **MED (inferred)** | no inline mean/σ; consistent with runtime history |
