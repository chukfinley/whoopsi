# Stress Monitor — Bevel (Superset) reverse-engineered

App: `com.supersethealth.superset` v3.0.8, arm64 Swift Mach-O.
Target: the on-device **Stress Score** (0–100 value, low/medium/high band, plus
daily Highest / Lowest / Average).

Ghidra project copy used: `/root/bevel/proj_stress` on host `claudecode`.
Binary: `/home/user/git/whoop/bevel/extracted/Payload/Superset.app/Superset`.

---

## 0. Ground truth from in-app strings (HIGH confidence)
> "Stress Score measures your daily physiological response to external factors …
> **Stress Score is derived from your heart rate, HRV, and motion data and is on a
> scale from 0 to 100, with higher scores indicating higher Stress.**"
>
> "… uses **historical baselines** for Stress calculations. Please allow up to
> **30 days** for the app to learn how to calculate your Stress score accurately."

So: inputs = **HR, HRV, motion**; output 0–100; uses **per-user calibration
baselines** (RHR baseline + HRV baseline distribution). Bands are localized as
`LOW_STRESS` / `MEDIUM_STRESS` / `HIGH_STRESS` (+ `UNDEFINED_STRESS`).

Pipeline log strings (from `LiveStressService` / `StressMonitorService`):
`loadBaselineAggregates` → `fetchMetricHistoriesForEnergyBank` →
`filterActiveStressAndClampData` → `getStressMetrics` → `calculateStressHistory`.

---

## 1. Data model (from Swift reflection metadata)

`StressScoreInput` (type descriptor @ `0x104361980` / `0x104c21aa4`), 4 fields:
`averageHR: Float?`, `mostRecentHRV`, `averageHRV: Float?`, `context`.
A parallel coding struct exposes `stressHR` + `stressRHRBaseline` (the RHR baseline).

`StressScore` (`{ score: Float, level: StressScoreLevel }`).

`StressMetrics` (daily, mangled init signature decoded):
`{ highestStress, lowestStress, averageStress, stressScoreTimes, data: [StressDataPoint], calibrationState }`
(scores are `Decimal?`). A sibling header struct carries
`{ highestScore, lowestScore, averageScore, currentHRV, currentAHR, hrvLastUpdatedAt, hrLastUpdatedAt }`.

---

## 2. Per-sample Stress Score formula  (0–100)
**Function `FUN_1010e7120` @ `0x1010e7120`** (LiveStressService per-sample calc; body
`0x1010e7b08`–`0x1010e7e7c`). Confidence **HIGH** on structure & constants;
**MED** on the exact HR-baseline semantics (offset vs scale).

Inputs per sample: HR value, HR baseline (offset + scale, from user RHR baseline),
HRV value, HRV baseline distribution array (sorted `[hrvValue, percentile]`).

### 2a. HR sub-score `hrScore`
```
ratio  = (HR - hrBaselineOffset) / hrBaseline       # both baselines passed in
if ratio < -4.0: hrRaw = 0.0
else:            hrRaw = min(ratio, 3.0) + 4.0       # shift to domain [0, 7]
pct      = clamp((hrRaw / 7.0) * 100.0, 0, 100)
hrScore  = 100.0 - pct                               # higher HR vs baseline → higher stress
```
(`hrBaseline == 0` → fallback path.)

### 2b. HRV sub-score `hrvScore`
Look up the sample's HRV **percentile** within the user's HRV baseline distribution
(binary search, `0x1010e76xx`), then piecewise-linear interpolate against a fixed
curve. **Curve table @ `0x10520e570`** (records: `double key`, `float value`),
resolved from the binary:

| HRV percentile | stress value |
|---:|---:|
| 0.00 | 0   |
| 0.10 | 3   |
| 0.40 | 18  |
| 0.50 | 30  |
| 0.75 | 45  |
| 0.90 | 60  |
| 0.97 | 85  |
| 1.00 | 100 |

Linear between points; clamp below 0.0 → 0, above 1.0 → 100.
(Lower HRV percentile → low stress value; high percentile → high stress value, i.e.
HRV far from baseline distribution maps to higher stress.)

### 2c. Blend + clamp  (line `0x1010e7e40`)
```
score = hrScore * 0.4 + hrvScore * 0.6              # HRV weighted 0.6, HR 0.4
score = max(score, 0.0)
# if HRV missing → score = hrScore alone
```
Motion data is used **upstream** in `filterActiveStressAndClampData` (it filters/clamps
out active-movement windows so exercise HR doesn't inflate resting stress); it is not a
direct term in this blend.

---

## 3. Score → band (low / medium / high)
**Two band representations exist — they are distinct enums.**

### 3a. Primary numeric classifier — `FUN_100120114` @ `0x100120114` (HIGH confidence)
Signature `(double score, byte isUndefined) -> (score, Int32 tag)`. Raw `fcmp/fccmp/cinc`
disasm + a dedicated const table `[0.0, 100.0, 34.0, 67.0]` @ `0x1044cdac0`
(= min, max, low-cutoff, high-cutoff):

```
if isUndefined:        tag = 0xFF   # .undefined
elif score < 34.0:     tag = 0      # LOW
elif score < 67.0:     tag = 1      # MEDIUM
else:                  tag = 2      # HIGH
```
→ **low: [0, 34), medium: [34, 67), high: [67, 100]** (strict `<`, cutoff in upper band).
Sole referencer of the `[0,100,34,67]` table; its caller (`0x101875284`) switches the
tag into three ascending-severity localized description builders, confirming
`0=low, 1=medium, 2=high`.

### 3b. Live-view coarse map (inside `FUN_1010e7120`, MED confidence)
The live per-sample path also emits a coarse 3-way tag using cutoffs **30.0 / 60.0**
(`score≥60→high, ≥30→medium, else low`). This appears to drive the live dial coloring,
distinct from the canonical 34/67 banding. Treat **34/67 (§3a) as the authoritative
band thresholds**; 30/60 is a secondary/live variant — validate empirically.

### 3c. Enum→label getter — `FUN_1032ef2c4` (not a threshold function)
Maps an already-decoded `StressScoreLevel` Codable enum (5 cases:
High/MediumHigh/Medium/LowMedium/Low, **descending** raw values) to the localized
strings `HIGH_STRESS` / `MEDIUM_STRESS` / `LOW_STRESS` / `UNDEFINED_STRESS`. Pure
presentation; contains no numeric cutoffs.

---

## 4. Daily Highest / Lowest / Average
`calculateStressHistory` (`FUN_101228310` @ `0x101228310`) builds the day's per-sample
score series, smooths it with sliding windows (`FUN_1010bc47c`, window sizes
`0x3c`=60 and `0x1e`=30 samples), filters out calibration-invalid / active windows, then
reduces:
- **Highest** = max of the day's per-sample scores
- **Lowest**  = min of the day's per-sample scores
- **Average** = mean of the day's per-sample scores
(stored in `StressMetrics.{highestStress, lowestStress, averageStress}` as `Decimal`).
Confidence **MED-HIGH** (max/min/mean over the smoothed series is consistent with the
struct fields and the `high/medium/low_stress_minutes` minute-bucket counters at
`0x10469bc40/60/80`).

---

## 5. Confidence summary
| Part | Confidence |
|---|---|
| Inputs = HR + HRV + motion, 0–100, calibration baselines | HIGH (in-app text + metadata) |
| Per-sample fn = `FUN_1010e7120` | HIGH |
| HRV interpolation curve (table @ `0x10520e570`) | HIGH (bytes resolved) |
| Blend weights HR 0.4 / HRV 0.6, `100−pct`, `/7*100` | HIGH (inline consts) |
| HR baseline = offset+scale split (RHR-derived) | MED (inferred, not fully traced upstream) |
| Band thresholds 34 / 67 (`FUN_100120114`) | HIGH (dedicated table + disasm) |
| Live coarse map 30 / 60 | MED (separate live path) |
| Highest/Lowest/Average = max/min/mean of day | MED-HIGH |
| Motion = upstream filter, not a blend term | MED |

Ambiguities to validate against ground-truth data: the exact HR-baseline offset/scale
source; whether 34/67 or 30/60 is what the headline band uses; window sizes' meaning
(60/30 samples = minutes?).
