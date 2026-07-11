# Bevel (Superset) — Biological Age algorithms (reverse-engineered)

App `com.supersethealth.superset` v3.0.8, arm64 Swift Mach-O. Module `BevelBioAge`.
All compute is **on-device**. Extracted from Ghidra + raw constant tables in the binary
(`resolve_dat.py`). Functions referenced below are `FUN_<vaddr>`.

The "Biology" feature produces a `DerivedAgeScore`:
```
DerivedAgeScore { weekStart, chronologicalAge, bloodEstimate, bioEstimate,
                  presentBloodBiomarkerCount, calculatedAt }
```
- **bloodEstimate** = PhenoAge (Levine 2018) from a blood panel.
- **bioEstimate** = chronologicalAge adjusted by a product of **hazard ratios** computed
  from physiology (wearable data) + lifestyle (smoking / alcohol / nutrition).
- The UI shows one "Biological Age" number with a **confidence** level
  (`BioAgeScoreConfidence { max, high, medium, low, missingData }`).

---

## 1. PhenoAge / bloodEstimate — `PhenoAgeCalculator`  (CONFIDENCE: VERY HIGH)

Three functions:
- `FUN_103543718` — builds the 9-biomarker coefficient table (one-time, cached in `DAT_105668e88`).
- `FUN_103543bc4` — linear predictor + 10-year mortality CDF.
- `FUN_10354349c` — mortality → PhenoAge conversion.

**This is Levine et al. 2018 ("PhenoAge") VERBATIM** — every coefficient and conversion
constant matches the published paper. Bevel did NOT invent its own coefficients.

### Coefficient table (binary @ vaddr `0x105355e78`, stride 0x20, 9 records)
Each record = `{ enumKey:byte, coeff:double, logFlag:byte }`. A units step (`FUN_10359831c`)
converts each biomarker to canonical units before the coefficient is applied.

| # | biomarker            | coeff      | log? | canonical unit (Levine) |
|---|----------------------|-----------:|------|--------------------------|
| 0 | Albumin              | −0.0336    | no   | g/L     |
| 1 | Creatinine           |  0.0095    | no   | µmol/L  |
| 2 | Glucose              |  0.1953    | no   | mmol/L  |
| 3 | C-reactive protein   |  0.0954    | **ln** | mg/dL (then ln) |
| 4 | Lymphocyte %         | −0.0120    | no   | %       |
| 5 | Mean cell volume MCV |  0.0268    | no   | fL      |
| 6 | RDW                  |  0.3306    | no   | %       |
| 7 | Alkaline phosphatase |  0.0019    | no   | U/L     |
| 8 | White blood cells WBC|  0.0554    | no   | 1000 cells/µL |

### Intercept / conversion constants (binary @ `0x1044fbc98..0x1044fbcc8`)
| vaddr | value | role |
|---|---:|---|
| `0x1044fbcb0` | **−19.9067** | intercept b0 |
| `0x1044fbcb8` | **0.0804**   | age coefficient |
| `0x1044fbcc8` | **0.0076927**| γ (gamma) |
| `0x1044fbcc0` | **−1.51714167042929** | = −(e^(γ·120)−1) |
| `0x1044fbc98` | **−0.00553** | conversion: ln(−0.00553·ln(1−M)) |
| `0x1044fbca0` | **0.090165** | conversion divisor |
| `0x1044fbca8` | **141.50225**| conversion offset |

### Formula
```
xb = −19.9067 + Σ_i coeff_i · (logFlag_i ? ln(x_i) : x_i) + 0.0804 · age
M  = 1 − exp( −exp(xb) · (e^(γ·120) − 1) / γ )            # 10-yr mortality, γ=0.0076927
PhenoAge = ln( −0.00553 · ln(1 − M) ) / 0.090165 + 141.50225
```
`bloodEstimate = PhenoAge`. (Sanity check: a healthy 50-yo ≈ 40.5 yr.)

**Blood confidence gate** (`BloodConfidenceCalculator`, in `FUN_10034649c`):
the blood estimate is only used when the present-biomarker fraction ≥ **0.95**
(`if (frac < 0.95) weight = 0`). With fewer biomarkers blood drops out and bioEstimate
falls back to the physio-only path.

---

## 2. bioEstimate — physio + lifestyle hazard ratios  (CONFIDENCE: HIGH on structure, MEDIUM on exact aggregation)

`PhysioHazardRatioCalculator` computes one **hazard ratio (HR)** per input, then the
`BioAgeCalculator` async loop (`FUN_1003485a4`) accumulates them and converts to a
years-offset from chronological age. Each per-input HR has the form:

```
HR_i = clamp( exp( beta_i · (value_i − reference_i) ) , lo_i , hi_i )
```
i.e. an exponential dose-response with input-specific slope, reference midpoint and
clamp bounds. The clamp bounds appear in debug strings as `"[<input>] RH calc … (bounds lo-hi)"`.

### Input dispatch table — `FUN_10354a534` (enum index 0..8)
| idx | input (label string) | HR fn | shape | beta | reference | clamp [lo,hi] |
|----:|----------------------|-------|-------|-----:|----------:|---------------|
| 0 | sleep duration   | `FUN_103548cec` | U-shape `(x−9)(x−7.5)·0.05` | 0.05 | opt 7.5–9 h | [0.9802, 1.24608] |
| 1 | VO2max           | `FUN_103548890` | `(70 − x)·0.007`            | 0.007 | 70 ml/kg/min | [0.74082, 1.16183] |
| 2 | steps            | `FUN_103549214` | piecewise, thresholds 8000/10000 steps | — | 8000–10000 | — |
| 3 | (steps/activity, ratio) | `FUN_103549e5c` | `exp(−x/scale)` ref 0.75, scale 246 | — | 0.75 | [0.74082, 1.10517] |
| 4 | resting HR       | `FUN_10354a1c8` | ref `0.95123`, slope `0.08041`, mid 20 | 0.08041 | — | [0.95123, 1.03045] |
| 5 | lean body mass   | `FUN_1035496c8` | `exp(−x/scale)` 0.827 / 0.3348 / 15.14 | — | — | [0.84366, 1.10517] |
| 6 | HR-zone time (zone2to3 / zone4to5) | `FUN_103548474` | `(x−ref)·0.012` | 0.012 | — | [0.63763, 1.2214] |
| 7 | (zone / cardio)  | `FUN_103549a34` | `(ref − x)·0.038` | 0.038 | — | [0.60653, 1.28403] |
| 8 | body-comp × age  | `FUN_103547f1c` | `((x_age−35)·0.005)` + `(quad·0.12 + 1)` | 0.005 / 0.12 | 35 yr | — |

Resolved hazard constants (binary):
```
beta_sleep   0x1042b86b0 = 0.05      VO2max beta 0x1044e8350 = 0.007
beta_zone    0x1044fbd30 = 0.012     beta_z7     0x1044fbd98 = 0.038
rhr_slope    0x1044fbdd0 = 0.08041   age_beta    0x1044fbd18 = 0.005
quad_coef    0x1042cc6a0 = 0.12      steps_ref   = 8000/10000
clamp pairs  0x1044fbd38/40, d48/50, d60/68, d88/90, da0/a8, db0, d20  (see table)
```

### Aggregation (`FUN_1003485a4`, `BioAgeCalculator`)
For each input present, the loop:
1. computes `HR_i` via the dispatcher,
2. if data present, takes `ln(HR_i)` and scales (`× 10.0`) — i.e. works in
   **log-hazard (years) space**,
3. weights by a confidence factor `w = min(presentCount / 20, 1.0)` (line `dVar25 = count/20`),
4. the combined log-hazard is added to chronologicalAge to give **bioEstimate**.

The lifestyle/smoking/alcohol/nutrition branch (`FUN_103545a68`) multiplies its own HRs
(zone HRs `(HR+1)·…`) and **clamps the lifestyle HR product to [1.0, 1.65]** before it is
folded in. Smoking/alcohol can only *raise* biological age (HR ≥ 1).

> NOTE: the year-conversion (steps 2–3 above) is reconstructed from the `_log`/`×10`/
> `min(count/20,1)` sequence in the async state machine; the exact final
> `bioEstimate = chronoAge + f(Σ ln HR)` scaling is the **one part with residual ambiguity**
> (async control-flow obscures the final accumulate). Treat the physio→years mapping in
> `bioage.py` as approximate; PhenoAge/bloodEstimate is exact.

---

## 3. Final biological age + confidence

- If blood biomarker fraction ≥ 0.95 → `biologicalAge` blends **bloodEstimate (PhenoAge)**
  and **bioEstimate (physio)**; otherwise physio-only.
- `BioAgeScoreConfidence { max, high, medium, low, missingData }` is driven by:
  - `PhysioConfidenceCalculator`: `min(presentPhysioInputs / 20, 1)` style coverage,
  - `BloodConfidenceCalculator`: biomarker fraction vs 0.95 threshold,
  - `Lifestyle/Smoking/Alcohol/NutritionConfidenceCalculator`: whether those logs exist.
  More present inputs (and a full blood panel) → higher confidence tier. `missingData`
  when essential wearable vitals (RHR/HRV/VO2max) are absent.
- `BioAgeProjectionCalculator` extrapolates the 20-year age trajectory shown in the UI
  (same HR machinery applied to projected inputs); not fully reversed.

---

## 4. What Whoop data CAN / CANNOT supply

| Bevel input | Whoop can supply? |
|---|---|
| **PhenoAge blood panel** (albumin, creatinine, glucose, CRP, lymph%, MCV, RDW, ALP, WBC) | **NO** — needs lab bloodwork. Whoop has none of these. bloodEstimate is unavailable from Whoop alone. |
| resting HR | YES (RHR from sensor) |
| VO2max | PARTIAL (estimable from HR/workout; Whoop reports it) |
| sleep duration | YES (algo12 sleep stages) |
| steps / activity | PARTIAL (accel; Whoop is not step-first) |
| HR-zone time (zone2to3, zone4to5) | YES (HR-zone integrals) |
| lean body mass / body-comp | NO (needs body-composition input) |
| smoking / alcohol / nutrition | NO (manual lifestyle logs) |

**Conclusion:** Whoop can drive the *physio* bioEstimate path (RHR, VO2max, sleep, HR-zone
time) but **cannot produce the bloodEstimate/PhenoAge** without lab tests, and is missing
body-comp + lifestyle inputs. So a Whoop-only port gives a physio-only biological age at
reduced confidence (no blood, no lifestyle).

---

## Constants appendix (all resolved from the binary, not guessed)
PhenoAge coeffs/intercept/conversion: section 1 tables.
Hazard betas & clamps: section 2 table. Lifestyle HR clamp [1.0, 1.65].
Blood confidence threshold 0.95. Physio confidence denominator 20.
