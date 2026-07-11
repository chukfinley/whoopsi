# TDEE / Calories — Bevel (Superset) reverse-engineered

App: `com.supersethealth.superset` v3.0.8, arm64 Swift Mach-O.
Source: `Superset/TDEEService.swift` (class `TDEEService`) + `TDEECalculator`.
All constants below were read from the binary bytes (no guessing).

## Where it lives
- `TDEEService.calculateAndCache()` async machine: continuation halves
  `FUN_100137438` / `FUN_1001376a8` (identical math, two async resume points).
  Strings proving identity: `Superset/TDEEService.swift` @0x10457b290,
  `calculateAndCache()` @0x10457b2b0, `nutrition.tdee_value` @0x10457b2d0.
- BMR helper: `FUN_1013adb40` — **Mifflin–St Jeor**.
- Active/dietary-energy helper: `FUN_1013adff8` (+ mean helper `FUN_1013ade34`,
  per-day aggregation `FUN_1013ad2b8` / `FUN_1013ad4b4`).
- Output is wrapped as `Foundation.Measurement<UnitEnergy>` with
  `NSUnitEnergy.kilocalories` (so the unit is **kcal**).

## Inputs
- Body: weight, height, age (from birthdate vs `Date.now`), biological sex.
- HealthKit dietary macro samples: protein / carbs / fat grams (HKUnit grams),
  aggregated per-day and averaged.
- A mode flag deciding which TDEE path is taken (data availability).

## 1. BMR — Mifflin–St Jeor  (HIGH confidence)
`FUN_1013adb40`, lines computing `dVar7`:
```
weight_kg  = Measurement(body mass).converted(to: .kilograms).value     // dVar16
height_cm  = Measurement(height).converted(to: .centimeters).value      // dVar17
age_years  = (integer years, from Date.now and birthdate)               // lVar12
sex_offset = (sex == female) ? -161.0 : 5.0                             // cVar1 flag
BMR = (weight_kg*10.0 + height_cm*6.25) - age_years*5.0 + sex_offset
```
Resolved constants (all inline IEEE-754 in the function): `10.0`, `6.25`, `5.0`,
`-161.0` (female), `5.0` (male). This is the textbook Mifflin–St Jeor equation.
If weight/height/age are missing the helper returns `(0.0, error=1)`.

Confidence: **HIGH** — constants and operation order read directly; matches the
canonical published formula exactly.

## 2. Active / dietary energy term  (MED confidence on semantics, HIGH on constants)
`FUN_1013adff8` reads three HealthKit quantity arrays (indices 0xc, 0xd, 0xe in
the type array) in **grams** (`HKUnit.gramUnit`), runs each through the mean
helper `FUN_1013ade34` (validity-gated arithmetic mean, gate const 0.8 @0x1042b8c18),
then combines (raw vec math @0x1013ae4a8, constants @0x10437a7b8 / 0x10437a7c0):
```
carbs_mean   -> term0 = (carbs_mean   * 4.0) * 0.25      # Atwater carbs 4 kcal/g
protein_mean -> term1 = (protein_mean * 4.0) * 0.07      # Atwater protein 4 kcal/g
fat_mean     -> term2 = (fat_mean     * 9.0) * 0.03      # Atwater fat 9 kcal/g
active = term0 + term1 + term2
```
Resolved constants: floats `4.0`, `9.0` @0x10437a7b8; `0.25` inline; doubles
`0.07`, `0.03` @0x10437a7c0 (16-byte q-load). The 4/4/9 are the Atwater
kcal/g factors; the 0.25/0.07/0.03 are Bevel's per-macro weighting/scaling.
The three group indices (0xc/0xd/0xe) are carbs/protein/fat in best-guess order —
the exact carbs-vs-protein assignment is the main ambiguity (both use ×4.0, so
swapping them only changes which gets ×0.25 vs ×0.07).

Confidence: constants **HIGH**; macro→index mapping **MED**; whether this term is
"dietary intake" vs "active expenditure" **MED** (it is read from HK grams, so it
is macro-derived energy, fed into the TDEE sum).

## 3. TDEE aggregation  (HIGH confidence)
`FUN_100137438` / `FUN_1001376a8`:
```
if mode == fallback:                 # no usable body data
    TDEE = 2500.0                    # hard default, kcal
else:
    BMR    = mifflin_st_jeor(...)
    active = active_energy(...)      # section 2
    if mode == bmr_only:             # only BMR available
        TDEE = BMR * 1.4             # sedentary activity factor
    else:
        extra = mode_adjust ? (BMR + active) * 0.1 : 0.0   # +10% margin
        TDEE  = BMR + active + extra
    TDEE = round(TDEE)               # frinta (round to nearest integer kcal)
result = Measurement(value: TDEE, unit: .kilocalories)
```
Resolved constants: `2500.0` (fallback), `1.4` (BMR-only activity factor),
`0.1` @0x1042b9460 (the +10% adjustment), `round` via `frinta`.

Confidence: **HIGH** on the three branches and constants. **MED** on the exact
meaning of each mode flag (which HealthKit-availability condition selects
2500 vs BMR×1.4 vs full sum) — the flags are opaque async booleans.

## Ambiguities to validate against ground truth
1. Macro index→nutrient mapping (carbs/protein order within the ×4.0 pair).
2. Which availability condition triggers each of the 3 TDEE branches.
3. Whether `active` is added in the same units (kcal) as BMR — both end up summed
   directly, so they must already be kcal; the 0.25/0.07/0.03 scalers make the
   macro term small relative to BMR, consistent with an "added activity" term.
