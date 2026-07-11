# Temperature Baseline — Bevel (Superset) reverse-engineered

App: `com.supersethealth.superset` v3.0.8, arm64 Swift Mach-O.
Target: `TemperatureBaselineDefaultCalculator` (class
`_TtC8Superset36TemperatureBaselineDefaultCalculator`).

## Key structural finding (HIGH confidence)
The class's Swift field descriptor (`__swift5_fieldmd` @0x104db0210) shows it has
**exactly one stored field: `userAttributesService`** (NumFields=1). It holds **no
skin-temperature history array**. So this is NOT a rolling-mean calculator — it is,
as its name says, a *Default* provider that returns a **static fallback skin-temp
baseline in °F derived from the user's biological sex** (plus a stale-data fallback).

A genuine rolling/measured baseline therefore lives in a different (non-"Default")
provider; the "Default" path is what is used when no measured baseline exists.

## The compute method  `FUN_100fa4454`  (async resume of `FUN_100fa4308`)
Constants were read from the binary; the on-disk table is contiguous `Double`s:

| vaddr        | value (°F) |
|--------------|-----------:|
| 0x104359130  | 97.9 |
| 0x104359138  | 98.1 |
| 0x104359140  | 98.1 |
| 0x104359148  | 97.9 |
| 0x104359150  | 95.7 |  (stale-data fallback)

Decompiled / disassembled selection logic (`0x100fa44ec`–`0x100fa4564`):
```
days = <date-diff from userAttributesService> (FUN_102a5ef54)
valid = days < 65                         # cmp x23,0x41 ; cset lt

sex  = userAttributesService.biologicalSex enum  (byte field, "w19>>8")
flag = secondary byte                            ("x20"/"w19&0xff")

if (sexword & 0xff00) == 0x400:
    baseline = 97.9                       # [0x148]
elif (sex == 3):                          # "unspecified/other" case
    if not(flag != 1 and x20 != 1):
        baseline = 98.1                   # [0x140]
    else:
        baseline = (sex_lowbyte==1) ? 98.1 : 97.9   # [0x130 + (8 or 0)]
else:
    baseline = (sex_lowbyte==1) ? 98.1 : 97.9       # [0x130 + (8 or 0)]

if not valid:                             # no recent data within ~65 (days?)
    baseline = 95.7                       # [0x150]
return baseline                           # Fahrenheit
```
Net behaviour:
- **One biological-sex group → 98.1 °F, the other → 97.9 °F.**
  (Female skin-temp baseline runs slightly warmer; 98.1 is most likely female,
  97.9 male — see ambiguity note.)
- **Unspecified/other sex → 97.9 / 98.1** depending on a secondary flag.
- **Stale data (date-diff ≥ 65) → 95.7 °F** universal fallback.

## How deviation is derived
The calculator only supplies the *baseline*. Deviation is computed downstream
(`BaselineDeviationChart.swift`, and the integration ViewModels) as the simple
difference of the current reading against this baseline, kept in °F:
```
deviation_F = measured_skin_temp_F - baseline_F
```
The Garmin/Oura integration view models store the result as
`temperatureBaselineFahrenheit` (an optional Double) — confirming the unit is °F
and that the value is a single scalar, not a series.

## Confidence
- "Single field, no history → static sex-based default": **HIGH**.
- The five °F constants (97.9 / 98.1 / 95.7): **HIGH** (read from bytes).
- `valid = days < 65` gate semantics (the `0x41` threshold being days, and the
  date source being last-reading-age vs something else): **MED**.
- Exact mapping of enum tag → male vs female (which sex gets 97.9 vs 98.1):
  **MED** — resolve empirically; swap if validation disagrees.
- deviation = measured − baseline: **MED-HIGH** (consistent with the
  `temperatureBaselineFahrenheit` scalar storage and BaselineDeviationChart).
