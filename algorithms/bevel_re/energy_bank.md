# Bevel / Superset — EnergyBank charge / drain reconstruction

Binary: `/home/user/git/whoop/bevel/extracted/Payload/Superset.app/Superset` (arm64, decrypted).
Method: the three functions named in the brief (`0x101032160`, `0x10102e478`, `0x10102e750`,
`EnergyBankModel.swift`) turned out to be **async-continuation logging stubs** — they only build the
`[ENERGY BANK DATA LOADING] …` os_log strings and `_swift_task_switch` between continuations; **no
math**. The real charge/drain math is in a different function found by an ADRP-page scan of the whole
binary against the EnergyBank type-metadata + the `recalculate…EnergyBank…` cstrings, then disassembled
with `r2`. The data model is confirmed from Swift reflection metadata (`__swift5_reflstr`,
`__objc_methname`).

---

## Data model (HIGH — from Swift reflection metadata)

EnergyBank is a **time-series of energy-level samples** that the app decomposes into charge / drain.

Structs / fields seen in `__swift5_reflstr`:
- `EnergyBankInput`, `EnergyBankInputWithStress`, `EnergyBankDerivedMetrics`, `EnergyBankDerivedData`
- per-point: **`energyValue`**, **`energyDelta`**, `energyPercentage`, `energyKCal`, date/`pointInTime`
- aggregates: **`energyCharged`**, **`energyDrained`**, `lastCharge`, `lastChargedValue`,
  `lastChargedTimestamp`, **`typicalChargeAtTime`** (a per-time-of-day "typical" baseline curve)
- chart overlays: `EnergyBankChartChargeOverlay`, `EnergyBankChartActivityOverlay`
  (charge segments vs activity/drain segments)

Compute entry points (cstrings):
- `recalculateCurrentEnergyBank(latest:activityHistory:windowEnd:metricHistories:)` @ `0x1045d4cc0`
- `runCalculateEnergyBankData(activityHistory:endDate:metricHistories:context:trace:)` @ `0x1045d48d0`
- `calculateEnergyBankData` @ `0x1045d8520`

→ EnergyBank **charges** from `metricHistories` (recovery / sleep — energy rises) and is **drained** by
`activityHistory` (workouts/steps/strain — energy falls), evaluated over a rolling window, relative to
the `typicalChargeAtTime` baseline.

---

## Charge / drain decomposition — `0x10103c0ec` (HIGH — byte-verified)

This is the core. It consumes the ordered series of `energyValue` samples and splits the
sample-to-sample change into **charge** (gains) and **drain** (losses), plus the date segments used by
the two chart overlays. Disasm of the inner loop (`r2 -q -c 's 0x10103c0ec; af; pdf'`), at
`0x10103c8d4`:

```
fsub  s0, s13, s14     ; delta = energyValue[t] - energyValue[t-1]
fcmp  s0, 0.0
fabs  s1, s0           ; |delta|
fadd  s1, s11, s1      ; drain_total + |delta|
fcsel s2, s8,  s1, pl  ;  pl => delta >= 0
fcsel s1, s11, s1, pl
fadd  s3, s12, s0      ; charge_running + delta
fcmp  s0, 0.0
fcsel s8,  s2,  s8, le ; (le => delta <= 0)
fcsel s9,  s9,  s3, le ; charge_total
fcsel s11, s1,  s11,le ; drain_total
fcsel s12, s12, s3, le ; charge_running
```

In plain terms, iterating consecutive samples:

```
delta = value[t] - value[t-1]
if delta > 0:   energyCharged += delta          # gains accumulate -> charge
if delta < 0:   energyDrained += abs(delta)     # losses accumulate -> drain (stored positive)
```

The function returns (struct stores at the four field offsets written at `LAB_10103d2c0`):
`(energyCharged = Σ positive deltas, energyDrained = Σ |negative deltas|, chargeSegments[],
drainSegments[])`. The segment arrays carry `(startDate, endDate, value)` runs — the contiguous
rising runs feed `EnergyBankChartChargeOverlay`, the falling runs feed
`EnergyBankChartActivityOverlay`. (NaN sentinel `0x7fc00000` marks gaps in the series; those points are
skipped, not counted as charge or drain.)

**Confidence HIGH**: the `fsub/fabs/fcmp/fcsel` sign-split is unambiguous in the bytes, and the field
names `energyCharged`/`energyDrained`/`energyDelta` confirm the semantics exactly.

---

## What drives the per-sample `energyValue` (MED / partial)

The charge/drain split above operates on an already-computed `energyValue` series. That series is
produced upstream in `runCalculateEnergyBankData` / `calculateEnergyBankData` from
`metricHistories` (recovery & sleep) charging the bank and `activityHistory` (strain/steps) draining
it, anchored to the `typicalChargeAtTime` baseline and `lastChargedValue`/`lastChargedTimestamp`.

I could **not** isolate a single clean closed-form for the per-sample `energyValue` generator: it is
built from `Decimal`/`Date` series across several async continuations (the functions in the
`0x10100xxx–0x10103xxx` module are mostly array/Decimal marshalling + os_log, with no inline
coefficient tables for this step). The model is therefore documented as:

```
energyValue(t) ≈ baseline(typicalChargeAtTime, t)
                 + Σ charge contributions from recovery/sleep up to t
                 − Σ drain contributions from activity/strain up to t
energyValue clamped to a [0 .. capacity] battery range; lastCharge resets the anchor
```

with the exact charge/drain *coefficients* left as **runtime-driven** (recovery score, sleep score,
strain — the same metrics feeding the other scorers), not baked constants. This matches the field set
(`energyValue`, `energyDelta`, `energyCharged`, `energyDrained`, `typicalChargeAtTime`,
`lastChargedValue`).

> Cross-check found while hunting: `FUN_1010c7a60` (which also references the EnergyBank input type)
> loads the constant table `[1.0, 3.0, 3.0, 15.0, 10.0, 0.35, 0.1, 0.075]` + inline `0.2, 0.075`.
> Those are the **SleepCalculator** component weights/exponents already in `sleep.md`
> (asleepRatio w0.35/exp3, deep w0.10/exp3, efficiency w0.075/exp15, continuity w0.075/exp10, …),
> i.e. the **sleep score that charges the bank** — not new EnergyBank constants. Good corroboration of
> the "sleep/recovery charge the bank" direction.

---

## Confidence summary

| Part | Confidence | Evidence |
|---|---|---|
| EnergyBank = time-series of `energyValue` samples, split into charge/drain | **HIGH** | reflstr fields `energyValue/energyDelta/energyCharged/energyDrained`; `0x10103c0ec` math |
| charge = Σ positive deltas, drain = Σ \|negative deltas\| | **HIGH** | `fsub/fabs/fcmp/fcsel` at `0x10103c8d4` (byte-verified) |
| charge/drain segments (dates) → chart overlays; NaN `0x7fc00000` = gap skip | **HIGH** | overlay type names + sentinel handling in `0x10103c0ec` |
| charge source = recovery+sleep, drain source = activity/strain, anchored to `typicalChargeAtTime` | **MED** | function signatures (`metricHistories`/`activityHistory`) + field names; not a single inline formula |
| exact per-sample `energyValue` generator coefficients | **LOW** | runtime-driven (recovery/sleep/strain), no inline constant table for this step |
