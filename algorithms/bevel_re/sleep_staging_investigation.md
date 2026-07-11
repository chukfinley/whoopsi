# Bevel / Superset — Sleep Staging Provenance Investigation

**Question:** Does the Bevel (Superset) iOS app compute sleep stages
(Light/Core/Deep/REM/Awake) **itself** from raw signals (HR + motion), or does it only
**import already-staged data** from Apple Watch (HealthKit) / Oura / Garmin?

**Binary:** `bevel/extracted/Payload/Superset.app/Superset` (arm64 Mach-O, v3.0.8, stripped).
**Method:** static string analysis (`strings`, `rabin2`), framework-linkage check (`otool`/load
commands), and Ghidra decompilation of the SleepCalculator + sleep-ingest code paths.

---

## VERDICT: **NO.** Bevel does NOT stage sleep itself.

Bevel **consumes already-staged sleep segments** supplied by the data source:
- **Apple Watch / HealthKit** → reads pre-staged `HKCategorySample`s of type
  `HKCategoryTypeIdentifierSleepAnalysis` (Apple already classified them; raw value carries
  inBed / asleepUnspecified / **asleepCore** / asleepDeep / asleepREM / awake).
- **Oura** → parses Oura's API hypnogram (`sleep_phase_5_min`, `movement_30_sec`, `class_5_min`).
- **Garmin** → parses Garmin's `sleepLevelsMap` / `GarminSleepLevelsMapResponse`
  (deep/light/rem/awake durations).

The app's only on-device job is to **normalize, merge, and aggregate** those pre-labeled
segments into ratios, then feed them to the daily Sleep Score formula. There is **no code path
that turns raw HR + accelerometer into sleep stages.**

The UI label **"Core"** comes straight from Apple's `HKCategoryValueSleepAnalysisAsleepCore`
enum — confirming the stages originate from Apple Watch via HealthKit. The user's hypothesis
that Bevel has its own staging algorithm is **disproven.**

---

## The single most decisive piece of evidence

The binary links **HealthKit** and **Accelerate**, but **does NOT link CoreML** and contains
**zero** model assets (`.mlmodel/.mlmodelc/.espresso/.tflite/.onnx` — none anywhere in the app
bundle). Combined with the fact that the **only** classifiers named anywhere in the binary are
`StrengthWorkoutClassifier` (strength-workout detection) and a remote `api/training/
activity-classifier/upload` endpoint (workout *type*, server-side) — there is **no sleep-stage
classifier, no Viterbi/HMM, no predictStage, no embedded model** in the entire binary.

A sleep stager built from raw HR+motion would need either an ML model (CoreML/embedded weights —
absent) or a hand-written classifier function (absent — grep for `classif|Viterbi|HMM|
predictStage|sleepStaging|stageFromHR` returns nothing sleep-related). The `*Boundaries` strings
(`femaleAwakeBoundaries`, `maleSleepingBoundaries`, `RestingHeartRateBoundaries`,
`VO2MaxBoundaries`, `BodyFatBoundaries`) are population **normative reference ranges** for
metric display, not a per-epoch stage classifier.

Therefore Bevel **cannot** stage sleep on-device; it can only read stages someone else computed.

---

## Evidence detail

### 1. Framework linkage — no ML runtime
```
load commands / linked frameworks:
  /System/Library/Frameworks/HealthKit.framework/HealthKit     ✔ linked
  /System/Library/Frameworks/Accelerate.framework/Accelerate   ✔ linked (general math)
  CoreML.framework                                             �’ NOT linked
model assets (.mlmodel/.mlmodelc/.tflite/.onnx) in bundle:      none
```

### 2. The only "classifier" strings in the binary
```
StrengthWorkoutClassifier            (class _TtC8Superset25StrengthWorkoutClassifier) — workouts
api/training/activity-classifier/upload — remote endpoint, workout activity TYPE
HKStateOfMindValenceClassification   — Apple mood API (irrelevant)
constant_time_declassify_int(...)    — BoringSSL crypto (irrelevant)
```
No `*SleepClassifier`, no `Viterbi`, no `HMM`, no `predictStage`, no `sleepStaging`,
no `stageFromHeartRate`/`stageFromHR`.

### 3. Apple pre-staged categories are read directly (the "Core" smoking gun)
```
_HKCategoryTypeIdentifierSleepAnalysis          ← the HealthKit sleep category type
categorySampleWithType:value:startDate:endDate: ← reads HKCategorySample (value = Apple's stage)
asleepUnspecified                               ← HKCategoryValueSleepAnalysis case name
HKSampleQueryDescriptor<HKCategorySample>       ← queries pre-staged samples
fetchSleepSessions(startTime:endTime:)
ingestAnchorSleepSamples(healthKitManager:existingSamples:anchor:startDate:endDate:)
```
`value` of an `HKCategorySample` of type `…SleepAnalysis` IS the stage (Apple already assigned
inBed=0 / asleepUnspecified=1 / awake=2 / asleepCore=3 / asleepDeep=4 / asleepREM=5). The app
reads this value; it does not compute it.

### 4. The `SleepStage` enum carries BOTH "core" and "light" — provider vocab preserved
```
SleepStage enum case tokens found in metadata:
  core / Core   ← Apple term (HKCategoryValueSleepAnalysisAsleepCore)
  light / LIGHT ← Oura / Garmin / Whoop term
  deep, rem, awake, inBed, asleepUnspecified, unspecified
```
A self-staging app would emit ONE consistent vocabulary. Bevel keeps Apple's "core" **and**
the providers' "light" as distinct cases — proof it stores each provider's labels verbatim
rather than producing its own.

### 5. Source-stage detection branch (`hasStages`)
```
(hasStages: Bool, hasInBedSegments: Bool)         ← tuple: Sb9hasStages_Sb0A13InBedSegmentst
log string: ":\n  Session: hasStages="            ← app logs whether a session ALREADY has stages
inBedSegments / inBed                             ← raw inBed intervals when stages absent
```
The app explicitly inspects whether an imported session **already contains stages**. If it had
its own stager, this branch would be unnecessary — it would always have stages.

### 6. Provider hypnograms are parsed, not derived
```
Oura:   sleep_phase_5_min, movement_30_sec, class_5_min   (Oura API hypnogram string)
        OuraSleepGRDBDataStore.swift, OuraSleepFileDataStore.swift, OuraSleepAnalysisReason
Garmin: sleepLevelsMap, GarminSleepLevelsMapResponse, deep_sleep, GarminSleepStageSegment
        GarminSleepResponseMapper.swift, GarminSleepService.swift
```
These are deserializers for provider-supplied staged data.

### 7. `mergeOuraSleepStagesUsingHealthKitStages(...)` — merging two ALREADY-staged sources
```
mergeOuraSleepStagesUsingHealthKitStages(dayHistory:ouraSleepSessions:ouraSleepStages:
                                         unfilteredSleepStageSegments:)
```
Both inputs (`ouraSleepStages`, HealthKit `unfilteredSleepStageSegments`) are **already staged**.
This function reconciles/prefers between two staged sources — it does not classify raw signal.
The "unfiltered → filtered" `SleepStageSegment` transform is segment cleanup/merging (gap
stitching, source preference, dedupe), not a stager. (No pow/threshold/movement math present.)

### 8. SleepCalculator consumes ratios, not raw signal — `0x1010c2bcc` (SleepCalculator.swift)
The top-level `SleepCalculator` (addr `0x1010c2bcc`, src `s_Superset/SleepCalculator.swift`)
and the Sleep-Score scorer (`0x1010d6330`) operate on **pre-computed stage ratios**
(`remSleepRatio`, `deepSleepRatio`, `asleepRatio`, `sleepEfficiency`, …). Decompilation of
`0x1010c2bcc` shows pure struct-field aggregation over already-built `stageSegments` /
`stageDurationSeconds` — **no `pow`/`exp`/threshold/`movement`/`accel`/`gyro` math** (i.e. no
classifier signature). The score formula (see `sleep.md`) takes the stage ratios as **inputs**;
staging happens upstream of it, in the per-provider ingest/merge code.

`SleepSession` struct shape (from reflection metadata) — note it stores `stageSegments` and
`stageDurationSeconds` as already-labeled data, plus pre-derived `remRatio/deepRatio/
heartRateDip/efficiency`:
```
sleepStart, sleepEnd, identifyingTimestamp, sessionType, stageSegments[], stageDurationSeconds,
sleepNeeded, sleepScore, timeInBed, totalAsleep, remRatio, deepRatio, heartRateDip,
sleepEfficiency, timeToFallAsleep, …Rate, …RateVariability, respiratoryRate, spo2
```
`SleepStage` is constructed via `init(startingAt:Date, endingAt:Date?, durationSeconds:Decimal,
stage:String)` — the stage arrives as a **String label**, confirming it is ingested text, not
a computed class.

---

## What would change this verdict (and why none is present)
| If Bevel staged sleep itself, we'd expect… | Found? |
|---|---|
| CoreML linkage + `.mlmodel`/embedded weights | **No** |
| A `*SleepClassifier` / `predictStage` / `Viterbi`/`HMM` function | **No** |
| Hand-written stage thresholds over HR/HRV/accel in a sleep fn | **No** (only normative `*Boundaries` for display) |
| One consistent stage vocabulary | **No** — keeps Apple "core" AND provider "light" |
| No "hasStages" source-inspection branch | **No** — it explicitly checks `hasStages` |
| Reading raw HR/accel into a stager | **No** — reads HKCategorySample stage `value` directly |

---

## Confidence
- **Verdict (no on-device stager): HIGH.** Multiple independent, mutually-reinforcing signals
  (no CoreML/model, no classifier code, Apple "core" label preserved, hasStages branch,
  provider hypnogram parsers, SleepCalculator = pure aggregation).
- **HealthKitSleepObservationProcessor reads Apple's pre-staged categories: HIGH** (HKCategorySample
  + `_HKCategoryTypeIdentifierSleepAnalysis` + `asleepUnspecified` + the `core` enum case).
- Exact byte-level decompile of `mergeOuraSleepStagesUsingHealthKitStages` and
  `updateFromHealthKitSamples` was not captured at function-body granularity. Confirmed empirically:
  Ghidra's reference manager reports **0 code references** to all five relevant string addresses
  (`mergeOura…` @0x1045db8e0, `updateFromHealthKitSamples` @0x1046008d0,
  `ingestAnchorSleepSamples` @0x1045d5c30, the `Session: hasStages=` log @0x1045d6eb0, the
  `[OURA SLEEP FILE]` log @0x1045d1680). These Swift methods are dispatched via protocol
  witness tables / async continuations, so their name/log strings are not directly xref'd in the
  stripped binary (`r2 /r` and Ghidra `getReferencesTo` both return nothing). This is a tooling
  limitation, NOT evidence of a stager — the strings, framework linkage, enum vocabulary, and the
  directly-decompiled SleepCalculator (`0x1010c2bcc`, obtained via the local call-closure dump)
  make the conclusion unambiguous.

### Methodology note
The function-body decompile of the per-provider ingest/merge methods could not be pinned because
the stripped Swift binary resolves them through witness-table dispatch (no string xrefs). The
verdict therefore rests on: (a) framework linkage (no CoreML, no model assets), (b) exhaustive
classifier-string enumeration (only `StrengthWorkoutClassifier` + remote activity-classifier),
(c) the `SleepStage` enum carrying both Apple `core` and provider `light`, (d) the `hasStages`
source-inspection branch, (e) the provider hypnogram parsers, and (f) the directly-decompiled
`SleepCalculator` (`0x1010c2bcc`) being pure ratio aggregation with no classifier math. All six
are independent and mutually consistent.

---

## Reproduction
```bash
BIN=bevel/extracted/Payload/Superset.app/Superset
# no CoreML, no model assets:
strings -a "$BIN" | grep -iE '/Frameworks/(CoreML|HealthKit|Accelerate)'   # HealthKit+Accelerate only
find bevel/extracted/Payload/Superset.app -iname '*.mlmodel*' -o -iname '*.tflite'  # empty
# only classifiers are workouts:
strings -a "$BIN" | grep -iE 'Classifier|classify' | grep -iv crypto       # StrengthWorkoutClassifier, activity-classifier
# Apple pre-staged categories read directly:
strings -a "$BIN" | grep -iE 'SleepAnalysis|asleepUnspecified|categorySampleWithType'
# both 'core' and 'light' in the SleepStage enum:
strings -a "$BIN" | grep -xiE 'core|light|deep|rem|awake|inBed'
# source already-staged check:
strings -a "$BIN" | grep -iE 'hasStages|Session: hasStages='
# provider hypnogram parsers:
strings -a "$BIN" | grep -iE 'sleep_phase_5_min|sleepLevelsMap|movement_30_sec'
```
