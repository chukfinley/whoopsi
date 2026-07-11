# Sleep Cycle — Sleep-Stage / Curve / Quality / Smart-Alarm Algorithm

Decompiled (unobfuscated) Northcube "Sleep Cycle" Android app.
Source root: `/tmp/apk_re/sleepcycle/src/sources/com/northcube/sleepcycle/`

> TL;DR — Two parallel signal paths feed everything: **accelerometer movement**
> (`MovementDetector`) and **microphone** (the native sound SDK in
> `com.sleepcycle.sdk`, which produces both motion-from-sound and the
> WAKE/REM/LIGHT/DEEP stage intervals). The classic Sleep Cycle "wave" and the
> smart-alarm both run on a single scalar **`MovementSleepEvent` stream**
> (movements/hour). The 4-stage hypnogram is produced inside the native sound
> SDK (heavy ML — analyzed separately); the Java/Kotlin we see only
> **post-processes** those stage intervals into the visual curve, and computes
> the % **sleep-quality score** purely from movements-per-hour.

---

## 1. Sensor inputs and how they are combined

There are **two independent movement sources**, both emitting `MovementSleepEvent(time, value, …)`:

### A) Accelerometer → `logic/detector/MovementDetector.java`
- Buffers raw `Point3F` accel samples in a 400-sample ring (`f54436k = new Point3F[400]`), and every **400 samples** (`if (this.f54435j < 400) return false;`, method `e()`) computes the mean vector and the deviation of the current mean from the previous block's mean (`Point3F.e(diff)` magnitude → `f54437l`).
- A movement is flagged when that deviation magnitude exceeds a **rolling-average dynamic limit** `c()`:
  - `d(d8) = Math.exp((d8 - 0.327)/0.043) * (d8 < 0.04 ? 2.1 : 1.0)` — exponential mapping of the base dLimit to a per-block threshold.
  - Base dLimit `f54430e` (`j()`): seeded per device (`GT-I9505`=0.01, `GT-I9305`=0.015, `Galaxy Nexus`=0.045, default **0.0396**), then ×1.8 safety margin if a stored value exists, else ×1.8 not applied. (`this.f54430e = d9 == 0 || d9 == 1000 ? d8 : d9 * 1.8`).
- Self-calibration state machine `h()` (`CalibrationPhase` NOT_ACTIVE→INITIAL_WAIT→IN_CALIBRATION→WAITING): after a **660 s** initial wait it tracks the max per-minute movement value over rolling **60 s** windows and lowers dLimit to the lowest peak found.
- Each detected event is filtered through `EventFilter(60.0)` (60 s) and written to the `SleepSession` (`f54445t.g(a8)`).

### B) Microphone → native sound SDK (`com.sleepcycle.sdk`) → `SleepAnalysisMaster.G()`
- The sound pipeline (Auroracle / FFT models in `soundanalysis/ml/`) emits `Prediction`s. Movement-class predictions (`PredictionClass.f59324i`) are converted to movement events in `SleepAnalysisMaster.java:267`:
  ```java
  new MovementSleepEvent(new Time(prediction.getUtcMillisStart(), MILLISECONDS),
                         prediction.getConfidence() * (prediction.c() / 1000.0f), true)
  ```
  i.e. **movement strength = confidence × (duration_ms / 1000)**. These also go into the session via `u(event)` and `serviceRequestListener.b(...)`.
- Other sound predictions become typed `SleepEvent`s (coughing `N1`, snore `H1/I1`, sound volume median/max dB `W1/U1`, etc.) — these are **NOT** used by the movement curve or quality; they are separate journal metrics.

**Combination:** Both A and B drop into the *same* `MovementSleepEvent` stream. Whether the accelerometer or the mic is the source depends on `MotionDetectionMode` (`f50983a` = AURORA/sound-this-device vs `f50984b` = accelerometer/other-device) — see `SleepQualityComputation.l()`. The classic curve, the smart alarm, and the sleep-quality % all consume this unified movement stream. The 4-class hypnogram is an *additional* product of the sound SDK only.

`WatchOrientationAnalyzer.java` and `SessionBreathingRate.java` do **not** feed the stage curve — orientation is only for snore-alert (computes tilt angle via `acos(dot(n1,n2))·180/π`); breathing rate is a standalone journal metric.

---

## 2. The classic "movement wave" + sleep-quality score

### Movements-per-hour (the core scalar)
`logic/SleepSessionOperations.java`

- `e(session, filter)` (lines 58–79): counts `MovementSleepEvent`s that pass the `MovementFilter` over the analysis window, divides by window hours.
  - Window = from `start+7200s` (skip first 2 h) to end; if that is <10800 s it is widened to `end-10800s`; clamped to session start. Returns **9.5** if window <1 h (a default mph).
- `d(session)` = `e(session, f54317b)` (default filter) = **movements per hour (mph)**.
- `i(session)` (lines 118–143): alternate mph used elsewhere — excludes first/last **45 min** (`toSeconds(45)`), and multiplies by **100** unless `MotionDetectionMode.f50983a`.

### `MovementFilter` (`logic/MovementFilter.java`)
Two thresholds `f54185a` (dLimit) and `f54186b` (raLimit, rolling-avg limit). Constructor `MovementFilter(d8)`: if `d8<1` → dLimit 0, raLimit=d8; else dLimit=d8−1, raLimit=1. `c(event)` accepts/rejects: delayed events compared to raLimit, normal events to dLimit. Used to suppress small movements.

### Sleep-quality % — `logic/analysis/SleepQualityComputation.java` + `SleepSessionOperations.f()`
Quality is a **statistical normalization of mph vs the user's own history**, NOT derived from the stages.

Core formula `SleepSessionOperations.f(timeInBedSeconds j8, minStd f8, maxStd f9, sessionMph f10)` (lines 81–85):
```java
d8  = (f9 - f8) / 2.0;                       // half the std band
min = Math.min(540, j8/60) / 700.0;          // duration term, cap 540 min, /700
sqBase = ((0.5 - ( (f10>0 && d8>0) ? ((f10 - (f9+f8)/2)*0.34)/d8 : 0 )) * 0.5) + 0.45;
return clamp01(min) * 0.0
     + clamp01( min * (clamp01(sqBase) + 0.5) ) * 1.0;
```
So lower mph relative to the personal mean (`(f9+f8)/2`) → higher quality; longer time-in-bed (saturating at 540 min, scaled by /700 ≈ 0.77 max) raises it. `0.34` and `0.45`/`0.5` are the magic shaping constants.

Per-device-config mean/std come from a **Welford running variance** (`WelfordsVariance`) keyed by a device/audio-source/model string (`l()`), stored as JSON in Settings:
- `SleepQualityComputation.h(session)` (lines 398–421): `minStd = mean − 1.2·std`, `maxStd = mean + 1.2·std` (the `1.2` band), then `q() = SleepSessionOperations.f(...)`.
- **Blending** (`g()`, lines 171–208): if the user has `<10` sessions for that key (`blendSessionCount=10`) and `≥5` other-key sessions, blend the new sq with the historical average sq of nights with similar time-in-bed (±30 min, last 50 filtered sessions): `sq·(count/10) + histSq·(1 − count/10)`, clamped [0,1].
- Filtering (`j()`): only sessions with `sleepQuality≠0` and `timeInBed>15 min` count. History caps: 50 (blend), 100 (`sqSessions`).
- `1.2·std` band also recomputed in legacy `SleepSessionOperations.g()` (line 99: `sqrt(var)*1.2f`).

---

## 3. The 4-stage hypnogram (WAKE/REM/LIGHT/DEEP)

### Stage source = native sound SDK (NOT in this Java code)
`SleepStage` enum (`soundanalysis/sleepstaging/SleepStaging.java:119-135`): **WAKE(0), REM(1), LIGHT(2), DEEP(3), UNSPECIFIED(4)**.
The actual classification comes from `com.sleepcycle.sdk.SleepStageInterval` via `SoundAnalysisSdk.getSleepStageIntervals()` / `getRealTimeSleepStageIntervals()` (see `SoundAnalysisSdk.java:772/775`), converted by `SoundAnalysisSdkKt.b()` (start/end seconds×1000 → ms `StageInterval`). **This is the heavy sound ML being analyzed separately.** Algorithm version is tracked as `sleepStagingAlgorithmVersion` and `audioModelId`.

### Curve construction (on-device, post-processing) — `SleepStaging.g(...)`
Called from `JournalEntryFragment$updateSleepStagingGraph$2.java:131` with defaults **`medianFilter=5`, `maxMovement=0.7f`, `isFullStaging=true`**.

Pipeline (`SleepStaging.java:498-549`):
1. **30 s raster**: `timestamps[i] = sessionStart + i*30000` (epoch = **30 000 ms**), count `a8 = ceil((end−start)/30000)`.
2. **Stage vector** `e()` (lines 342-407): for each 30 s timestamp, for each of WAKE/REM/LIGHT/DEEP, sum interval-overlap (`j()` = overlap length) within a window of **±`medianFilter·30000` ms** (= ±150 s with mf=5). Argmax over the 4 stages → index, encoded as **`value = 3 − stageIndex`** so DEEP→0(bottom), LIGHT→1, REM→2, WAKE→3(top). (Note: REM is plotted *above* LIGHT here, between LIGHT and WAKE.)
3. **Movement bins** `d()` (lines 317-340): for each 30 s bin, sum movement `value`s in the preceding `raster`(30000) ms, divide by raster.
4. Per-epoch base curve `fArr[i] = e8[i]` (if `!isFullStaging` and value==1/REM → 0.5).
5. **"Happy ending" clamp** (lines 514-523): force the **last 6 epochs (3 min)** to ≥3.0 (WAKE) — guarantees the graph ends at "awake" at wake-up; records the first such index `num` to truncate stage intervals (`c()`, lines 284-315 — appends a final WAKE interval from that point to end).
6. **Gaussian smoothing of the stage curve** `a(fArr, kernelSize=21, sigma=5.0, pad=3.0/3.0)` → 1-D Gaussian convolution `f()` with kernel built in `i()` (`exp(-0.5·x²/σ²)/(σ√2π)`, normalized). Then forces last sample = 3.0.
7. **Gaussian smoothing of movement** `b(d8, kernelSize=55, sigma=10.0, pad 0/0)`, then **min-max normalize the middle 20–80 %** (`l()` defaults `startPct=0.2, endPct=0.8`, method `k()`), clamp each to `[0, maxMovement]`; if `!isFullStaging` ×2.
8. **Final curve** `fArr2[i] = clamp(stageCurve[i] + movementCurve[i], 0, 3)` — the displayed wave is **smoothed stage value + smoothed movement**, range 0–3.
9. Returns `FilteredAndCombinedData(records = List<StageRecord(time,value)>, stageIntervals = clamped intervals)`.

### Graph stage mapping for UI — `SessionSleepStagingGraphUseCaseKt.d()`
WAKE→`Awake`, REM→`Rem`, DEEP→`Deep`, LIGHT/UNSPECIFIED→`Light`. Dream-merge constants: `DREAM_MERGE_GAP_MILLIS = 5 min`, `MIN_DREAM_SECTION_MILLIS = 5 min`.

---

## 4. Smart-wake-window / smart-alarm — `logic/WakeUpByMovementCountRuleNew.java`

State machine `RulePhase`: **NO_ALARM_TRACKED → SLEEPY → ARMED**.
`d(alarm, session, wakeUpWindow)`: sets `mChangeToArmedPhaseTime = alarmTime − wakeUpWindow`, enters SLEEPY. When now passes that time → **ARMED** (`g(ARMED)`).

On arming (`g()`, lines 162-187):
- `mph = SleepSessionOperations.d(session)`.
- `n()` sets **mph thresholds by wake-up-window length** (window minutes `d8 = wakeUpWindowInSec/60`):

| Window ≤ (min) | regularWakeMode mph | maxNeeded mph |
|---|---|---|
| 10 | 8.5 | 11.0 |
| 15 | 8.0 | 10.5 |
| 20 | 7.5 | 10.0 |
| 30 | 7.0 | 9.5 |
| 45 | 6.0 | 8.5 |
| 60 | 5.5 | 7.0 |
| 90 | 5.0 | 6.5 |
| else | 7.0 | 9.5 |

- `mVerySensitiveWakeUpMode = mph < regularWakeMode mph` (quiet sleeper → very sensitive).
- If `mph > maxNeeded` → adjust the d-limit via `SleepSessionOperations.h(maxNeeded, session)` (binary-searches a `MovementFilter` so effective mph ≈ maxNeeded, `c()` recursion, ≤40 iters, range 0–2); else plain `MovementFilter()`.

Firing logic `j()` (lines 211-249) within the window:
- If event time passes `alarm.i()` (the set alarm time) → fire (`reason f53595b`) regardless.
- **Very-sensitive mode**: any in-progress movement fires (`f53598e`).
- **Regular mode**: fires if **two new movements start within 120 s** (`reason f53597d`), or a single movement has been **in progress >10 s** (`reason f53596c`).
The `mWakeUpWindowInSec` default = `Settings.y8()`.

---

## 5. On-device vs server

**All stage/curve/quality/alarm logic above runs on-device.** What is sent to the
Northcube "Paradroid" analytics backend (`service/paradroid/dto/ParadroidSurveySleepSession.java`)
is **aggregate features only**, not the per-epoch hypnogram:
`avgMovementsPerHour`, per-hour sound-event rates (coughing/snoring/inhale/exhale/talking/teethGrinding/baby/bird/other + deviations), `sleepDuration`, `sleepLatency`, **`sleepStagingAlgorithmVersion`**, `audioModelId`, `numWakeUps`, `sleepQuality`, `steps`, `heartRate`, `bodyWristTemperature`.
The full session (incl. stored stage intervals/records) is persisted/synced via `sleepsecure/ServerFacade.persistSleepSession` (account cloud backup), not used for cloud scoring. Snore embeddings/audio go to `TeratronUploader` (separate). Mic raw audio is not part of the stage path beyond local SDK inference.

---

## 6. Constants / thresholds table

| Constant | Value | Where | Meaning |
|---|---|---|---|
| Epoch raster | 30 000 ms (30 s) | `SleepStaging.g/d/e` | hypnogram + curve resolution |
| medianFilter (window ±) | 5 → ±150 s | `JournalEntryFragment…:131`, `e()` | stage-vote smoothing window |
| maxMovement | 0.7f | graph call | clamp on movement curve |
| stage Gaussian | size=21, σ=5.0, pad 3.0 | `a()`/`i()` | stage-curve smoothing |
| movement Gaussian | size=55, σ=10.0, pad 0 | `b()` | movement-curve smoothing |
| movement normalize band | 0.2–0.8 | `l()`/`k()` | min-max over middle 60% |
| "happy ending" | last 6 epochs (3 min) → ≥3.0 (WAKE) | `g()` | force awake at wake-up |
| stage encoding | value = 3 − stageIndex | `e()` | DEEP=0…WAKE=3 |
| dream merge gap / min section | 5 min / 5 min | `SessionSleepStagingGraphUseCaseKt` | REM grouping |
| mph default (short window) | 9.5 | `SleepSessionOperations.e` | fallback movements/hour |
| mph skip-edges | first 2 h (or to end−3 h) | `e()`; 45 min in `i()` | analysis window |
| accel ring buffer | 400 samples | `MovementDetector` | per-block accel mean |
| accel dLimit map | `exp((x−0.327)/0.043)·(x<0.04?2.1:1)` | `MovementDetector.d` | rolling-avg threshold |
| accel base dLimit (default) | 0.0396 (×1.8 margin) | `MovementDetector.j` | device base threshold |
| accel calibration waits | 660 s init, 60 s windows | `MovementDetector.h` | self-calibration |
| EventFilter | 60 s | `MovementDetector` | movement debounce |
| sound→movement strength | confidence × (durationMs/1000) | `SleepAnalysisMaster:267` | mic movement value |
| SQ std band | ±1.2·std | `SleepQualityComputation.h` | personal mph band |
| SQ duration term | min(540 min, dur)/700 | `SleepSessionOperations.f` | time-in-bed weight |
| SQ shaping consts | 0.34, 0.45, 0.5 | `SleepSessionOperations.f` | quality curve shape |
| SQ blend count | 10 (needs ≥5 other) | `SleepQualityComputation` | history blending |
| SQ history caps | 50 / 100 | `SleepQualityComputation` | recent-session windows |
| SQ min session | >15 min, sq≠0 | `j()` | inclusion filter |
| Snore rank threshold | 0.6 | `SleepAnalysisMaster.H` | snore embedding store |
| Wake-window mph tables | see §4 | `WakeUpByMovementCountRuleNew.n` | sensitivity by window |
| Smart-alarm: 2 movements within | 120 s | `j()` | regular-mode fire |
| Smart-alarm: single movement held | >10 s | `j()` | regular-mode fire |

---

## 7. Port-to-Python note

Two cleanly portable Java/Kotlin pieces (the sound-ML stage *classifier* itself is native and NOT here — you must treat WAKE/REM/LIGHT/DEEP intervals as an external input):

1. **Movements/hour + sleep-quality** (`SleepSessionOperations.f` + `SleepQualityComputation`):
   - Input: list of movement events (timestamp, value) → compute mph over the trimmed window.
   - Maintain a per-config Welford(mean,std) of mph across nights; `minStd=mean−1.2σ`, `maxStd=mean+1.2σ`.
   - `f()` is a pure arithmetic function — copy verbatim (watch float vs double; `(f9+f8)/2` uses float division). Blend with similar-duration history if `<10` sessions.
2. **Curve builder** (`SleepStaging.g`): pure DSP — port directly.
   - 30 s raster; stage-vote with ±150 s overlap window; argmax→`3−idx`; Gaussian smooth (size 21/σ5 for stages, 55/σ10 for movement; build kernel `exp(-0.5 x²/σ²)/(σ√2π)` normalized; reflect/constant padding with value 3.0 for stages, 0.0 for movement); min-max normalize movement middle 20–80%; clamp movement to [0,0.7]; final `clamp(stage+movement, 0, 3)`; force last 6 epochs (3 min) to WAKE.
3. **Smart alarm** (`WakeUpByMovementCountRuleNew`): port the `n()` window→mph table, `verySensitive = mph < regularThresh`, and fire rules (2 movements/120 s, or movement held >10 s, or alarm time reached). d-limit binary search (`SleepSessionOperations.c/h`) targets a `MovementFilter` so effective mph ≈ maxNeeded.

For Whoop: the stage *encoding* and curve smoothing are reusable, but Sleep Cycle's stages come from microphone+accelerometer movement, not PPG/HRV — so the *classifier* is not transferable; only the post-processing (epoch raster, Gaussian smoothing, vote window, forced-wake ending) and the mph-based quality normalization are directly comparable to our pipeline.
