# Sleep as Android — Sleep-Stage Algorithm (decompiled)

Source root: `/tmp/apk_re/sleepandroid/src/sources/com/urbandroid/sleep/`

This documents how raw accelerometer / sonar activity becomes (a) a **real-time** Light/Deep/REM phase used for smart-wake, and (b) an **offline** hypnogram (Awake/Light/Deep/REM/Broken) written to the saved record. There are two distinct pipelines that share the same per-sample actigraphy front-end:

1. **Online** (`AccelSleepRecorder` → `DeepSleepDetectorV6/V8`) — drives smart-wake & lullaby fade. State machine, no look-ahead. Emits only Light/Deep (+ REM cues).
2. **Offline** (`SleepRecordHypnogramKt.computeHypnogramFromActigraphNew`) — runs at the end on the stored actigraph history. Threshold + interval post-processing → Deep/Light/Broken/REM hypnogram. This is what you see in the saved graph.

`SleepService.FRAMERATE = 10000` ms = **one actigraph sample = 10 s**. So a "window of N" in the Moving functions = N×10 s.

---

## 0. Pipeline overview (data flow)

```
raw accel magnitude (per sensor event)
  -> ActivityAggregatorAccel.update(f)        [per accel sample]
       baseline = Moving.quantilePrecise(6, 0.5)   (median over 6)
       actigraph = |f - baseline|
       HighActivity.Detector.update(actigraph)  -> isSomeActivity, isHighActivity
  -> aggregated per 10 s into IActivityAggregator.Result(rawActivity, actigraph, isSomeActivity, isHighActivity)
  -> AccelSleepRecorder.processChangesAndUpdateGraph:
       - record.addRecord(transformChange(actigraph))   -> stored history
       - deepSleepDetector.update(result)               -> ONLINE phase
  -> (alarm) SleepService.isInSmartPeriod() && recorder.getSleepPhase().isLightSleep() -> fire smart alarm
  -> (end of night) computeHypnogramFromActigraphNew(record) -> OFFLINE hypnogram
```

`hasNoData()` = `rawActivity < 0` (paused = `-0.01`, disabled = `-0.001`). These negatives are sentinels, not activity.

---

## 1. Actigraphy front-end — `ActivityAggregatorAccel`

File: `sensor/aggregator/ActivityAggregatorAccel.java`

```java
private final FloatFunction baseline = Moving.quantilePrecise(6, 0.5f);   // running median, window 6
highActivityDetector = (SLEEPPHASER) ? HighActivity.normalizedAmplitudeBased(0.9f)
                                     : HighActivity.normalizedAmplitudeBased(1.1f);

public Result update(float f) {
    float abs = Math.abs(f - this.baseline.apply(f));   // = "actigraph": deviation from running median
    HighActivity.Result update = this.highActivityDetector.update(abs);
    return new Result(f, abs, update.isSomeActivity, update.isHighActivity);
}
```

So **actigraph = |sample − median(last 6 samples)|**. The `1.1f` (phone) / `0.9f` (SleepPhaser hardware) is a device gain folded into the HighActivity thresholds below.

### `HighActivity.NormalizedAmplitudeBased` (`sensor/aggregator/HighActivity.java`)

This is the core "is there motion" classifier. Two boolean outputs: `isSomeActivity`, `isHighActivity`.

Thresholds (multiplied by the `f` gain = 1.1 phone / 0.9 phaser), selected by the user's **Deep-sleep sensitivity** setting via `mapDeepSleepSensitivity(VeryLow, Low, Medium, High, fallback)`:

```java
someActivityThreshold = mapDeepSleepSensitivity(4.0, 3.0, 2.5, 2.0, 2.5) * f;
highActivityThreshold = mapDeepSleepSensitivity(6.75, 4.5, 3.0, 2.0, 3.0) * f;
// EXCEPT if Experiment "ActigraphyImprovements2" is on:  someActivity=2.5, highActivity=3.3 (no *f, no sensitivity)
```

Normalization buffers:
```java
maximum = ActigraphyImprovements1 ? Moving.quantileScalable(720, 0.995) : Moving.max(720);   // 720 samples = 2 h
median  = Moving.quantileScalable(720, 0.5);                                                  // 2 h running median
```

Per-sample math (`doUpdate`):
```java
abs = |f|;
m   = median.apply(abs);
if (m != 0) abs /= m;                 // normalize amplitude by 2h median
mx  = maximum.apply(abs);             // 2h running max (or 99.5th pct)
if (mx <= 1.0) return NONE;           // essentially flat night so far
if (callCount < 360) mx = max(100, mx);   // first 360 samples (=1 h): force mx>=100 (suppress early false positives)
value = pow( min(mx, abs), 1 / log10(mx) );    // <-- the decisive normalized score
isSomeActivity = value > someActivityThreshold;
isHighActivity = value > highActivityThreshold;
```
First **30 samples** (`callCount < 30`, =5 min) always return NONE (warm-up).

Key nonlinearity: `value = (min(mx,abs))^(1/log10(mx))`. abs is capped at the running max; the exponent compresses the dynamic range relative to how peaky the night has been. Then compared to fixed thresholds (~2–6.75).

---

## 2. ONLINE phase — `DeepSleepDetectorV6` vs `DeepSleepDetectorV8`

Both implement interface `DeepSleepDetector { SleepPhase getSleepPhase(); void update(Result); }`, `SleepPhase ∈ {DEEP_SLEEP, LIGHT_SLEEP, UNKNOWN}`. Each contains two independent sub-units:
- `DeepSleepIndicator` — produces the value returned by `getSleepPhase()` (used by smart-wake).
- `SleepPhaseIntentBroadcast` — fires `TRACKING_DEEP_SLEEP` / `TRACKING_LIGHT_SLEEP` broadcasts and drives the `RemDetector` (lucid-dream cues). Does **not** feed `getSleepPhase()`.

**Which is default?** The instantiation lives in `AccelSleepRecorder.start(int)`, whose body **failed to decompile** ("Method not decompiled", and no smali present) — so the exact V6/V8 selector is **not directly observable**. Strong indirect evidence that **V8 is current**: the offline `computeHypnogramFromActigraphNew` hard-requires `version >= 10007` and `getDeepSleepThreshold` returns the V8-era constant `3.1` at `version >= 10008`; V8 alone consumes `isSomeActivity` and the `RemDetectorV2`/lucid-sensitivity experiment plumbing. Treat **V8 as the production path**, V6 as legacy fallback.

### 2a. `DeepSleepIndicator` — the phase actually returned

**V6** (`DeepSleepDetectorV6.java`):
```java
lastPeakWindow = isSmartWatch ? 12 : 6;                          // 2 min (watch) / 1 min (phone)
smartWakeupSensitivityChecks = mapSmartWakeupSensitivityChecks(1, 2, 4, 8, 2);
highActivityCountShortWindow = Moving.sum(lastPeakWindow);
highActivityCountLongWindow  = Moving.sum(60);                   // 10 min

update(result):
  if (lotOfDataMissing) reset;                                   // 60/60 of last 10 min missing
  if (lastDataMissing) return;
  shortSum = sum_short(result.isHighActivity ? 1 : 0);
  longSum  = sum_long (result.isHighActivity ? 1 : 0);
  pointsCount++;
  if (pointsCount < 12) phase = UNKNOWN;                         // first 2 min
  else phase = (round(shortSum)==0 || round(longSum) < checks) ? DEEP_SLEEP : LIGHT_SLEEP;
```

**V8** (`DeepSleepDetectorV8.java`):
```java
shortWindow = isSmartWatch ? 12 : 6;
smartWakeupSensitivityChecks = mapSmartWakeupSensitivityChecks(1, 3, 6, 10, 3);
highActivityCountShortWindow = Moving.sum(shortWindow);
someActivityCountLongWindow  = Moving.sum(30);                   // 5 min  (NOTE: V8 uses SOME-activity over 5 min, not HIGH over 10 min)

update(result):
  if (missingDataRatio5min > 0.9) reset;
  if (lastDataMissing) return;
  shortSum = sum_short(isHighActivity ? 1 : 0);
  longSum  = sum_long (isSomeActivity ? 1 : 0);
  pointsCount++;
  if (pointsCount < 12) phase = UNKNOWN;
  else phase = (round(shortSum) < 1 || round(longSum) < checks) ? DEEP_SLEEP : LIGHT_SLEEP;
```

**Decision rule (the heart of it):** the window is classified **LIGHT** only when there was **≥1 high-activity sample in the short window AND ≥`checks` activity samples in the long window**; otherwise **DEEP**. So Deep = sustained quiet; Light = recent movement that is also part of a broader cluster of movement. `checks` (the smart-wake sensitivity) gates how much surrounding activity is required to call it Light.

`mapSmartWakeupSensitivityChecks(v0,v1,v2,v4,fallback)` maps setting index {0→v0, 1→v1, 2→v2, 3/4/8→v4, else→fallback}:
| Sensitivity setting | V6 checks | V8 checks |
|---|---|---|
| 0 | 1 | 1 |
| 1 | 2 | 3 |
| 2 (default-ish) | 4 | 6 |
| 3 / 4 / 8 | 8 | 10 |

### 2b. `MissingDataGuard`
- V6: `lotOfDataMissing` when `Moving.sum(60)` of `hasNoData` == 60 (whole 10-min window missing). `lastDataMissing` = current sample missing.
- V8: tracks 5-min (`sum(30)`) and 10-min (`sum(60)`) missing ratios; resets when 5-min ratio > 0.9.

### 2c. `SleepPhaseIntentBroadcast` (broadcasts + REM driver)
Independent debounced phase used only for broadcasts/REM, **not** smart-wake:
- **V6:** Deep is reported only after `currentTime - deepSleepFrom > 360000` (**6 min** of continuous non-high-activity). Awake handled if `now - lastAwake < 180000` (3 min).
- **V8:** computes `someActivityCount`/`highActivityCount` over `Moving.sum(30)` (5 min); deep candidate when `highCount < 1 || someCount < checks`; Deep reported after `> minutes(5)` = **5 min** continuous. Same 3-min awake window.
- V8 picks the REM detector: `RemDetectorV1` unless experiment `ActigraphyImprovements1`, then `RemDetectorV2` at Low/Medium/High lucid sensitivity.

---

## 3. REM / lucid-cue detectors (real-time)

These do **not** label REM in the hypnogram graph — they only fire `LUCID_CUE_ACTION` broadcasts (lucid-dreaming feature). REM in the saved graph comes from §4 offline `detectREM`.

### `RemDetectorV1` (`RemDetectorV1.java`)
State machine `INIT→DEEP→LIGHT→REM` driven by `handleDeepSleep/handleLightSleep/handleAwake`:
- INIT + deep → DEEP, `deepStart = now - 5min`.
- DEEP + light: if elapsed-deep `<= 15min` → reset; else → LIGHT, `lightStart = now`.
- LIGHT + light: if `now - lightStart > 10min` → REM + fire lucid cue ("Lucid trigger 1").
- REM + light: if `now - lightStart > 20min` → fire lucid cue 2 + reset.
- `handleAwake` → reset to INIT.
Interpretation: REM ≈ a long Light period (>10 min) that followed a real Deep period (>15 min). Same heuristic as the offline `detectREM`.

### `RemDetectorV2` (`RemDetectorV2.java`) — interval-based, experiment-gated
Tracks `deepIntervals / lightIntervals / awakeIntervals`. Fires a lucid cue when, in the current Light interval: total sleep ≥ `minutes(55)`; ≥ `minutes(10)` since last cue; not within 5 min after an awake; intersected awake within the light interval ≤ `maxAwakeLength`; and Deep within `deepWindow` before the light start ≥ `minDeepLength`. Sensitivity presets (`RemDetectorV2.Companion`):
| preset | deepWindow | minDeepLength | maxAwakeLength | maxCues |
|---|---|---|---|---|
| Low | 15 min | 13 min | 0 | 2 |
| Medium | 20 min | 9 min | 0 | 2 |
| High | 20 min | 5 min | 7 min | 3 |

`handleAwake` merges awakes within 3 min; `handleDeepSleep` starts/extends a deep interval (`now-5min`); `handleLightSleep` starts/extends light (`now-10s`).

---

## 4. OFFLINE hypnogram — `SleepRecordHypnogramKt.computeHypnogramFromActigraphNew`

This produces the final saved graph. Requires `record.version >= 10007`. Steps:

1. `millisPerPoint = getMillisPerPoint(...)` — bucket size chosen from samples/range: ≤25 s→10 000, ≤50 s→30 000, ≤100 s→60 000, else 300 000 ms.
2. `highActivityFrequency[]` = `getHighActivityFrequency(DHA bitset, size, millisPerPoint/10000)`: moving-average the stored "DHA" (high-activity) flags, then decimate by the aggregation factor → a per-point fraction in [0,1].
3. `computeHypnogramNew` → `classifyActivitySegments` → `postProcessDeepIntervals` → `+ detectREM`.

If `history.size * millisPerPoint <= 1 200 000` (record < 20 min) → empty hypnogram.

### 4a. `classifyActivitySegments` — per-point Deep/Light/Broken
```java
deepSleepThreshold = SleepRecordHypnogram.getDeepSleepThreshold(history, version);
min = Math.min( 3 / (millisPerPoint / FRAMERATE), 0.1 );      // high-activity-frequency cutoff

for each point v = history[i]:
  if (v < 0)                                   -> BROKEN   // sentinel / paused / no-data
  else if (v >= deepSleepThreshold) {
        f = highActivityFreq[i];
        if (f <= 0 || f >= min)  -> LIGHT       // quiet-but-with-some-recent-HA-cluster => Light
        else                     -> DEEP
  } else  -> DEEP                                // below threshold amplitude => Deep
```
`getDeepSleepThreshold`: `version>=10008 → 3.1`; `>=10005 → 3.3`; `>10001 → 65th percentile of history`; else mean of non-negative. So in current records the **amplitude threshold for Deep vs Light is a fixed 3.1** (on the same normalized actigraph scale as §1), modulated by the high-activity-frequency channel.

Adjacent equal labels are merged into `EventInterval`s (DEEP_START/END, LIGHT_START/END, BROKEN_START/END).

### 4b. `postProcessDeepIntervals`
- Any DEEP interval shorter than `getMinDeepSleepLength(version, tags)` is **relabelled LIGHT**.
  `getMinDeepSleepLength`: v10008 → 900 000 ms (15 min); v10005–10007 → 600 000 (10 min) for Watch/Sonar/Phaser else 900 000; older → 960 000 / 1 190 000.
- Consecutive LIGHT intervals are coalesced into one.

### 4c. `detectREM(List<EventInterval>)` — REM injected into Light after Deep
For each pair (prev, next):
```
if prev is DEEP and prev.length >= 10min
   and next is LIGHT and next.length >= 15min:
      remStart = next.start + 10min
      span     = next.length - 10min
      remEnd   = remStart + min( span, min( 50min, max(5min, ((span/5min +1)/2)*5min) ) )
      // skip the first 50 min of the night: only if list[0].start + 50min <= remStart
```
i.e. **REM = the middle of a long (≥15 min) Light block that immediately followed a substantial (≥10 min) Deep block**, length quantized to 5-min steps, capped 50 min, not in first 50 min of sleep.

### 4d. `clearRemAtAwake`
Subtracts AWAKE intervals from REM intervals (`clearRemAtAwakeNew` if experiment 1, else `...Old`), dropping resulting REM fragments `< 5 min`. AWAKE labels themselves come from `SleepService` (the awake detector, written as `AWAKE_START/END`), not from this file.

### 4e. Derived metrics
- `getDeepSleepRatio = ΣDeep / (ΣDeep + ΣLight)` → `record.setQuality`.
- `getNoOfDeepSleepCycles = count of DEEP intervals` → `record.setCycles`.

---

## 5. Smart-wake / alarm phase selection

File: `SleepService.java`.
- `isInSmartPeriod()` (≈ line 1222): true when an alarm exists, not snoozing, `resolveSmartPeriod` (the smart-wake window, in minutes) `> 0`, and `now + window*60000 > alarm.time` (i.e. we are inside the window before the alarm), and "act on target sleep" is fulfilled.
- Trigger (≈ line 226): `if (isInSmartPeriod() && recorder.getSleepPhase().isLightSleep() && isActOnTargetSleepFullFilled()) → fireSmartAlarm(...)`. So the alarm fires at the **first online LIGHT_SLEEP** (per §2a `DeepSleepIndicator`) inside the window.
- Lullaby fade (line 245): `lullabyVolumeDown.update(getSleepPhase().isDeepSleep())` — fades audio once Deep is detected.
- The actual window length (`Alarm.resolveSmartPeriod`) is a user setting, not part of the staging algorithm.

`Bedtime.java` is unrelated to staging (it is the bedtime-reminder home-screen widget).

---

## 6. Moving / FloatFunction math (`snoring/feature/Moving.java`, `FloatFunction.java`)

`FloatFunction` = `float apply(float)`. All are stateful streaming estimators over a `FloatRingBuffer`.

| Factory | Algorithm | Notes |
|---|---|---|
| `avg(n)` | streaming mean over last n | incremental sum; ring buffer size n+1 |
| `sum(n)` | streaming sum over last n | `prev + new - oldest` once full; size n+1 |
| `max(n)` / `min(n)` | sliding extremum via `PriorityQueue` ordered by ±compare | exact window min/max |
| `quantilePrecise(n, q)` | exact: keeps last n in ring buffer, calls `Percentile.evaluate(array, q*100)` each step | O(n) per sample; used for medians (q=0.5) |
| `quantileScalable(n, q)` | two-heap running quantile (low max-heap / high min-heap), rebalanced to `round(q*size)` | O(log n); evicts oldest from correct heap; `peek` = quantile |
| `n == 1` | returns `identity` (passthrough) | |

Medians used: actigraph baseline `quantilePrecise(6,0.5)`; HighActivity median `quantileScalable(720,0.5)`; HighActivity max `max(720)` or `quantileScalable(720,0.995)`.

(`LowLevelActivityAggregator` is the **sonar** front-end, §7 — not used for accelerometer.)

---

## 7. Sonar front-end — `LowLevelActivityAggregator` (`sensor/sonar/`)

Sample-rate-scaled (`f = sampleRate/8192`). Per update:
```java
min  = Math.min(almostMax.apply(x), x);      // almostMax = quantileScalable(max(300,60f), 0.995)
abs  = |min - baseline.apply(min)|;          // baseline = quantilePrecise(max(6,10f), 0.5)
dev  = deviation.apply(abs);                 // quantileScalable(max(30,30f), 0.5)  (running median of |dev|)
norm = (dev==0) ? 1 : abs/dev;               // z-like normalized activity
aggregatedActivity = aggregation.apply(norm) // max over (int)10f
return Result(norm, norm > 24.0);            // isActive if norm > 24
```
Feeds the same downstream `DeepSleepDetector` once converted into `IActivityAggregator.Result`s (sonar records get version ≥ 10003, tag SONAR). Hard activity cutoff here is `norm > 24`.

---

## 8. Exact constants table

| Constant | Value | Where | Meaning |
|---|---|---|---|
| FRAMERATE | 10 000 ms | SleepService | 1 actigraph point = 10 s |
| actigraph baseline window | 6 (60 s) | ActivityAggregatorAccel | median for `|f-median|` |
| device gain f | 1.1 phone / 0.9 SleepPhaser | ActivityAggregatorAccel | multiplies HA thresholds |
| HA median window | 720 (2 h) | HighActivity | normalize amplitude |
| HA max window | 720, `max` or `qScalable(0.995)` | HighActivity | running peak |
| HA warm-up | 30 samples (5 min) NONE; <360 (1 h) force max≥100 | HighActivity | suppress early FP |
| someActivityThreshold | 4.0/3.0/2.5/2.0 ×f (or 2.5 exp2) | HighActivity | low motion gate |
| highActivityThreshold | 6.75/4.5/3.0/2.0 ×f (or 3.3 exp2) | HighActivity | high motion gate |
| V6 short window | 6 phone / 12 watch | DeepSleepIndicator V6 | high-activity short sum |
| V6 long window | 60 (10 min) high-activity | DeepSleepIndicator V6 | |
| V6 checks (sensitivity) | 1 / 2 / 4 / 8 | mapSmartWakeupSensitivityChecks | Light gate |
| V8 short window | 6 / 12 high-activity | DeepSleepIndicator V8 | |
| V8 long window | 30 (5 min) **some-activity** | DeepSleepIndicator V8 | |
| V8 checks | 1 / 3 / 6 / 10 | mapSmartWakeupSensitivityChecks | Light gate |
| online "Deep reported" | V6 6 min / V8 5 min continuous | SleepPhaseIntentBroadcast | broadcast debounce |
| online awake window | 180 000 ms (3 min) | SleepPhaseIntentBroadcast | feeds REM detector |
| offline min record | 1 200 000 ms (20 min) | computeHypnogramNew | else empty |
| offline deep threshold | 3.1 (v≥10008) / 3.3 (v≥10005) / 65th pct / mean | getDeepSleepThreshold | Deep vs Light amplitude |
| offline HA-freq cutoff `min` | min(3/(mpp/10000), 0.1) | classifyActivitySegments | Light override |
| offline minDeepLength | 900 000 (15 min) v10008; 600 000/900 000 v10005-7 | getMinDeepSleepLength | drop short Deep→Light |
| REM: deep≥ | 10 min | detectREM | prerequisite |
| REM: light≥ | 15 min | detectREM | host block |
| REM: offset | 10 min into the Light block | detectREM | |
| REM: length | min(span, min(50min, max(5min, round-to-5min(span/2)))) | detectREM | quantized |
| REM: skip first | 50 min of night | detectREM | |
| REM clear-at-awake drop | < 5 min fragments | clearRemAtAwake | |
| sonar active cutoff | norm > 24 | LowLevelActivityAggregator | |

---

## 9. How to port to a Python actigraphy classifier

You only have accelerometer here, so reproduce the accel path. Assume a 1-sample-per-10 s actigraph series. Two ways to label; the **offline** path is simpler and is what the saved graph shows — port that.

**A. Per-10 s actigraph (front-end, §1):**
1. For each raw accel sample, `actigraph = abs(sample - rolling_median(window=6))`. (If you only have an aggregated 10 s activity value, use it directly as `actigraph`.)
2. High-activity flags (per 10 s):
   - `med2h = rolling_quantile(actigraph, window=720, q=0.5)` (2 h); `norm = actigraph/med2h` (guard med2h==0).
   - `mx = rolling_max(norm, window=720)`; if `mx<=1` → no activity; for first 60 points clamp `mx=max(100,mx)`.
   - `value = min(mx,norm) ** (1/log10(mx))`.
   - `is_high = value > high_thr`, `is_some = value > some_thr`. Use `some_thr=2.5, high_thr=3.3` (matches "ActigraphyImprovements2"; clean, sensitivity-free) — or the per-sensitivity table ×1.1.
   - First 30 points = no activity (warm-up).

**B. Offline hypnogram (§4) — recommended target:**
1. Build `history[]` (the per-point actigraph) and `ha_freq[]` = decimated moving-average of `is_high` over the bucket. With 10 s points, bucket factor = 1, so `ha_freq` ≈ moving-average of the high flags.
2. Per point: `BROKEN` if `v<0`; else `DEEP` if `v < 3.1`; else if `v>=3.1`: `LIGHT` if `ha_freq<=0 or ha_freq>=min` else `DEEP`, with `min = min(3/bucket, 0.1)` (=0.1 at 10 s).
   → In practice: **Deep when normalized actigraph amplitude < 3.1 (and no clustered high-activity); Light when amplitude ≥ 3.1.**
3. Merge runs into intervals. Relabel any DEEP interval shorter than **15 min** as LIGHT. Coalesce adjacent LIGHT.
4. REM pass: for each (DEEP≥10min, then LIGHT≥15min) pair, set REM = `light.start+10min` for `min(span, min(50min, max(5min, round_to_5min(span/2))))`, skipping the first 50 min of the night.
5. AWAKE comes from a separate awake detector (movement/HR or self-report). Subtract AWAKE from REM; drop REM fragments < 5 min.
6. Metrics: `deep_ratio = ΣDeep/(ΣDeep+ΣLight)` ("quality"); `cycles = #Deep intervals`.

**Notes / unknowns:**
- The exact V6-vs-V8 **online** selector is inside `AccelSleepRecorder.start(int)`, which **did not decompile** (no smali available). V8 is the production path by strong inference (version gates 10007/10008, REM-V2 plumbing), not by a directly-read line.
- The `value = min(mx,abs)^(1/log10(mx))` normalization is amplitude- and night-history-dependent; for a batch Python port you can compute it with two passes (2 h rolling median + rolling max) — it is deterministic, no native code.
- AWAKE labeling and `resolveSmartPeriod` (smart-wake window length) are outside the staging algorithm (separate awake detector + user setting).
- Thresholds `3.1`/`3.3` and `2.5`/`3.3` live on the **normalized** actigraph scale of §1-B, not on raw g — you must reproduce the same normalization for them to mean anything.
