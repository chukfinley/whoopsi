# zepp-kt — Zepp's original sleep algorithm on Whoop data, on the phone

Kotlin/NDK harness that runs Zepp/Huami's **original arm64 libraries** natively on an
Android phone (no qemu, no emulation) against our Whoop sensor data, and compares the
result to Whoop's own hypnogram. This is the code that gets ported into the Flutter app.

## What it does

1. reads a nights payload (`zepp_in.json`) built by
   `services/zepp-native/eval/export_nights.py` — per-minute HR for two full days,
   the 7-byte/min "algo" record, the local-midnight epoch and Whoop's hypnogram,
2. runs two vendor paths through JNI (`app/src/main/cpp/zepp_jni.cpp`):
   - **full pipeline** — `DataProcess::{initData,initHRData,processData,getData}`,
     the exact path the Zepp app runs, including its own sleep-window detection,
   - **window-locked stager** — `HeartRateClass::sleep_stage` on a known sleep window
     (Whoop gives us one),
3. computes the Zepp sleep score with `libreadiness.calculate_sleep_score`,
4. shows times, stages, score and accuracy per night, and writes `zepp_out.json`.

## Measured result (85 nights, real phone, 2026-09-13)

| path | 4-stage accuracy vs Whoop | kappa |
|---|---|---|
| full pipeline (vendor window detection) | 40.1 % | -0.05 |
| window-locked stager (Whoop's window) | **52.7 %** | 0.19 |
| our `algo12` (reference) | 76.9 % | — |

52.7 % is bit-for-bit what the qemu harness in `services/zepp-native` reports, so the
phone and the emulated run agree — the number is a property of the vendor algorithm,
not of the runner. The vendor Deep/REM intelligence lives in Amazfit **band firmware**
(the deepProb/remProb bytes), which Whoop never gives us, so Zepp on Whoop sensors
produces Light+REM and little Deep. **`algo12` stays the better stager.**

The library's own sleep-window detection is unusable on Whoop data (median onset error
about -460 min), so the sleep score is computed on the window-locked staging.

### Time handling (the old "time jump")

Two bugs, both fixed here:

- `startSleep`/`stopSleep` from `SleepInfo` are relative to the **target day's local
  midnight** (negative = the evening before), while the per-minute buffer starts at the
  **previous** midnight. Adding the buffer base to them shifted every night by a full day.
- the repo's prep used a fixed UTC+1 offset, which moves every summer (CEST) night by
  60 minutes. `algorithms/algo_zepp/prep_*.py` now use `ZoneInfo("Europe/Berlin")`.

## Vendor libraries are NOT shipped

Nothing vendor-owned is in this repo or in the APK. `ZeppLibs` loads
`libdataProcess.so`, `libreadiness.so` and `libHealthCare.so` from the app's private
`files/zepp/` directory, and can download them itself from an APK/APKM/zip URL
(put the URL in `<externalFilesDir>/zepp_libs_url.txt` or `ZeppLibs.DEFAULT_URL`,
then press *Fetch libs*). Nested `.apkm` bundles are unpacked one level deep.

`ZeppLibs.patchIfNeeded` neuters `APPLogPrintf` (file offset `0x29e1c`, `fd7bbca9` →
`c0035fd6`). The vendor logger touches app-internal state that only exists inside the
real Zepp process and segfaults outside it — on the phone as well as under qemu. It
carries no staging math. The patch is byte-guarded and idempotent; a lib version bump
means re-finding the site (that is why the APK version is pinned to `10.5.1-play`).

For development the libs can simply be pushed:

```bash
adb push libdataProcess.so libreadiness.so libHealthCare.so /data/local/tmp/zepp/
adb shell 'for f in libdataProcess.so libreadiness.so libHealthCare.so; do \
  run-as dev.chuk.zeppsleep cp /data/local/tmp/zepp/$f files/zepp/$f; done'
```

## Build, install, run

```bash
cd apps/zepp-kt
JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 ./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk

python3 services/zepp-native/eval/export_nights.py --out data/zepp_in.json
adb push data/zepp_in.json /sdcard/Android/data/dev.chuk.zeppsleep/files/zepp_in.json
adb shell am start -n dev.chuk.zeppsleep/.MainActivity     # press "Run nights"
adb shell run-as dev.chuk.zeppsleep cat files/../files/zepp_out.json   # or see the API below
```

## HTTP API (host-driven runs)

The app serves a small JSON API on port 8787, which is what the eval scripts use:

```bash
adb forward tcp:8787 tcp:8787
curl http://127.0.0.1:8787/info
curl -X POST --data-binary @data/zepp_in.json http://127.0.0.1:8787/sleep -o data/zepp_out.json
```

`GET /info` reports which vendor symbols resolved. `POST /sleep` takes the nights
payload and returns one object per night: clock times for both windows, stage minutes,
WASO, sleep score plus its three raw components, accuracy/kappa for both paths, the
hypnogram strings and the raw per-minute mode buffer (`modes_b64`).

## Input format

```jsonc
{"nights": [{
  "date": "2026-05-17",
  "midnight_ts": 1747...,        // epoch of that day's LOCAL midnight
  "tz_offset_min": 120,          // UTC offset in effect (DST-correct)
  "person": [gender, height, weight, age, goal],
  "rem_flag": 1,
  "algo_prev": "<base64 1440*7>", // [mode,activity,steps,retain,posture,deepProb,remProb]
  "algo_target": "<base64 1440*7>",
  "act_prev": "<base64 1440>",    // unscaled activity byte (window-locked path)
  "act_target": "<base64 1440>",
  "hr_prev": "<base64 1440>",     // bpm per minute, 254 = missing, FULL days required
  "hr_target": "<base64 1440>",
  "win_start": -83, "win_stop": 526,   // known sleep window, minutes from local midnight
  "gt": {"-83": "light", "-82": "deep"} // Whoop hypnogram (optional)
}]}
```

## Porting to Flutter

`zepp_jni.cpp` is the whole native surface — the Flutter app can load the same `.so`
through `dart:ffi` (see `apps/app/lib/services/zepp_sleep_ffi.dart`) or keep this JNI
layer and call it over a platform channel. `SleepRunner.kt` holds the parts that are
not vendor code: minute→clock mapping, WASO, score blend and the accuracy metrics.
