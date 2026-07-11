# Zepp/Amazfit Native Sleep Algorithm — Flutter Integration

The reverse-engineered Zepp/Amazfit (Huami) on-device sleep-staging algorithm,
wired into this app as a selectable sleep-staging backend via `dart:ffi`. On an
Android arm64 device it runs **natively** (no emulation). Full RE/extraction
playbook: `../algorithms/algo_zepp/REVERSE_ENGINEERING.md`.

## ⚠ Known limitation (read first)
On **Whoop** data this algorithm only produces coarse output — mostly **Light**,
little/no Deep or REM. Reason: `libdataProcess.so` is a sleep/wake gate +
Viterbi smoother **over the band's firmware-computed deep/REM probabilities**
(algo-array bytes 5/6). Whoop doesn't give us those probs, and a single HR
value/min carries no HRV, so the lib can't separate Deep/REM itself. It is wired
here for completeness/architecture; for accurate 4-stage hypnograms the built-in
Dart stager (`engine/sleep_staging.dart`, a port of our 77% algo12) is better.
Toggle with `NightBuilder.useZeppBackend` (default `true`, auto-falls back to the
Dart stager when the native lib returns nothing / isn't Android).

## Native libraries (shipped in the APK)
`android/app/src/main/jniLibs/arm64-v8a/`:
| file | role |
|------|------|
| `libdataProcess.so` | **original** Huami/Zepp arm64 algorithm lib (bionic) — loads natively on Android, unmodified from the Zepp APK (`com.huami.watch.hmwatchmanager` 10.5.1). |
| `libzeppsleep.so`   | thin NDK-built C++ wrapper exposing the clean `zepp_run_sleep()` ABI; calls `DataProcess::initData/initHRData/processData/getData` directly and reads the per-minute hypnogram buffer. |
| `libc++_shared.so`  | NDK C++ STL the wrapper needs. |

Flutter auto-packages `jniLibs/`. (32-bit `armeabi-v7a` not built — add later if needed.)

## How it's built (Android NDK, on the RE server)
```bash
ND=/root/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin
cp /root/zepp_re/libs/lib/arm64-v8a/libdataProcess.so .
$ND/aarch64-linux-android24-clang++ -shared -fPIC -O2 -o libzeppsleep.so \
   zepp_arm.cpp -L. -ldataProcess -llog -Wl,--allow-shlib-undefined -Wl,-rpath,'$ORIGIN'
# verify: llvm-nm -D libzeppsleep.so | grep zepp_run_sleep   (NEEDED must be bionic libc.so, not libc.so.6)
```
Wrapper source: `/root/zepp_re/recompile/arm/zepp_arm.cpp`. To rebuild after a
Zepp update, re-extract per the playbook, drop the new `libdataProcess.so` in,
re-run the NDK command.

## Dart wiring
- `lib/services/zepp_sleep_ffi.dart` — `dart:ffi` binding. `ZeppSleepFfi.available`
  is true only on Android with the lib loadable; otherwise callers fall back.
  `ZeppSleepFfi.run(hrTarget, hrPrev, algoTarget, algoPrev, …)` → list of
  `{start, stop, mode}` (target-day minute indices).
- `lib/engine/zepp_staging.dart` — `stageNightZepp(records)`: builds the per-minute
  buffers from one night's `SensorRecord`s (median HR/min, activity from accel
  magnitude), calls the FFI, maps Zepp modes → app stage ints
  (5→Deep, 4→Light, 8→REM, 7→Awake) → `List<SleepSegment>`. Returns `[]` to signal
  fallback.
- `lib/engine/night_builder.dart` — uses `stageNightZepp` first (when
  `useZeppBackend`), else `stageNight`. The Google-Health sleep screen
  (`lib/ui/screens/gh_sleep_screen.dart`) renders the resulting `Night.segments`
  unchanged, so the new algo flows straight into the existing UI.

## ABI
```c
typedef struct { int start, stop, mode; } ZeppStage;  // mode 5=DEEP 4=LIGHT 8=REM 7=AWAKE 3=NONWEAR
int zepp_run_sleep(const uint8_t* hr_prev, const uint8_t* hr_target,        // 1440 each, 254=missing
                   const uint8_t* algo_prev, const uint8_t* algo_target, const uint8_t* algo_next, // 7*1440, byte1=activity
                   int gender,int height,int weight,int age,int goal,
                   ZeppStage* out, int max_out);   // returns segment count (0=midnight)
```
**Encoding note:** feed FULL-day HR (not just the sleep window) so the algorithm's
baseline normalization works — with mostly-missing HR it returns 0 segments.
