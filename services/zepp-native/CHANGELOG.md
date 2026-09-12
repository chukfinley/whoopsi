# Changelog — zepp-native

## 2026-09-13 — run it on the phone (arm64, no emulation) + Kotlin app

The same vendor libraries now run natively on the USB-connected arm64 phone, and a
Kotlin app (`apps/zepp-kt`) wraps them for the Flutter port.

### Added
- `bridge/zepp_native.py`: `ZEPP_TRANSPORT=adb` runs `zeppd` on the phone
  (`push_assets()` stages harness + libs in `/data/local/tmp/zepp`). Everything else
  in the bridge is unchanged, so `eval/` scripts work on either transport.
- `eval/run_device_eval.py` — the eval with a configurable output file.
- `eval/export_nights.py` — exports nights as the JSON the Kotlin app consumes
  (base64 per-minute buffers, local midnight epoch + DST-correct UTC offset, Whoop's
  sleep window and hypnogram).
- `apps/zepp-kt` — Kotlin/NDK harness app: JNI bridge, runtime lib download, sleep
  score via `libreadiness.calculate_sleep_score`, per-night UI and an HTTP API on 8787.

### Measured (85 nights, phone)
- window-locked `HeartRateClass::sleep_stage`: **52.7 %** 4-stage, kappa 0.19 —
  identical per night to the qemu run, so runner and emulation agree exactly.
- full `DataProcess` pipeline: 40.1 %, and its own window detection misses the sleep
  onset by a median of ~460 min on Whoop data.
- `algo12` stays the better stager at 76.9 %.

### Fixed
- **The "time jump".** Two independent offsets: `SleepInfo.startSleep/stopSleep` are
  target-midnight relative (negative = evening before) while the minute buffer starts
  at the previous midnight — adding the buffer base shifted nights by a full day; and
  `algorithms/algo_zepp/prep_*.py` used a fixed UTC+1, which moves every CEST night by
  60 min. Now `ZoneInfo("Europe/Berlin")`.
- `APPLogPrintf` (0x29e1c) segfaults on a real phone too, not only under qemu — the
  guarded neuter patch is therefore part of the Android path as well.

## 2026-08-23 — initial build: run Zepp's original algorithm in Python via emulation

Goal (from Jack): stop reimplementing Zepp's algorithm and instead RUN the
original vendor binary, expose it through a Python API, feed raw band data, and
compare in a web UI — hosted as our own Docker container whose only shipped code
is a fetcher that downloads the APK/.so at deploy time (legal separation).

### Built
- **Emulation stack** (all assembled without root):
  - `qemu-aarch64-static` extracted from the Ubuntu `.deb` (no install).
  - Android **bionic sysroot** (linker64 + libc/libm/libdl/liblog/libc++)
    extracted from a Google arm64 system image via `7z` + `debugfs` (nested
    GPT → super → ext4 → runtime APEX). No loop-mount, no root.
  - `harness/zeppd.cpp` — an aarch64/bionic executable (NDK-built) that
    `dlopen`s the ORIGINAL `libdataProcess.so` and calls its C++-mangled symbols.
    No JVM, no vendor headers. Extensible op registry.
- **Ops**: `info` (symbol probe), `hr_stage` (`HeartRateClass::sleep_stage`),
  `sleep_full` (full `DataProcess::{initData,initHRData,processData,getData}`
  pipeline; reads per-minute modes from the `dataItem` buffer @dp+0x08 and the
  hypnogram linked list @SleepInfo+0xb0 — struct layout recovered via Ghidra,
  see `harness/SLEEPINFO_LAYOUT.md`).
- **Python bridge** `bridge/zepp_native.py` (x86 → qemu → zeppd).
- **API** `api/app.py` (FastAPI): `/health`, `/algos`, `POST /sleep`,
  `POST /recovery`, `/compare-data`, `/` (UI).
- **Recovery** `bridge/zepp_recovery.py` — faithful port of `libreadiness.so`
  weakest-link fusion (HRV+RHR[+sleep]); native libreadiness op = future extension.
- **Web UI** `web/index.html` — native Zepp vs Whoop GT hypnograms + live-run.
- **Fetcher** `fetch/fetch_assets.py` — downloads qemu + bionic + Zepp .so at
  deploy time (nothing vendor committed).
- **Docker** multi-stage (NDK builder → slim runtime); assets fetched at start.

### Result (76 nights with sensor + Whoop deep-dive GT)
- `hr_stage`  4-stage accuracy **52.7%**, `sleep_full` **49.8%** — vs algo12 **76.9%**.
- Confirmed **by running the real binary** (not a decompiled port): Zepp's phone
  library cannot 4-stage Whoop HR data. Deep/REM depend on band-firmware PPG/HRV
  probability bytes (algo record bytes 5/6) that Whoop never provides, so the
  phone lib stays coarse (Light/REM only for `hr_stage`; mostly Light for the
  full pipeline). This independently reproduces the prior static-RE verdict.
- **Recovery** is the stronger Zepp result (ported formula r≈0.70 vs Whoop);
  wiring the native `libreadiness.so` op is the next extension.

### Deploy-path fix (same day)
- The pinned Zepp 10.5.1 APK on APKMirror ships a **pristine** `libdataProcess.so`
  that differs from the earlier RE base by exactly **4 bytes** at `.text` offset
  `0x29e1c`: the RE base had that function neutered to `RET`, the pristine build
  has a normal prologue. The pristine function null-derefs under emulation →
  `hr_stage`/`sleep_full` SIGSEGV. `fetch_assets.py` now re-applies the neuter
  patch after extraction (guarded, idempotent); patched == RE base byte-for-byte.
- Verified the whole stack in the Docker container: `docker run` → `/health`,
  `/algos` (13/16 symbols), `POST /sleep` runs the real algo via qemu inside the
  container and returns deep/light/rem.

### Accuracy investigation — the effect (same day, 2 decompile agents + ~10 experiments)
Goal: get a near-perfect hypnogram from Whoop data via the Zepp system.
Honest numbers (77 nights, algo12 OUT-OF-FOLD probs = no leakage, real binary via qemu):

| mode | acc | κ | deep | rem | awake |
|---|--:|--:|--:|--:|--:|
| Zepp own (HR+activity) | 49.8% | 0.01 | 3% | 0% | 0% |
| Zepp + Whoop deep-signal (byte5 switch) | **62.1%** | 0.32 | **69%** | 0% | 0% |
| Hybrid (Zepp deep/light + algo12 REM/Awake) | 69.4% | 0.54 | 58% | 87% | 59% |
| algo12 (ours) | 74.8–76.9% | 0.61 | 80% | 67% | 74% |

Findings (full detail in `ANALYSIS.md`, decompile in `harness/STAGE_INPUT_SPEC.md`):
- Per-minute HR does NOT separate Deep/Light in Whoop data (deep-HR ≈ light-HR).
  Only real HRV separates (SD1 AUC 0.81); raw wrist RMSSD is artifact-inverted.
- On this build the Zepp stager is HR/posture/activity-driven, NOT prob-byte-driven.
  byte5 is a *switch* that routes to the smart stager (`csRunSleepAlgo`), not a deep
  probability. REM = in-code HR-variance; Awake needs activity≥61/2min — but high
  activity breaks sleep-window detection (Catch-22). So REM/Awake can't be injected
  and pure Zepp caps ~62%.
- **Conclusion:** no more Zepp binaries or the official band would help. The
  near-perfect result already exists: **algo12 (76.9%, all stages ≥73%)** — deploy
  that. Routing our probs through Zepp only degrades them. This system's value = it
  runs the real algo, measures any input variant vs GT, and delivers the effect
  deep 3%→69% / 49.8%→62.1% as a cross-check.
- Reproduce: `eval/run_eval_enhanced.py` → `web/compare_data.json` → dashboard (4 modes).

### Notes
- `assets/` (fetched binaries), `web/compare_data.json` + `web/*.png` (personal
  sleep data), and `harness/zeppd` (built) are gitignored.
