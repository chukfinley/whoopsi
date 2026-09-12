# zepp-native — run the ORIGINAL Zepp algorithms in Python, via emulation

Runs Zepp/Huami's **original arm64 shared libraries** (not a reimplementation)
under `qemu-aarch64`, and exposes them through a Python API + HTTP service. The
point: settle "what does Zepp's real algorithm output on our raw band data"
by executing the actual vendor binary, and compare it to Whoop ground truth and
our own `algo12`.

Legal separation: **no vendor binary is committed here.** `fetch/` contains only
a script that downloads the Zepp APK and extracts the `.so` at deploy time. Same
for the Android bionic runtime (pulled from an AOSP system image) and qemu.

## How it works

```
x86 Python  --(binary blob via temp files)-->  qemu-aarch64  -->  zeppd (arm64/bionic)
                                                                     |  dlopen + dlsym
                                                                     v
                                              libdataProcess.so / libreadiness.so (ORIGINAL)
```

- `harness/zeppd.cpp` — a small aarch64/bionic executable (built with the Android
  NDK). It `dlopen`s the vendor `.so` and calls the algorithm functions by their
  C++-mangled symbols. No JVM, no vendor headers. One op per process.
- `bridge/zepp_native.py` — the x86 Python class that runs `zeppd` under qemu and
  marshals little-endian blobs in/out.
- `api/` — FastAPI service wrapping the bridge.
- `web/` — comparison dashboard (native Zepp vs Whoop GT vs algo12).
- `fetch/` — the deploy-time asset fetcher (APK .so + bionic + qemu).

## Ops (extensible registry in `zeppd.cpp`)

| op | vendor path | notes |
|----|-------------|-------|
| `info` | dlsym probe | reports which algo symbols resolved for the fetched `.so` set |
| `hr_stage` | `HeartRateClass::sleep_stage(dataItem*, vector<double>& hr, ...)` | low-level stager on a known sleep window. Faithful for light/REM; ~53% 4-stage on Whoop data |
| `sleep_full` | `DataProcess::{initData,initHRData,processData,getData}` | full app pipeline incl. HR baseline normalization; reads per-minute modes from `dataItem` buf (`dp+0x08`) + segment list (`SleepInfo+0xb0`) |

Add an algorithm = add one dispatch entry in `zeppd.cpp` (e.g. recovery via
`libreadiness.so` `crRunReadinessAlgo`, HRV via `libHealthCare.so` `getHRVScore`).

## Key finding (re-confirmed by running the ORIGINAL binary, 2026-08-23)

Zepp's phone library cannot 4-stage Whoop HR data well. `sleep_full` (the true app
path) degenerates to mostly `mode 0`/Light because Zepp's Deep/REM intelligence
lives in **band firmware** (PPG→HRV→prob bytes 5/6 of the algo record), which
Whoop never provides. `hr_stage` on a known window is the best the phone lib does
(~53% 4-stage, Light+REM only). This matches prior static RE — now proven
dynamically by executing the real code, not a decompiled port. Our `algo12`
(76.9%) remains the better stager; Zepp's **recovery** (libreadiness, r≈0.70) is
the stronger Zepp result and the next op to wire natively.

## Interop patch (important, deploy path)

The pinned build's pristine `libdataProcess.so` contains one function that
null-derefs under our qemu/bionic emulation (there is no real Android runtime
behind it). It is not part of the staging math. `fetch/fetch_assets.py` neuters
it to an immediate `RET` after extraction (file offset `0x29e1c`,
`fd7bbca9` → `c0035fd6`), which makes the lib runnable and reproduces the
reverse-engineered build byte-for-byte (validated: 52.7% 4-stage, unchanged).
The patch is guarded (only touches the exact pinned bytes) and idempotent. A
version bump requires re-finding the site — that is why the APK is pinned to
`10.5.1-play`. Without the patch, `hr_stage`/`sleep_full` SIGSEGV.

## Build the harness (dev)

```bash
bash harness/build.sh          # needs Android NDK (auto-found in ~/Android/Sdk/ndk)
```

## Runtime assets (NOT committed — fetched)

```
assets/qemu/extracted/usr/bin/qemu-aarch64-static   # from qemu-user-static .deb
assets/sysroot/system/bin/linker64                  # bionic loader
assets/sysroot/system/lib64/{libc,libm,libdl,liblog,libc++}.so
assets/libs/libdataProcess.so                       # from Zepp APK
assets/libs/libc++_shared.so                         # from NDK (harness dep)
```

### Reproduce the bionic sysroot by hand (what `fetch/` automates)

```bash
# 1. arm64 system image (bionic source), no root needed:
sdkmanager "system-images;android-34;google_apis;arm64-v8a"
# 2. system.img is a GPT->super->ext4 nest; unpack with 7z, read with debugfs:
7z e system.img 1.super.img && 7z e 1.super.img system.img          # -> inner ext4
debugfs -R "dump /system/apex/com.android.runtime.apex runtime.apex" system.img
7z e runtime.apex apex_payload.img                                    # -> ext4 with bionic
debugfs -R "dump /bin/linker64 linker64" apex_payload.img
debugfs -R "dump /lib64/bionic/libc.so libc.so" apex_payload.img     # + libm.so, libdl.so
debugfs -R "dump /system/lib64/liblog.so liblog.so" system.img       # + libc++.so
# lay out under assets/sysroot/{system/bin,system/lib64,apex/com.android.runtime/...}
```

## Run

```bash
export ZEPP_QEMU=$PWD/assets/qemu/extracted/usr/bin/qemu-aarch64-static
export ZEPP_SYSROOT=$PWD/assets/sysroot
export ZEPP_LIBDIR=$PWD/assets/libs
export ZEPP_HARNESS=$PWD/harness/zeppd
python3 bridge/zepp_native.py        # prints info() — which algos are live
```

## Run on a real phone instead of qemu

The harness is an arm64 bionic binary, so it also runs on a USB-connected Android
phone — no emulation, no sysroot:

```bash
ZEPP_TRANSPORT=adb python3 bridge/zepp_native.py          # pushes nothing, just runs
ZEPP_TRANSPORT=adb python3 eval/run_device_eval.py        # full eval on the phone
```

`ZeppNative.push_assets()` stages `zeppd` + the vendor `.so` in `/data/local/tmp/zepp`.
Verified 2026-09-13: per-night results are identical to the qemu run (52.7 % window-locked).
For an app-side runner see `apps/zepp-kt` (Kotlin + JNI, same libraries).

## Env vars

`ZEPP_QEMU`, `ZEPP_SYSROOT`, `ZEPP_LIBDIR`, `ZEPP_HARNESS` — see `bridge/zepp_native.py`.
`ZEPP_TRANSPORT` (`qemu` | `adb`), `ZEPP_DEVICE_DIR` — phone transport.
