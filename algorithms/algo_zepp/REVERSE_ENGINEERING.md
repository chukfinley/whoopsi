# Zepp/Amazfit Sleep Algorithm — Reverse-Engineering & Re-Extraction Playbook

**Purpose:** reproduce the full extraction of Zepp's native sleep-staging + readiness algorithm
from scratch. Written so that **when Zepp ships an app/algorithm update, we can re-extract in
minutes** instead of rediscovering everything.

The algorithm is shipped as **native ARM64 C** inside the Zepp Android app — not cloud, not
firmware-only. It takes raw per-minute HR + activity and outputs sleep stages. This is the only
competitor whose sleep algo is extractable (Fitbit/Google = cloud, Garmin = firmware,
Fitiv = Health-Connect passthrough, Sleep Cycle = closed SDK).

---

## 0. TL;DR re-extraction checklist (on a Zepp update)

1. Download newest **Zepp** APK bundle (§1). Package `com.huami.watch.hmwatchmanager`.
2. Unpack `.apkm` → `base.apk` + `split_config.arm64_v8a.apk` (§2).
3. Pull `lib/arm64-v8a/libdataProcess.so` (+ `libreadiness.so`, `libHealthCare.so`) (§2).
4. `nm -D --defined-only libdataProcess.so` → **re-find the symbol addresses** (names are stable
   across updates, addresses shift). Key names in §4.
5. Re-run Ghidra headless decompile **by address** with `re_tools/DecompAddr.java` (§3).
6. `diff` the new decompiled C against the committed copy to see *what actually changed* in the
   algorithm — usually little. Re-port only the changed functions.
7. Re-run `extract_globals.py` + `build.sh` (§5). Re-validate against the dashboard (§6).

The hard one-time work (build harness, ghidra_defs.h, global extraction, SIMD rewrites) is done;
an update is mostly steps 4–6 + a diff.

---

## 1. Download the APK (Cloudflare blocks curl → use a real browser)

**App:** "Zepp" by Zepp Inc — package **`com.huami.watch.hmwatchmanager`**.
Do **not** use `com.huami.midong` ("Amazfit Health", stale 3.x Flutter app — wrong/old).

**apkmirror (primary):** `https://www.apkmirror.com/apk/zepp-inc/amazfit-watch/`
Both apkmirror and the pureapk/apkcombo CDNs sit behind **Cloudflare** — `curl` gets a
"Just a moment…" challenge. Drive a real Chromium via the **Playwright MCP** browser:

apkmirror click-path (extract each href from the page snapshot, then `browser_navigate` to it):
```
app page  →  <newest>-play-release/  →  …-android-apk-download/
          →  /download/?key=<k>      →  /wp-content/themes/APKMirror/download.php?id=<id>&key=<k>
```
The final navigate triggers a download into `/home/user/git/whoop/.playwright-mcp/…apkm`.

**apkcombo (fallback, CDN = download.pureapk.com):**
```
GET https://apkcombo.com/<slug>/com.huami.watch.hmwatchmanager/download/apk   # find xid in page JS
POST .../<xid>/dl  (form: package_name=…, version=)                            # returns variant links
#   links look like  apkcombo.com/d?u=<base64>  →  base64-decode → real download.pureapk.com URL
curl -s -e <referer> https://apkcombo.com/checkin                              # gives fp=&ip= to append
#   then browser_navigate to the pureapk URL (Cloudflare → needs real browser)
```

## 2. Unpack + locate the algorithm libs

```bash
unzip -o bundle.apkm -d unpacked          # .apkm/.xapk are just zips
#   → base.apk  +  split_config.arm64_v8a.apk  +  split_config.armeabi_v7a.apk
unzip -o unpacked/split_config.arm64_v8a.apk 'lib/arm64-v8a/*.so' -d libs
```
Algorithm libs (in the arm64 split):
| lib | what |
|-----|------|
| **`libdataProcess.so`** | **sleep staging** (`csRunSleepAlgo`, per-minute HR+activity → stages). Java side `com.xiaomi.hm.health.dataprocess.DataAnalysis`. |
| `libreadiness.so` | readiness/recovery + sleep score (`crRunReadinessAlgo`, `calculate_sleep_score`, `alg_physical_battery_process`). Java `com.huami.algorithm.readiness.ReadinessAlgorithm`. |
| `libHealthCare.so` | HRV (`getHRVRmssd/Score`), SpO2, sleep-breathing score. |

No TFLite/ONNX model is involved for sleep — it is pure C.

## 3. Decompile (Ghidra headless — learned gotchas)

**Java wrappers (jadx)** — gives the native-method signatures + data structs:
```bash
jadx --no-debug-info -j 12 -d jout base.apk
#  read jout/sources/com/xiaomi/hm/health/dataprocess/{DataAnalysis,HeartRateInfo,SleepInfo,StageSleep}.java
```

**Native .so (Ghidra 12.x):**
```bash
GH=<ghidra>/support/analyzeHeadless
$GH <proj_dir> ZeppRE -import libdataProcess.so -processor AARCH64:LE:64:v8A     # analyze
$GH <proj_dir> ZeppRE -process libdataProcess.so -noanalysis \
   -scriptPath re_tools -postScript DecompAddr.java                              # decompile
```
**Gotchas that cost hours — do not relearn them:**
- **Image base = `0x100000`.** Ghidra address = `0x100000 + file_offset`. `nm` gives file offsets.
- **Exported algo symbols are PLT thunks** (`R_AARCH64_JUMP_SLOT`). Decompiling them by *name*
  yields a 1-line `(*PTR_…)()` stub. You must decompile the **real address**: get it from
  `nm -D --defined-only libdataProcess.so | grep <name>` and decompile at `0x100000 + that`.
  `re_tools/DecompAddr.java` does this (createFunction at address, follows callees to depth 2).
- **Isolated `-scriptPath`.** Point it at a dir containing ONLY the `.java` Ghidra script. If it
  includes the 37k jadx-decompiled files, Ghidra tries to `javac` all of them → hangs.
- **Ghidra 12 dropped Jython.** Scripts must be **Java** GhidraScripts (or launch via PyGhidra).
  `re_tools/DecompAddr.java` + `DecompileFuncs.java` are committed here.
- **One project lock.** Don't run two headless jobs on the same project; remove `*.lock` if a
  job is killed (use a self-match-safe `pkill`, the pattern can match your own ssh shell).

## 4. Key symbols (re-find by name after an update — addresses are the *current* build's)

Sleep staging pipeline in `libdataProcess.so` (file offsets; add `0x100000` for Ghidra):
```
csRunSleepAlgo                       0x31408   # main staging entry, ~100KB
isCurrentMinuteSleepByHrAndActive    0x30124   # per-minute sleep/wake
coreAlgoForGetSleepTime              0x30824   # sleep-period detection
FUN_00135290 (internal)              0x35290   # staging core, 39KB (hard a64_TBL SIMD)
adjust_stage_{free,patr,segment_filter,qsort,result}     # post-processing
DataProcess::initData                0x3f594   # C++ — ingest user + algo arrays
DataProcess::initHRData              0x3f75c   # C++ — ingest HR
DataProcess::processData             0x3fb40   # C++ — runs algo; NORMALIZES HR (see spec)
DataProcess::getData                           # C++ — emit StageSleep list
```
After an update: `nm -D --defined-only libdataProcess.so` and grep these names — they are stable,
the offsets move. Feed the new offsets into `DecompAddr.java`.

## 5. Recompile to a usable native lib (no emulation on desktop)

Strategy = recompile the decompiled C into a clean native lib (Python `ctypes` + Flutter
`dart:ffi`). On **Android the original arm64 `.so` loads natively** (no recompile needed there).

Build harness lives on the RE server at `/root/zepp_re/recompile/` (commit it to the repo once
stable). Pieces:
- `ghidra_defs.h` — definitions for Ghidra macros (`CONCATxx`, `SUBxx`, `ZEXTxx`, `SEXTxx`,
  `CARRY/SCARRY/SBORROW`, `NEON_*`, odd-width types, `NAN`, `SQRT`). Standard canonical defs.
- `extract_globals.py` — dumps `.data/.bss → g_state[]` and `.rodata → g_rodata[]` from the `.so`
  so the ~97 `DAT_<hex>` globals resolve at their exact offsets (VA = Ghidra − 0x100000).
- `build.sh` → `libzeppsleep.so` (+ `test_ctypes.py`).
- SIMD notes: `csRunSleepAlgo` has **1** real SIMD block (scalarized). `FUN_00135290` has 2
  `a64_TBL` (table-permute) blocks → per-lane rewrite. CONCAT macros = float reassembly, gcc
  handles via the header.

## 6. Input / output format

Full spec: **`ZEPP_INPUT_SPEC.md`** (committed alongside this file). Summary:
- **Minute resolution, 1440 min/day, idx 0 = local midnight.**
- HR: 1 byte/min × 1440, unsigned bpm (valid 30–220, 254 = missing) → `initHRData(hr_prev, hr_target)`.
- "Algo" array: 7 bytes/min × 1440 = `[sportMode(126=blank), activity(accel 0–255), steps,
  reserved, sleepPosture, deepProb, remProb]`; 3 arrays prev/target/next day → `initData`.
- PersonInfo: gender, height(cm), weight(kg), age, goal — all int.
- ⚠ `processData` **normalizes/baseline-subtracts** HR before staging — feeding raw bpm straight
  into the inner functions is wrong; go through the `initData → processData` path.
- Output: `List<StageSleep{start,stop,mode}>`, inclusive minute idx. **mode: 5=DEEP, 4=LIGHT,
  8=REM, 7=AWAKE, 9=edit-awake, 3=NONWEAR, 128=separator.**
- Call order: `initData(0,person,10,a1,la1,a2,la2,a3,la3) → initHRData(hr1,l,hr2,l)
  → setRemDetectionStatus(0) → processData(0) → getData(0,SleepInfo,StepsInfo)`.

## 7. Using it in our stack

- **Python:** `algorithms/algo_zepp/zepp_ctypes.py` (set `ZEPP_SO_PATH=/abs/libzeppsleep.so`),
  `prep_whoop_to_zepp.py` (Whoop unified-DB → Zepp buffers), `run_zepp_dashboard.py`
  → `algorithms/zepp_dashboard.html` (Zepp stages vs Whoop ground truth, 10 nights).
- **Flutter:** bundle the lib, call via `dart:ffi`; on Android the original `.so` works natively.

## 8. Server artifacts (RE machine `root@claudecode`)

| path | contents |
|------|----------|
| `/root/zepp_re/libs/lib/arm64-v8a/` | extracted algo `.so` files |
| `/root/zepp_re/jout/` | jadx-decompiled Java (DataAnalysis wrappers, structs) |
| `/root/zepp_re/decomp2/` | Ghidra C of the sleep funcs (csRunSleepAlgo etc.) |
| `/root/zepp_re/recompile/` | build harness (ghidra_defs.h, extract_globals.py, build.sh, src/) |
| `/root/zepp_re/INPUT_SPEC.md` | input/output spec (copy committed here) |
| `/root/bevel/ghidra_12.1.2_PUBLIC/` | Ghidra install |
| `/root/zepp_re/jadx/` | jadx install |

Ghidra scripts are committed in `re_tools/`. The recompile harness should be copied into this
repo once the build stabilizes so the whole pipeline is reproducible from the repo alone.
