# SleepInfo / DataProcess layout — libdataProcess.so (arm64, Zepp/Huami)

Recovered from `apps/app/android/app/src/main/jniLibs/arm64-v8a/libdataProcess.so`
(BuildID 00e804de...). All facts below are decompiler-confirmed (Ghidra 12.1.3,
image base 0x100000) unless marked *inferred*. Ghidra addr = file offset + 0x100000.

Key functions analyzed:
- `DataProcess::getData(SleepInfo&, StepsInfo&)`        @ file 0x3feb0 / ghidra 0x13feb0
- `DataProcess::getSleepData(SleepInfo&)`               @ 0x3fd00 / 0x13fd00
- `fill_result(JNIEnv*, jobject, jobject)`              @ 0x291bc / 0x1291bc  (JNI writer)
- `DataProcess::processData()`                          @ 0x3fb40 / 0x13fb40
- `DataProcess::processSleepData()`                     @ 0x3fc4c / 0x13fc4c
- `DataProcess::DataProcess()` (ctor)                   @ 0x3f280 / 0x13f280
- `DataProcess::initData(...)`                          @ 0x3f594 / 0x13f594
- `SleepClass::getStageSleep(dataItem*,int,int,int)`    @ 0x49cd0 / 0x149cd0
- `SleepClass::createStageNode(StageSleep_t**,int,int,int)` @ 0x4ccf4
- `SleepClass::sleep_data_process(...)`                 @ 0x4a810

---

## 1. The important part: the hypnogram is a LINKED LIST, not a std::vector

The prior assumption (`std::vector<StageSleep>` = 3 begin/end/cap pointers) is WRONG for
this build. The sleep-stage segments are a singly-linked list of 32-byte `StageSleep_t`
nodes. `SleepInfo` holds the HEAD POINTER of that list, copied straight out of the
`DataProcess`/`SleepClass` object by `getData`/`getSleepData`.

### StageSleep_t node — 32 bytes (allocated by `MY_CALLOCA(0x20,1)`)  [confirmed]
Confirmed in `createStageNode` and both branches of `getStageSleep`.

| byte off | C type          | meaning                                              |
|----------|-----------------|------------------------------------------------------|
| 0x00     | int32           | `start`  (minute index; +param_3 base offset)        |
| 0x04     | int32           | `stop`   (minute index, exclusive/last)              |
| 0x08     | int32           | `mode`   (stage code — see §6; raw per-minute byte)  |
| 0x0c     | int32           | unused / padding (written 0 sometimes, ignore)       |
| 0x10     | StageSleep_t*   | `tail` — pointer to last node, list bookkeeping only |
| 0x18     | StageSleep_t*   | **`next`** — walk the list with this                 |

Node stride = 0x20. Field order for the consumer is `{start, stop, mode}` as three
int32 at 0x00/0x04/0x08. `fill_result` reads them exactly this way and passes them to
Java `StageSleep.setInfos(III)` in that order:
`n[0]=start, n[1]=stop, n[2]=mode`, then advances `n = *(void**)(n + 0x18)`.  [confirmed]

Walk it in C:
```c
for (void* n = *(void**)((char*)sleepinfo + 0xb0); n; n = *(void**)((char*)n + 0x18)) {
    int start = ((int*)n)[0];
    int stop  = ((int*)n)[1];
    int mode  = ((int*)n)[2];
}
```

### Where the head pointer lives inside SleepInfo  [confirmed]
`getData`/`getSleepData` copy two list heads out of the DataProcess object:
- `SleepInfo + 0xb0`  = `DataProcess + 0x1238`  = `SleepClass + 0xb50`  → **PRIMARY hypnogram**
- `SleepInfo + 0xb8`  = `DataProcess + 0x1240`  = `SleepClass + 0xb58`  → secondary list

In `sleep_data_process`:
- `SleepClass+0xb50 = getStageSleep(dataItem*, start, stop, 0)`  — the per-minute stage
  list built by scanning the `dataItem` array byte-by-byte between `m_start_sleep`
  (`SleepClass+0x54`) and `m_stop_sleep` (`SleepClass+0x58`). One node per run of equal
  stage bytes. **This is the hypnogram you want (light/deep/rem/awake per minute).**
- `SleepClass+0xb58 = getStageSleep(..., 1)` — the "section/inbed" variant (uses the
  section list at `SleepClass+0x558`); set only conditionally, else 0. Secondary.

So: **read the hypnogram from `SleepInfo + 0xb0`.**

### Alternative: read modes directly from the dataItem array  [confirmed]
`getStageSleep(...,0)` proves the per-minute mode byte lives at **byte offset 0 of each
8-byte `dataItem`** (`if (dataItem[i*8+8] != dataItem[i*8])` → new segment; `mode =
(uint)(byte)dataItem[i*8]`). The on-device `dataItem` stride is 8 bytes, mode byte at +0.
If the harness fills / owns the `dataItem` buffer (`DataProcess+0x8`), it can read modes
directly at `buf[i*8]` for i in `[m_start_sleep, m_stop_sleep]` without walking the list.

---

## 2. SleepInfo scalar fields  [confirmed via getData + its APPLogPrintf format strings]

Offsets are byte offsets into `SleepInfo`. Types int32 unless noted. Source field is the
`DataProcess`/`SleepClass` member it is copied from.

| off  | type       | meaning                                            | source            |
|------|------------|----------------------------------------------------|-------------------|
| 0x00 | int32      | flag/mode (day-sleep or band flag; gates branch)   | this+0x728        |
| 0x04 | int32      | (pair lo, from 8-byte copy of this+0x6ec)          | this+0x6ec        |
| 0x08 | int32      | (pair hi)                                          | this+0x6f0        |
| 0x0c | int32x2    | copied 8 bytes                                     | this+0x6f8        |
| 0x14 | int32x2    | copied 8 bytes                                     | this+0x700        |
| 0x1c | int32      | (copied from this+0x708)                           | this+0x708        |
| 0x20 | int32      | status/flag                                        | this+0x730        |
| 0x24 | int32      | **startSleep** index (minutes; −1440 if no y-day)  | m_start_sleep 0x73c |
| 0x28 | int32      | **stopSleep** index (minutes)                      | m_stop_sleep 0x740 |
| 0x2c | int32      | **totalSleepCnt** (total sleep minutes)            | computed          |
| 0x30 | int32      | **minutesOfRem**                                   | computed          |
| 0x34 | int32      | **minutesOfNonRem** (deep+light)                   | m_total_nrem 0x748 |
| 0x38 | int32      | **REM count** (Rcount)                             | m_result.Rcount 0x125c |
| 0x3c | int32      | **awakeCount**                                     | this+0xc44 (clamped ≥0) |
| 0x40 | int32      | (this+0x74c)                                       | 0x74c             |
| 0x44 | int32      | second awake-ish count (this+0xc48, clamped ≥0)    | 0xc48             |
| 0x48 | int32      | (this+0x750)                                       | 0x750             |
| 0x4c | int32x2    | 8 bytes, byte-reversed (NEON_rev64) from this+0x1274 | 0x1274          |
| 0x54 | int32      | (this+0x6f4)                                        | 0x6f4             |
| 0x58 | int32x2    | copied (this+0xca8)                                 | 0xca8             |
| 0x60 | int32x2    | copied (this+0xcb0)                                 | 0xcb0             |
| 0x68 | int32x2    | copied (this+0xcb8)                                 | 0xcb8             |
| 0x70 | int32x2    | copied (this+0xcc0)                                 | 0xcc0             |
| 0x78 | int32x2    | copied (this+0xcc8)                                 | 0xcc8             |
| 0x80 | int32x2    | copied (this+0xcd0)                                 | 0xcd0             |
| 0x88 | int32x2    | copied (this+0xcd8)                                 | 0xcd8             |
| 0x90 | double     | (int)this+0xce0, as double                          | 0xce0             |
| 0x98 | double     | (int)(this+0xce0 or 0xce8 dep. on field@0x00)       | 0xce0/0xce8       |
| 0xa0 | double     | round(this+0x1280)+0.5 → int as double              | 0x1280            |
| 0xa8 | int32      | (this+0x1288)                                       | 0x1288            |
| 0xac | int32      | (this+0xd40)                                        | 0xd40             |
| 0xb0 | StageSleep_t* | **PRIMARY hypnogram list head**                  | this+0x1238       |
| 0xb8 | StageSleep_t* | secondary stage list head                        | this+0x1240       |
| 0xc0 | int32x2    | copied (this+0x1248)                                 | 0x1248            |
| 0xc8 | int32x2    | copied (this+0xc68)                                 | 0xc68             |
| 0xd0 | int32      | **deviceID**                                        | this+0x1290       |

`sizeof(SleepInfo)` = highest write is 0xd0 (+4) → **0xd4; round to 0xd8 (216 bytes)**.
*Recommendation:* allocate **256 bytes zeroed** to be safe. *(size inferred from max
member offset; struct is passed by reference so over-allocating is harmless.)*

Note: `getSleepData(SleepInfo&)` writes the SAME sleep fields as `getData` (it is
`getData` minus the StepsInfo half). Use `getSleepData` for sleep-only.

---

## 3. StepsInfo  [confirmed via getData second arg]

`getData`'s `param_2` (StepsInfo&) is zero-filled then written up to offset 0x98 (+8).
`sizeof(StepsInfo)` ≈ **0xa0 (160 bytes)**. Fields are step/activity summaries
(status@0x00, walktime@0x28, steps/distance/calorie doubles at 0x50/0x58/0x60/0x68/
0x70/0x78/0x80, etc.). Not required for the hypnogram; allocate 0xa0 zeroed. *(inferred
from max member offset.)*

---

## 4. DataProcess  [ctor + operator new confirmed]

- `sizeof(DataProcess)` = **0x1348 (4936 bytes)** — confirmed: the JNI `initData` does
  `mov w0, #0x1348 ; bl _Znwm` (0x2a640) then calls the ctor. The global
  `mDataProcess` (bss, 8 bytes) is a POINTER to this heap object, not the object.
- Sub-objects (ctor): `StepClass` @ +0x28, `SleepClass` @ +0x6e8, `ShoesClass` @ +0x12a8.
- Members used by the pipeline:
  - +0x08  dataItem* buffer (8 bytes/minute)          [set by initData]
  - +0x10  minuteFeatures* buffer (3 bytes/minute)     [set by initData; only if +0x20 != -1]
  - +0x18  total minute count (= days * 1440)          [set by initData]
  - +0x1c  today data size (tDataSize)                 [set by initData]
  - +0x20  algo-version value (ctor default = -1 = 0xffffffff) [setAlgoVersionValue]
  - +0x734 = 1 when yData empty (no yesterday)
  - +0x738 = 1 when nData empty
  - +0x1238 / +0x1240 stage-list heads (see §1)
  - +0x1340 PersonInfo*                                [set by initData]

---

## 5. Recommended C++ call recipe (no JVM)

Two paths. Path A uses the vendor preprocessing (`initData` decodes raw band bytes).
Path B bypasses `read_data` by filling the `dataItem` buffer yourself.

### Path A — full vendor pipeline (needs raw band-encoded input + PersonInfo)
```c
void* dp = malloc(0x1348); memset(dp, 0, 0x1348);
((void(*)(void*))dlsym(h,"_ZN11DataProcessC1Ev"))(dp);                 // ctor
// optional: setAlgoVersionValue / setBandType / setRemDetectionStatus(1) ...
// initData(PersonInfo*, stepsInterval, yData, ySize, tData, tSize, nData, nSize)
((void(*)(void*,void*,int,uint8_t*,int,uint8_t*,int,uint8_t*,int))
   dlsym(h,"_ZN11DataProcess8initDataEP10PersonInfoiPhiS2_iS2_i"))
   (dp, personInfo, stepsInterval, yData,ySize, tData,tSize, nData,nSize);
((void(*)(void*))dlsym(h,"_ZN11DataProcess16processSleepDataEv"))(dp); // run staging
void* sleepinfo = malloc(256); memset(sleepinfo, 0, 256);
((void(*)(void*,void*))dlsym(h,"_ZN11DataProcess12getSleepDataER9SleepInfo"))(dp, sleepinfo);
// walk *(void**)(sleepinfo+0xb0) with next at +0x18  (see §1)
```
`tSize` (today) must be > 0 and `stepsInterval` > 0 or `initData` bails. Minute counts
are multiples of 0x5a0 (1440). `processData()` also runs the step pipeline; use
`processSleepData()` for sleep only. Then `getData`/`getSleepData` copies the list head
into SleepInfo+0xb0. **`getData` does NOT build the list — it only copies the head that
`processSleepData` already produced.**

### Path B — bypass read_data (fill dataItem buffer directly) *(recommended for the harness)*
The remaining unknown for Path A is `read_data`'s raw input encoding. To skip it: after
the ctor, set the DataProcess members `processSleepData` reads, point +0x08 at your own
`dataItem` buffer, then call `processSleepData` + `getSleepData`. `dataItem` is 8 bytes;
per-minute mode/stage byte at +0 (see §1, and the existing `op_hr_stage` harness which
uses `di[i*8]=mode, di[i*8+2]=activity`). Set: +0x08=buf, +0x10=0, +0x18=count,
+0x1c=today, +0x20=-1, +0x1340=PersonInfo*. This mirrors what the current `zeppd`
harness already does at a lower level with `HeartRateClass::sleep_stage`.

---

## 6. Stage `mode` code meanings

Prior RE mapping: 5=DEEP, 4=LIGHT, 8=REM, 7=AWAKE, 9=edit-awake, 3=nonwear,
128=separator.

Confirmed in THIS binary:
- **7 = AWAKE** — `getStageSleep(...,1)` uses `'\a'` (7) as the awake fill.       [confirmed]
- **128 = separator** — `-0x80` (0x80 = 128) used as the between-section separator. [confirmed]
- **3 = nonwear** — `processData` sets `__s[i] = 3` where raw byte == 3 and node != 0x7e. [confirmed]
- **5=DEEP / 4=LIGHT / 8=REM** — not literal-checked inside these three functions; they
  are produced upstream by the stager (`HeartRateClass::sleep_stage` / `sleepAnalyze`)
  and pass through `getStageSleep` unchanged into `node.mode`. Mapping is consistent with
  the pass-through behaviour but is *inferred here*, not re-proven from constants.       [inferred]
- 9 (edit-awake) / 0x7e=126: 126 appears as a guard value in `processData`; 9 not seen
  in these functions. *(inferred / unverified here.)*

No discrepancies found with the prior mapping.

---

## Confidence summary
- StageSleep_t node layout (0x00 start / 0x04 stop / 0x08 mode / 0x18 next, 32 bytes): **confirmed**.
- Hypnogram head at SleepInfo+0xb0 (primary) and +0xb8 (secondary): **confirmed**.
- dataItem 8-byte stride, mode byte at +0: **confirmed**.
- sizeof(DataProcess)=0x1348: **confirmed** (operator new immediate).
- sizeof(SleepInfo)≈0xd8, sizeof(StepsInfo)≈0xa0: **inferred** from max member offsets.
- Scalar SleepInfo field meanings (start/stop/rem/nonrem/counts/deviceID): **confirmed**
  by the APPLogPrintf format strings inside getData; the remaining copied 8-byte blobs
  are structurally located but semantically **inferred**.
- Call order ctor → initData → processSleepData → getSleepData: **confirmed**.
- Stage codes 7/128/3: **confirmed**; 5/4/8/9: **inferred** (pass-through).
