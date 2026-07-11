# Zepp/Huami `libdataProcess.so` Sleep-Staging Algorithm — INPUT/OUTPUT SPEC

Reverse-engineered from `libs/lib/arm64-v8a/libdataProcess.so` + jadx Java
(`jout/sources/com/xiaomi/hm/health/dataprocess/`). All time resolution is
**1 sample / minute, 1440 minutes/day, index 0 = local midnight**.

Native entry points (file offsets in the .so, image base 0x100000):
- `Java_..._initData`   @ 0x2a584  → `DataProcess::initData(PersonInfo*,int,uchar*,int,uchar*,int,uchar*,int)` @ 0x3f594
- `Java_..._initHRData` @ 0x2a968  → `DataProcess::initHRData(uchar*,int,uchar*,int)` @ 0x3f75c
- `Java_..._processData`@ 0x2ac78  → `DataProcess::processData()` @ 0x3fb40
- `Java_..._getData`    → `fill_result(env, sleepInfo, stepsInfo)` (PLT thunk, body internal)
- (shoes variant: `initShoesData` @ 0x403b8, `processShoesData` @ 0x4056c)

Java method signatures (`DataAnalysis.java`):
```
initData(int analysisType, UserInfo u, int len1, byte[] a1, int len1b,
         byte[] a2, int len2, byte[] a3, int len3)
initHRData(byte[] hr1, int len1, byte[] hr2, int len2)
processData(int analysisType)
getData(int analysisType, SleepInfo out, StepsInfo out)
```
Canonical driver = `DataAnalysis.dataInit(...)` + `dataProcess(...)`:
```
initData(0, userInfo, 10, prevDayAlgo, prevLen, todayAlgo, todayLen, nextDayAlgo, nextLen);
initHRData(prevDayHR, prevHRLen, todayHR, todayHRLen);
setRemDetectionStatus(0); processData(0);
getData(0, sleepInfo, stepsInfo);   // analysisType 0 = MILI band, 1 = shoes
```
`DataAnalysis.java:dataInit` lines 30-71; `dataProcess` lines 95-118.

---

## 1. The three `byte[]` arrays passed to `initData`  (a1 / a2 / a3)

Each is the **per-minute "algo" record stream** for one calendar day, built by
`DaySportData.getAlgoBinaryData()` → `getAlgo8BinaryData()`. They are the
**previous day (a1), the target day (a2), and the next day (a3)**. a2 is
mandatory (`dataInit` returns early if `daySportData2 == null`); a1/a3 may be
null/0-length. They give the algo a ±1 day context window so sleep crossing
midnight is handled.

### Per-minute record = **7 bytes**, 1440 records/day (array length = 1440*7 = 10080)
`DaySportData.getAlgo8BinaryData()` (DaySportData.java:202-216):
```java
byte[] bArr = new byte[this.datas.size() * 7];
int i16 = i15 * 7;
bArr[i16]   = (byte) sportData.getSportMode();          // off 0
bArr[i16+1] = (byte) sportData.getActivity();           // off 1
bArr[i16+2] = (byte) sportData.getStep();               // off 2
bArr[i16+3] = (byte) sportData.getRetain();             // off 3
bArr[i16+4] = (byte) sportData.getSleepPostureAndProb();// off 4
bArr[i16+5] = (byte) sportData.getSleepProbDeep();      // off 5
bArr[i16+6] = (byte) sportData.getSleepProbRem();       // off 6
```
NOTE: HR is **NOT** in this array (the 8-byte on-device format has HR at off 3;
the *algo* format drops HR and is 7 bytes — HR is supplied separately via
`initHRData`). The internal per-minute struct the algo builds is 8 bytes
(byte0=validity&3, byte1=HR, byte3=activity); these 7 input bytes + the HR byte
feed it.

### Byte layout (per minute), values from `SportData` / `DataConstant`
| off | field | meaning | range / encoding |
|----:|-------|---------|------------------|
| 0 | sportMode | activity/sleep mode tag | see MODE table below; **126 (0x7E) = BLANK/no data** (`DataConstant.BLANK_MODE`/`SENSORHUB_MODE`); default-filled minute = `new SportData(i,126,0,0)` |
| 1 | activity | accelerometer activity / motion level | unsigned 0..255 (read back as `&0xFF`); 0 = none. (`SENSORHUB_ACTIVITY = -1 = 0xFF` sentinel) |
| 2 | step | step count this minute | unsigned 0..255 (clamped/overflow-merged in `add()`) |
| 3 | retain | reserved | usually 0 |
| 4 | sleepPostureAndProb | posture + prob nibble (on-device computed) | 0 if none |
| 5 | sleepProbDeep | device deep-sleep probability | 0 if none |
| 6 | sleepProbRem | device REM probability | 0 if none |

MODE codes (`DataConstant.java`): SLIENT=0, WALKING=1, RUNNING=2, NONWEAR=3,
REM=4, NREM=5, CHARGING=6, ONBED=7, DREAM=8, SLP_USER=9, USER=100,
BLANK/SENSORHUB=126. For a hand-built buffer with no on-device staging, set
off0=126(blank) or 0, off1=activity, off2=steps, off3..6=0; the algo derives
stages from HR+activity.

`len1` arg = **10** in the canonical call (`initData(0,u,10,...)`). This is a
fixed constant (NOT a length of a1 in bytes — the real byte length of a1 is the
*next* int, `i16`). Pass 10. Real array byte-lengths are passed in the
`len1b/len2/len3` slots.

---

## 2. `initHRData` — two `byte[]` arrays (hr1 / hr2)

Built by `DaySportData.getBinaryHRDataOrigin()` (DaySportData.java:248-255):
```java
byte[] bArr = new byte[this.datas.size()];      // 1440 bytes
bArr[i15] = (byte) this.datas.get(i15).getHR(); // 1 byte / minute
```
- **hr1 = previous-day HR, hr2 = target-day HR** (matches a1/a2). `dataInit`
  passes `daySportData.getBinaryHRDataOrigin()` (prev) and
  `daySportData2.getBinaryHRDataOrigin()` (today). 1 byte per minute, 1440 bytes/day.
- **1 byte = 1 HR sample/minute**, unsigned bpm.
- Missing/invalid HR encoding (`HeartRateInfo.java`):
  - `254 (0xFE) = NO_HR_VALUE` (not measured this minute) — default for filled minutes (`SportData.hr` inits to 254).
  - `255 (0xFF) = HR_EMPTY_VALUE`.
  - `0 = HR_NOT_GET_VALUE`.
  - **Valid HR range: 29 < bpm < 221** (`isHRValueValid: i<221 && i>29`).
- If today's HR array is null, `dataInit` passes len=0 and the algo treats HR as absent.

---

## 3. `UserInfo` → native `PersonInfo` (20-byte struct, 0x14)

Java `UserInfo.java` fields + defaults:
| Java field | type | default |
|-----------|------|---------|
| gender | int | 1 |
| height | int | (cm) |
| weight | float | 65.0 |
| goal | int | (step goal) |
| age | int | 28 |

The JNI reads them by name+signature and writes a packed `PersonInfo`
(`Java_..._initData.c`):
- `GetFieldID("goal","I")`, `("gender","I")`, `("weight","F")`, `("height","I")`, `("age","I")`.
- PersonInfo struct write order (operator_new(0x14)):
  | off | field | from | type | note |
  |----:|-------|------|------|------|
  | 0x00 | gender | gender | int | |
  | 0x04 | height | height | int | cm |
  | 0x08 | weight | weight | int | **float cast to int** (`(int)GetFloatField`) |
  | 0x0C | age | age | int | |
  | 0x10 | goal | goal | int | daily step goal |
- Verified by native log: `"PersonInfo==={gender:%d,height:%d,weight:%d,goals:%d}"`.

Genders: 1 used as default (Mifit convention: 1=male, 0=female; `getRealCal`
uses `gender==1` → male BMR +5 branch, else −161).

---

## 4. `dayBeginTime` / the int params — meaning & units

There is **no Unix-time `dayBeginTime` argument**. The first `int` of `initData`
is the **analysisType**, not a timestamp:
- JNI `initData.c`: `param_3==0` → `DataProcess::initData` (MILI band);
  `param_3==1` → `DataProcess::initShoesData`; else logs `"wrong analysis type"`.
- Same for `processData(int)` and `getData(int,...)`: 0 = sleep/band, 1 = shoes/steps.

Time base is **implicit by array position**: every record/HR byte index `i`
= minute `i` after **local midnight** of that day (index 0..1439). The day's
calendar date comes from `DaySportData.sportDay` on the Java side, applied at
output via `SleepInfo.updateDateAsIndex(date,i)` = `midnight + i minutes`
(SleepInfo.java:173-182). `start`/`stop` in StageSleep are these minute indices
(can be 0..1439 for the day, or +1440 for "next day" continuation —
`startIdx = i15 + 1440`, SleepInfo.java:563).

---

## 5. OUTPUT — `getData` fills `SleepInfo` + `List<StageSleep>`

Native `fill_result` calls `SleepInfo.setInfos(...)` (SleepInfo.java:526-553):
```
setInfos(startIdx, onBedIdx, stopIdx, offBedIdx, minRem, minNonRem,
         sleepCount, awakeCount, awakeNum, usrStart, usrEnd, nosleepReason,
         hasSleep, ArrayList<StageSleep> stageSleep,
         ArrayList<StageSleep> stageSleep_all, statusCode)
```
plus duration accumulators (`minutesOfRem`,`minutesOfNonRem`,`dreamTime`,`noWear`).
`statusCode`: 0=SUCCESS, 1=STEP_MALLOC_FAIL, 2=SLEEP_MALLOC_FAIL, 3=FLASH_ERROR.

Each `StageSleep` (StageSleep.java) = `{int start, int stop, int mode}` via
`setInfos(start, stop, mode)`. `start`/`stop` = inclusive minute indices from
midnight. The hypnogram is the ordered `stageSleep` list.

### `mode` integer → sleep stage  (CANONICAL: enum `com.huami.sleep.service.SleepMode`)
The integer values are **counter-intuitive vs. the DataConstant names** (Huami
mislabels): trust THIS table, not the MODE_* names.
| mode int | STAGE | DataConstant name | SleepInfo accumulator |
|---------:|-------|-------------------|-----------------------|
| 5 | **DEEP** | MODE_NREM | `uDp` → `minutesOfNonRem` (JSON "dp") |
| 4 | **LIGHT** | MODE_REM | `uLt` → `minutesOfRem` (JSON "lt") |
| 8 | **REM** | MODE_DREAM | `uDt` → `dreamTime` (JSON "dt") |
| 7 | **AWAKE** (on-bed, awake during sleep) | MODE_ONBED | falls to awake count `uWk`/`uWc` |
| 9 | **EDIT / awake** (user-edited segment) | MODE_SLP_USER | `us` (also treated as awake) |
| 3 | **NONWEAR** | MODE_NONWEAR | `noWear` |
| 128 | **SLEEP_BLANK** (section separator, skip) | SLP_SECTION_INTERVAL | skipped (`SleepInfo.java:143 mode != 128`) |

Proof: enum `g42/z.java` (SleepMode): DEEP=5, LIGHT=4, REM=8, AWAKE=7, EDIT=9,
SLEEP_BLANK=128, NO_WEAR=3. Corroborated by SleepInfo.java:882-900 accumulator
branch (`i55==5→uDp`, `==4→uLt`, `==8→uDt`, `==3→noWear`, else→uWk) and chart UI
`StageSleepView.java:175-178/245` (y-bands deep/light/rem/awake) +
`DaySleepChartViewModel.java:529-543`.

**Decoder mapping:** `3→nonwear, 4→LIGHT, 5→DEEP, 7→AWAKE, 8→REM, 9→awake(edit), 128→skip`.

---

## Minimal call recipe (hand-built buffers)
1. Build `PersonInfo`: 20 bytes LE: [gender:i32][height_cm:i32][weight_kg:i32][age:i32][step_goal:i32].
2. For the target day build `a2` = 1440×7 bytes: per minute
   `[mode=126][activity 0-255][steps 0-255][0][0][0][0]`.
   Optionally a1/a3 for prev/next day (else pass null,0).
3. Build `hr2` = 1440 bytes, 1 bpm/minute (29<v<221 valid, 254=missing).
   Optionally hr1 for prev day.
4. `initData(0, person, 10, a1, len_a1, a2, len_a2, a3, len_a3)`
   `initHRData(hr1, len_hr1, hr2, len_hr2)`
   `setRemDetectionStatus(0)`  (optional)
   `processData(0)`
   `getData(0, sleepInfo, stepsInfo)`
5. Read `sleepInfo.getStageSleep()` → list of `{start,stop,mode}`, map mode per table.
