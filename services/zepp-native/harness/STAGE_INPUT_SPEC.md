# STAGE_INPUT_SPEC — how libdataProcess.so turns per-minute input bytes into sleep stages

Target: `apps/app/android/app/src/main/jniLibs/arm64-v8a/libdataProcess.so`
(arm64, stripped, BuildID 00e804de…). Ghidra 12.1.3, image base 0x100000.
**ghidra_addr = file_offset + 0x100000.** All addresses below are FILE offsets.

Everything here is decompiler-confirmed unless tagged *(inferred)*. The important
correction to prior notes is at the top of §Deep and §REM: **the deepProb and
remProb bytes are NOT read as per-minute stage probabilities by any sleep-staging
function.** Their real effect is decoded below.

---

## 0. The 7-byte input record and where each byte lands (read_data@0x3f418)

`read_data(this, dataItem* out, minuteFeatures* mf, uchar* rawIn, int size)` is
called 3× from `initData@0x3f594` (yesterday / today / next). Input stride = 7
bytes/min, output `dataItem` stride = 8 bytes/min.

Per-minute mapping (confirmed):

| input record byte | name (prior RE) | → dataItem offset | transform |
|---|---|---|---|
| [0] | sportMode/mode  | +0 (mode)      | copied; low-nibble specials (==6, ==0xa, 0x7e) |
| [0]>>4 &7 |          | +3             | `(mode>>4)&7` |
| [1] | activity        | +2 (activity)  | raw byte (or forced 20 in one edge case) |
| [2] | step            | +1             | raw byte **only if algoVersion(dp+0x20)==-1, else 0** |
| [3] | retain          | +4             | raw byte |
| [4] | posture         | **+5**         | raw byte |
| [5] | **deepProb**    | **+6**         | raw byte |
| [6] | **remProb**     | **+7**         | raw byte |

Evidence: the +4/+5/+6/+7 copies are the block at file 0x3f430–0x3f43c
(`pdVar7[1..4] = rawIn[min*7 + 3..6]`), guarded by `size-0x2760 < 0x5a0`
(0x2760 = 10080 = 1440×7). **So deepProb/remProb/posture only survive when the
"today" block you pass is ≈ one full day (1440 min, 10080 bytes).** If tSize is
not ~10080, these four bytes are left 0.

Value scale: **raw 0–255, no scaling, no clamp.** Downstream never rescales them.

---

## 1. Deep (mode 5)

**Direct answer: no sleep-staging function reads deepProb (dataItem+6) as a deep
probability.** An exhaustive disassembly scan of every `ldrb/ldrsb [reg,#6]` in
the binary shows dataItem+6 is read in exactly two sleep functions, both as part
of an *all-band-bytes-zero presence test*, never as a threshold:

- `findStartSleepAndWakeUp` @ 0x43e94 (`ldrb w13,[x11,#6]`) — inside
  `sum(rec+4,+5,+6,+7)==0` check.
- `coreAlgoForGetSleepTimeNewAlgo` @ 0x42940 (`ldrb w12,[x9,#6]`) — inside a
  cross-record `sum(...) == 0` nonwear-gap check.

(Other +6 reads at 0x5f000–0x64000 are the StepClass, not sleep.)

### Why deepProb=255 nonetheless made Deep appear — the real mechanism (algo switch)
`findStartSleepAndWakeUp@0x43b74` (called by `sleepAnalyze@0x491d8`) decides which
stager runs, via the flag `SleepClass+0x40`:

```
loop1 @ 0x43bf0: a minute counts as "empty" only if
   mode != 0x7e/0xfe  AND  rec+4==0 AND rec+5==0 AND rec+6==0 AND rec+7==0
if 2+ consecutive "empty" minutes  ->  this+0x40 = 0   (LEGACY HR-only path)
otherwise this+0x40 stays = DAT_0011b1f8 (nonzero)     (NEW-algo path)
```

- **this+0x40 == 0 (legacy):** staging done by `call_hr_algo_for_sleep@0x4d7a8`
  → `HeartRateClass::sleep_stage@0x4e6ac` → `deep_parts@0x5164c`. Deep comes only
  from HR *dips* in the per-minute HR vector (HeartRateClass+0x88). On real Whoop
  HR it almost never dips enough → **0% Deep**.
- **this+0x40 != 0 (new algo):** `updateResultWithCoreAlgo@0x43678` runs
  `csRunSleepAlgo` (file 0x31408) — a full HR+posture stager that DOES emit Deep.

So making any of rec+4/+5/+6/+7 nonzero on the night flips the pipeline out of
the legacy HR-only stager into `csRunSleepAlgo`, and that stager is what produces
Deep. deepProb=255 works as a **switch**, not as a deep value. *(mechanism
confirmed from the branch logic; that csRunSleepAlgo's Deep happens to hit ~82%
recall is the observed result, not a byte→stage rule.)*

### What csRunSleepAlgo actually reads per minute (confirmed by full disasm scan)
Its record is packed by `updateResultWithCoreAlgo` (stride 8): +0 mode, +1
activity, +2 stepbyte, **+3 real HR (from HR vector)**, +4 retain, +5 posture,
+6 deepProb, +7 remProb. csRunSleepAlgo's byte reads over its whole body:
- **posture (+5): 14 reads** (ldrb) — the dominant per-minute band signal.
- remProb (+7): **1 read, `ldrsb` (SIGNED)** at 0x33b98.
- retain (+4): 1 read.
- **deepProb (+6): 0 reads.**
Plus HR (+3) and many internal DAT_* thresholds. So in the smart path, Deep/Light
are driven by **HR (+3) + posture (+5)**, not by the deepProb byte.

**Deep recipe:** you cannot set a "deep byte". Two levers:
1. put the night on the smart stager — set any band byte nonzero densely enough
   that no 2 consecutive minutes are all-zero (e.g. `retain`=1 on every minute,
   input byte[3]=1), then
2. feed a realistic HR curve (+3) and posture (byte[4]) that dips/settles on true
   deep minutes. That is what csRunSleepAlgo keys on.

---

## 2. REM (mode 8) — why remProb=255 does nothing

**REM is never produced from the remProb byte.** Two REM producers exist, both
HR-variance based:

- **Legacy path:** `find_rem@0x4fb20` / `check_rem@0x4fa58`. Over a run of the HR
  vector it computes `mean` and `std`, threshold `T = mean + DAT_0011b2b0*std`,
  and marks REM where enough samples exceed T over a run ≥ `HeartRateClass+4`
  (min REM length). It writes mode **8** into the pair/label vectors
  (`*puVar14 = 8`, and again at 0x1508xx). Input driver = **HR pattern only**.
  This is the ~48% REM the harness already gets in `hr_stage`/legacy.
- **New path:** `csRunSleepAlgo` decides REM from its HR (+3) + posture (+5)
  feature tree (the `uVar56 = 8` branch at file ~0x33xxx guarded by float-feature
  comparisons), again not from the remProb byte value.

The remProb byte (+7) is touched exactly once, `ldrsb` at 0x33b98:
```
ldrb  w12,[x9]        ; mode
cmp   w12,#0x7e ; b.eq skip
ldrsb w12,[x9,#7]     ; remProb SIGN-EXTENDED
tbz   w12,#31, skip   ; skip unless remProb byte >= 0x80
```
It is read as a **signed** byte and only participates when byte ≥ 128; even then
it feeds a small correction counter, not a REM emission. So remProb=255 (signed
−1) enters that one branch but never sets mode 8. **This is why remProb=255
yields no REM.**

**REM recipe:** there is no rem byte. To get REM you must feed an **HR vector**
(via `initHRData`, dp HR path → HeartRateClass+0x88) whose values inside the sleep
window rise above `mean + k*std` (k = DAT_0011b2b0) over a run ≥ the min-REM
length (`HeartRateClass+4`). Elevated, variable HR segments during sleep → REM.

---

## 3. Awake (mode 7) — SleepClass::find_awake@0x48378

Runs from `sleepAnalyze@0x491d8` (file 0x4924a) **only when SleepClass+0x40==0
(legacy)**, and only over the detected sleep sections (`SleepClass+0x558` count;
starts/stops at +0xa8/+0xb0). If window detection found no sections, find_awake
marks nothing → 0% awake.

Per adjacent-minute pair (i, i+1), with `param_3` = algoVersion:

**algoVersion == -1 (ctor default, what the harness runs):**
```
awake(7) if  (dataItem[i+1].+2 + dataItem[i].+2) > 0x78   (activity sum > 120)
         or  (dataItem[i+1].+1 + dataItem[i].+1) > 0x32   (stepbyte sum > 50)
```
dataItem+2 = activity = **input byte[1]**; dataItem+1 = stepbyte = **input byte[2]**.

**algoVersion != -1:** additionally OR:
```
   minuteFeatures[i].+1 > 7                       (mf step count)
or minuteFeatures[i+1].+1 + minuteFeatures[i].+1 > 9
```
(evidence: file 0x483d0–0x48430). A run <10 fills the whole run with 7; a run ≥10
marks only the two endpoints.

**Why 0% awake now:** activity was globally scaled down (÷10 per ANALYSIS.md) so
the sleep window would even be detected; scaled activity never reaches sum>120.

**Awake recipe:** on the two consecutive minutes you want awake, set **input
byte[1] (activity) ≥ 61 each** (2-min sum > 120), OR **input byte[2] (step) ≥ 26
each** (sum > 50). Keep sleep-minute activity low so the window still forms. Do
NOT globally divide activity — keep genuine wake-minute activity high while sleep
minutes stay near 0.

---

## 4. Light (mode 4) and the pass-through

Light is the default fill: `sleep_stage@0x4e6ac` and `rem_light_parts@0x50054`
label non-deep/non-rem in-window minutes 4; `call_hr_algo_for_sleep@0x4d7a8` also
demotes too-short Deep runs (< `HeartRateClass+0x10`) back to 4 (file 0x4dd14+).
No input byte forces Light; it is what you get when neither the HR-deep nor the
HR-rem test fires. The final hypnogram nodes are built by
`getStageSleep@0x49cd0`, which just copies **dataItem+0 (mode)** into node.mode —
it does not read any prob byte. (mode codes: 5=Deep, 4=Light, 8=REM, 7=Awake,
3=nonwear, 0x7e/126=guard, 0x80/128=separator; 5/4/8 *inferred* pass-through,
7/3/128 confirmed.)

---

## 5. Recipe summary — to force stage X on minute i

| stage | lever that actually works | value | confirmed? |
|---|---|---|---|
| enable smart stager (needed for Deep) | any band byte nonzero, dense (no 2 consecutive all-zero min). Easiest: input **byte[3] (retain)=1** every minute | 1 | confirmed (branch @0x43bf0) |
| **Deep (5)** | smart stager ON + realistic **HR vector (initHRData)** low/settled on deep min + **byte[4] posture** low/stable | HR dip pattern | mechanism confirmed; exact posture/HR thresholds *inferred* (inside csRunSleepAlgo DAT_* tree) |
| **REM (8)** | **HR vector** elevated & variable in window (HR > mean + k·std over run ≥ min-len). No byte does this. | HR pattern | confirmed (find_rem@0x4fb20) |
| **Awake (7)** | **byte[1] (activity) ≥ 61** on min i and i+1 (2-min sum > 120), OR **byte[2] (step) ≥ 26** each (sum > 50) | ≥61 / ≥26 | confirmed (find_awake@0x48378, algoVer=-1) |
| Light (4) | default when neither deep nor rem fires | — | confirmed (fill) |

**Bytes that do NOT do what their name suggests:**
- `byte[5] deepProb (→dataItem+6)`: read by **zero** staging functions as a
  value. Only acts as a band-present switch (§1). *(confirmed by full disasm scan.)*
- `byte[6] remProb (→dataItem+7)`: read once, **signed**, only when ≥128, and it
  does not emit REM. Explains remProb=255 → no REM. *(confirmed @0x33b98.)*

**Net guidance for the harness:** stop treating byte[5]/byte[6] as deep/rem
probabilities. Drive Deep and REM through the **HR vector** (`initHRData`) plus
**posture (byte[4])**, flip the smart stager on with a dense nonzero band byte
(byte[3]=1 is enough), and drive Awake through **activity (byte[1])**. The Zepp
algorithm is HR/posture/activity-driven, not prob-byte-driven, on this build.
