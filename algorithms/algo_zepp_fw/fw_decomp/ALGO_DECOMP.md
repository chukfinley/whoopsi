# ALGO_DECOMP — Reconstructed Zepp on-device sleep/stress pipeline
Source: Amazfit GTS2 `NEWTON_W_4.4.1.1.fw` (cross-checked vs GTR2 `LISBON_W_6.4.1.1.fw`).
All function/constant addresses are flash (0x08000000 base). Decompiled C in `decomp_*.c`.

## 0. Overview
Three cooperating modules, all driven once per processing epoch (~1 minute / 60 s):
1. **hrv_stress** (`FUN_080cd402`) — turns PPG beat-interval buffer -> HRV -> stress + stress_sleep.
2. **DVL motion features** (`FUN_0802396c` orchestrator + `FUN_080f6750` math, gated by
   `FUN_08023c50` SleepDVLSwitch) — turns the accel buffer -> activity-low/high counts +
   per-epoch motion variance + averaged 4-axis motion.
3. **AS auto-sleep state machine** (`FUN_08112c00`, config via `FUN_0815b3bc`) — consumes the above
   flags + time, decides asleep/awake and emits per-epoch stage code + deep/REM markers.

The 26-int16 "science_sleep" coefficient block (extracted below) is the compact classifier model;
the AS machine writes the stage codes (0/1/2/3) that get RLE-packed and shipped to the phone.

---

## 1. hrv_stress  (FUN_080cd402)  — HRV -> stress -> stress_sleep
State struct ptr at `_DAT_080cd7fc` = RAM 0x200038a0. Inputs on stack: a float buffer of
beat-to-beat values starting at `&stack0x00000010` (PPG-derived RR/peak intervals), with
counts `bStack0000000c` (= total/all samples) and `bStack0000000d` (= valid/pos samples).

### 1a. activity-position log (the act_l/act_h feed)
Emits `hrv_stress,pos=%d,all=%d,act_l=%d,act_h=%d,ts=%d` (fmt @0x080cd828). So the HRV module
is handed the activity counts from the DVL module — confirming HRV and motion are fused per epoch.

### 1b. beat-interval artifact rejection (the inner loops)
- Gate to run the model: `valid <= all/2` is rejected; runs only when enough valid beats, and when
  `(all - valid) + 1 < 3` AND `valid > 0x14 (=20)` — i.e. needs >=20 valid beats and <=2 dropouts.
- Scans the last up-to-0x32 (=50) samples (`if (0x32 < all) start = all-50`).
- Finds runs of >=5 consecutive same-sign samples; for each run computes the local mean,
  multiplies by `fRam080cd85c = 0.2`, then per-sample compares `mean*7.0 <= sample*10.0`
  (i.e. ratio test sample/mean >= 0.7) and **negates** outliers (`*p = -sample`) — a sign-coded
  artifact/ectopic-beat filter on the RR series.

### 1c. HRV value -> stress (the formula, with concrete constants)
HRV is held as `*(float*)(state+8)`. When valid:
```
hrv   = state[8]                          // float HRV metric (RR-variability, RMSSD-like)
x     = some_float(hrv)                    // FUN_08009020/080a9750/08008cd8 float pipeline
x     = clamp(x, >= 1.0, <= _DAT_080cd870=99)
stress_raw = (x / fRam080cd87c) * 25.0 - 6.25      // fRam080cd87c = 40.0
           = x * 0.625 - 6.25
stress = clamp(stress_raw, 1 .. 99)
```
Constants (verified in flash):
- `fRam080cd878 = 100.0` (hrv_base, used as `100 - hrv` term before the divide)
- `fRam080cd87c = 40.0`  (stress divisor)  -> slope 25/40 = 0.625
- offset `-6.25`,  clamp [1, 99] (`_DAT_080cd870 = _DAT_080cd874 = 99.0`)
- output stored as a byte `state[1]`, accumulated `*(short*)(state+6) += state[1]`, count `state[0]++`.

So **stress = clamp( ((100 - HRV)/40)*25 - 6.25 , 1, 99 )** (linear inverse-HRV mapping).
Emits `hrv_stress,hrv=%f,stress=%d,stress_sleep=%f` (@0x080cd8b0/0x080cd87e). The third field
`stress_sleep` is the same stress value re-scaled while the AS machine reports "asleep".
Error path emits `hrv_stress,err=%d` with code 1 (no/zero HRV reset) or 2 (insufficient data).

---

## 2. DVL motion features
### 2a. SleepDVLSwitch (FUN_08023c50) — enable/disable
`SleepDVLSwitch : %d` (@0x08023ca0). Sets enable flag `state[9]=param`. On enable==1 it inits the
sub-state (`func_0x08023bd0`) and resets the still-counters at `state+0x2c` / `state+0x30` to 0.

### 2b. orchestrator (FUN_0802396c)
State ptr `_DAT_08023b4c`. Runs only if `state[9]` (enabled). Reads phase `state[0x40]`:
- ==2: flush previous epoch (`func_0x080e5650`, clears `state[0x10]`).
- ==3: zero an output triple {uStack_44, uStack_40, fStack_3c} and call **FUN_080f6750** to fill it.
  If `fStack_3c==0` it logs DVL warnings (`0x08023b50`, prev/cur feaCount `0x08023b7c`).
- On segment count `state[0x38]==3` (a full 3-segment epoch) it writes **7 outputs** to
  `_DAT_08023bc8`:
  - [0..2] = the 3 motion features (act_l count, act_h count, variance accumulator)
  - [3..6] = four motion channels averaged over two buffers: `(bufA[i]+bufB[i]) / 6.0`
    (buffers at `state+0x34` and `state+0x3c`; /6 = normalize over 6 sub-segments).
  Then rotates buffers (copies 4 words `+0x3c` -> `+0x34`, refills with `uRam08023bcc`).

### 2c. per-epoch motion math (FUN_080f6750)  — the act_l / act_h feature generator
State ptr `_DAT_080f68a8` (RAM 0x20003b30), accel buffer `_DAT_080f68b0` (RAM 0x20044128).
Runs when `state[4]==5` (5 samples ready). Let N = `state[5]` (sample count, here 5):
```
mean   = state[0x24] / N                       // running activity mean
for each of N samples s in accel_buf:
    d = |s - mean|                             // abs deviation (sign-coded via fpscr flags)
    accel_buf[i] = d
    if d > _DAT_080f68b4 (=560): act_high_flag = 1     // act_h threshold = 560
    if d > _DAT_080f68b8 (=20):  act_low_flag  = 1     // act_l threshold = 20
    sumsq += d*d
state[3] = act_high_flag ; state[2] = act_low_flag
variance = sqrt-ish( sumsq / (N-1) )           // FUN_080aafda = sqrtf
state[0x28] += variance                         // accumulated motion variance
state[4]++ ; reset; state[0x24] = 0
// still-counters (consecutive low-motion epochs):
state[0x2c] = act_low_flag ? 0 : state[0x2c] + 1.0
state[0x30] = act_high_flag? 0 : state[0x30] + 1.0
param_1[0]=state[0x2c]; param_1[1]=state[0x30]; param_1[2]=state[0x28]  // -> the 3 features
```
Concrete thresholds (flash): **act_l_thresh = 20.0** (`_DAT_080f68b8`),
**act_h_thresh = 560.0** (`_DAT_080f68b4`). Window = N samples/epoch (N=5 here),
3 segments -> 1 reported epoch. Features emitted: consecutive-still count (low), consecutive-still
count (high), and cumulative motion variance.

---

## 3. AS auto-sleep state machine  (FUN_08112c00)
Inputs: `param_1` = current time in **seconds** (`uStack_44 = param_1/0x3c=/60` -> minutes,
`uStack_2c`), `param_2` = a flag (smart-wakeup / nap?). State struct via `_DAT_08113028` (pbVar2)
and output struct via `_DAT_08113114` (puVar3). It reads many bit-flags by the Thumb idiom
`(int)((uint)flag << k) < 0` (= test bit (31-k)).

### 3a. gating preconditions
- Worn/charging/contact checks: `FUN_080f7a1c` (on-wrist), `FUN_080f7d8c(0x10/0x1000)` (charging),
  `FUN_080fefb8` / `FUN_080ff8c4` (activity/sport in progress), `FUN_080d3294` (sleep mode on),
  `FUN_080ff8a8(0x10)`, `FUN_08119e74`. If a sport/charge condition holds -> not-sleep branch.

### 3b. enter / exit timers (concrete minute thresholds)
Time comparisons against the epoch counter (`param_1`, seconds) and state timestamps:
- `state[+0x1c] + 0x1e (=30) <= now`  — 30-min window for enter-sleep candidate
- `state[+0x1c] + 0x19 (=25) <= now`  — 25-min secondary
- `state[+0x2c] + 0x32 (=50) <= now`  — 50-min exit/confirm window (x2 sites)
- `state[+0x20] + 0x1e (=30) <= now`  — 30-min in earlier check
- modulo gate `minutes == k*(minutes/k)` ("every k minutes", k from `state[3]` / `state[9]`).

### 3c. stage / transition outputs
Writes stage codes into the output struct `puVar3` (= `_DAT_08113114`):
- `*(puVar3+2)` and `*(puVar3+10)` get **0, 1, 2, or 3** (the per-epoch stage / sub-stage codes).
- `*(puVar3+7)=3`, `*(puVar3+9)= short/byte ratio` (`(uint16)puVar3[1] / puVar3[6]` = mean over count).
- Transition handlers (these emit the AS log lines):
  - `FUN_080ebd20` / `FUN_080ea2dc` — enter/exit sleep1 (state code path, `AS: exit sleep1`)
  - `FUN_080ebd5c` — main stage-set (writes 0/1/2/3 then logs)
  - `FUN_080ebd7c` — exit/confirm (`AS: exit sleep2`)
  - `FUN_080ea404` / `FUN_080ea470` — periodic asleep tick.
- "Awake-in-sleep" handling: stage code 3 + `FUN_081776c4` / nap path `FUN_081a6bc4`.

### 3d. set-science-sleep switch (FUN_0815b3bc)
`AS: set science sleep alg %d`. `if (((switch ^ 1) & (param!=0)) == 0) FUN_0814ff10(); else
FUN_0815b3b0();` — toggles the "science sleep" (REM-capable) staging mode vs the basic mode,
guarded by global `_DAT_0815b3fc`.

---

## 4. science_sleep model coefficients  (extracted, identical GTS2==GTR2)
Descriptor block right after the `alg_science_sleep_init` name string (GTS2 @0x082e1e7c):
```
u32  version           = 1
f32  marker[3]         = -1.0, -1.0, -1.0          // (sentinels / unused-feature markers)
int16 coeff[26]        = 797, -797, 641, 395, -481, 28, -309, -495, 674, -1084,
                         -90, 452, 115, -1, 696, 322, 675, -72, -141, 32,
                         -128, -188, -166, -255, -169, 188
```
Shape (26 values) is consistent with a small fixed-point linear/decision model over the
per-epoch feature vector (HRV/stress, act_l, act_h, motion variance, still-counts + their
deltas/lags). The leading symmetric pair (+797 / -797) reads like a primary feature weight and
its negated counterpart (one-vs-rest style), with the remaining int16 as per-feature weights /
thresholds. Exact feature ordering would need the init/load function, which is unreachable from
the data label (see gap below). The phone lib only RLE-decodes this output (confirmed earlier),
so this band-side block IS the staging model.

---

## 5. Concrete numbers summary
| Quantity | Value | Source |
|---|---|---|
| epoch length | 60 s (param/60 -> minutes) | FUN_08112c00 |
| stress formula | clamp(((100-HRV)/40)*25 - 6.25, 1, 99) | FUN_080cd402, fRam080cd878/87c |
| stress clamp | [1, 99] | _DAT_080cd870/874 = 99 |
| RR artifact run length | >= 5 consecutive | FUN_080cd402 |
| RR ratio outlier test | sample/mean >= 0.7 (mean*7 <= sample*10) | FUN_080cd402 |
| min valid beats to score | > 20, <= 2 dropouts | FUN_080cd402 |
| activity mean multiplier | 0.2 | fRam080cd85c |
| act_l threshold | 20.0 | _DAT_080f68b8 |
| act_h threshold | 560.0 | _DAT_080f68b4 |
| motion epoch normalize | /6.0 (6 sub-segments) | FUN_0802396c |
| motion segments/epoch | 3 (state[0x38]==3) | FUN_0802396c |
| enter-sleep window | 30 / 25 min | FUN_08112c00 |
| exit-sleep window | 50 min | FUN_08112c00 |
| stage codes emitted | 0,1,2,3 | FUN_08112c00 -> puVar3+2/+10 |
| science_sleep model | 26x int16 (above) + ver=1 + 3x -1.0 | 0x082e1e7c |

## 6. Remaining gaps (honest)
- `alg_science_sleep_init` function body NOT pinned: its name is a passive table label with zero
  code references in the whole image. The model *coefficients* are fully extracted; the exact
  feature->coefficient ordering is inferred, not proven.
- HRV metric type: the code stores one float "HRV" (`state+8`) computed by a float pipeline
  (FUN_08009020/080a9750/08008cd8); strongly consistent with RR-variability (RMSSD-like) given the
  beat-interval input and the `hrv=%f` log, but the exact estimator (RMSSD vs SDNN vs pNN) is in
  those leaf float routines and was not decompiled to formula level.
- Several `FUN_0800831c` tail calls are the log/stack-guard epilogue; they were un-flagged as
  no-return to recover full bodies, but a couple of deeply-nested AS branches still show
  "Subroutine does not return" cosmetic warnings (logic intact).
