# Bevel / Superset — Sleep Score (reverse-engineered)

App: `com.supersethealth.superset` v3.0.8, arm64 Mach-O, on-device compute.
Binary: `bevel/extracted/Payload/Superset.app/Superset`.
All constants below are **resolved from the binary** (instruction address quoted), not guessed.

---

## TL;DR — the formula

```
sleep_score = 100 * Σ_i ( weight_i * min(1, (ratio_i / target_i) ^ exp_i) ) / Σ_i weight_i
            clamped to [0, 100]   (Float32)
```

The 6 components are scored independently as `min(1, (ratio/target)^exp)`, weighted, and
normalized by the sum of the *active* weights. If a component has status `noData` it is
skipped (its weight drops out of both the numerator and the Σweight denominator). If the
total active weight is 0 the function returns the `.noData` sentinel.

| # | Component (enum order) | target | weight | exp | sub-score = min(1, (ratio/target)^exp) |
|---|------------------------|-------:|-------:|----:|---|
| 0 | asleepRatio            | 1.0    | 0.35   | 3   | `min(1,(asleepRatio/1.0)^3)` |
| 1 | heartRateDipPercentage | `T_dip`* | 0.20 | 2   | `min(1,(dip/T_dip)^2)` |
| 2 | remSleepRatio          | `T_rem`* (0.20 default) | 0.20 | 2 | `min(1,(rem/0.20)^2)` |
| 3 | deepSleepRatio         | `T_deep`* | 0.10 | 3   | `min(1,(deep/T_deep)^3)` |
| 4 | sleepEfficiency        | 0.97   | 0.075  | 15  | `min(1,(eff/0.97)^15)` |
| 5 | sleepContinuity        | 1.0    | 0.075  | 10  | `min(1,(cont/1.0)^10)` |

`*` targets 1/2/3 are **age/sex-adjusted** (function `0x1010c27d0`), see below.
Weights sum to **1.0** (0.35+0.20+0.20+0.10+0.075+0.075). Confidence **high** for the whole table.

---

## Where it lives

| Function | Role |
|----------|------|
| `0x1010d6330` | **The scorer.** Builds target/weight/exponent arrays, loops the 6 components, `pow`+clamp+weight, final `*100/Σw`, clamp [0,100]. |
| `0x1010c27d0` | Age/sex → `(T_dip, T_rem, T_deep)` target triple. |
| `0x1010d6598` | Per-component **status** (excellent/good/fair/poor/noData) from the same `(ratio/target)^exp`. |
| `0x1010c2bcc` | **NOT the 0-100 score** — this is the SleepCalculator.swift top-level that computes the *sleep-need / EnergyBank debt* (stores 5 floats at struct +0x74..+0x84). Also computes the raw heart-rate-dip term `dip = drop_ratio*0.02 + 1.0` (const `0.02`=`0x3ca3d70a` @ `0x1010c3360`) that feeds component 1's ratio. |
| `0x1010d2530`, `0x1010d2d38` | Helper metrics that produce some of the ratios (continuity / timing). See "Component inputs". |

---

## The scorer, instruction by instruction (`0x1010d6330`)

Array setup (`0x1010d63f0`–`0x1010d648c`):

- **TARGETS** array (base `sp+0xc8`, read with `ldr d2,[x24,k]`, `x24=sp+0xc8`):
  - slot0 = `1.0`  — `movz x8,0x3ff0,lsl 48` @ `0x1010d63fc`, `str [sp,0xc8]`
  - slot1,2,3 = `d0,d1,d2` returned by `0x1010c27d0` — `stp d0,d1,[sp,0xd0]` @ `0x1010d6404`, `str d2,[sp,0xe0]` @ `0x1010d6408`
    → slot1 = `T_dip`, slot2 = `T_rem`, slot3 = `T_deep`
  - slot4,5 = `(0.97, 1.0)` — `ldr q0,[0x104361360]` @ `0x1010d6410`, `stur [sp,0xe8]`
  - ⇒ **targets = [1.0, T_dip, T_rem, T_deep, 0.97, 1.0]**
- **WEIGHTS** array (base `sp+0x78`, read with `ldr d1,[x25,k]`, `x25=sp+0x78`):
  - `(0.35,0.20)` @ `0x104361370` → `sp+0x78`  (`0x1010d6414`/`0x6428`)
  - `(0.20,0.10)` @ `0x104361380` → `sp+0x88`  (`0x1010d6424`/`0x642c`)
  - `0.075` dup → `sp+0x98`  (`0x1010d6430`: `0x3333333333333333|0x3fb3<<48` = 0.075, @`0x1010d6434`)
  - ⇒ **weights = [0.35, 0.20, 0.20, 0.10, 0.075, 0.075]**
- **EXPONENTS** array (base `x0+0x20`, read with `ldr d1,[x21,k]` before `pow`, `x21=x0+0x20`):
  - `(3.0,2.0)` @ `0x10434c940` → `x0+0x20`  (`0x1010d6470`/`0x6478`)
  - `(2.0,3.0)` @ `0x104361390` → `x0+0x30`  (`0x1010d6480`)
  - `(15.0,10.0)` @ `0x1043613a0` → `x0+0x40`  (`0x1010d6488`)
  - ⇒ **exps = [3, 2, 2, 3, 15, 10]**

Per-component loop (`0x1010d64c4`–`0x1010d6518`), `i` = `x23`, `n`=`x22`:

```
status_byte = ldrb [x19],8            ; 0x1010d64d4
if status_byte == 1: continue         ; 0x1010d64d8 (skip noData component)
if i > 5: brk                         ; 0x1010d64e0 bounds guard (max 6)
ratio = (double) f32@[x8-4]           ; 0x1010d64e8/0x64ec
target= TARGETS[i]                    ; 0x1010d64f0  (ldr d2,[x24,i])
exp   = EXPONENTS[i]                  ; 0x1010d64f4  (ldr d1,[x21,i])
r     = ratio / target                ; 0x1010d64f8  (fdiv, =percentOfTarget)
s     = pow(r, exp)                   ; 0x1010d64fc
s     = min(1.0, s)                   ; 0x1010d6500/0x6504  (d10=1.0)
w     = WEIGHTS[i]                    ; 0x1010d6508  (ldr d1,[x25,i])
acc  += w * s                         ; 0x1010d650c/0x6510  (d8)
wsum += w                             ; 0x1010d6514         (d9)
```

`percentOfTarget` stored in each `SleepScoreComponentResult` = the `fdiv` value `ratio/target`.
The component `score` field = the clamped `pow` value `s`.

Final combine (`0x1010d651c`–`0x1010d655c`):

```
if (wsum <= 0) return .noData         ; 0x1010d6528  (b.ls -> returns 0x100000000)
score = (acc * 100.0) / wsum          ; 0x1010d652c (100.0=0x4059<<48) /0x6534 *,/0x6538 ÷
score = (Float32) score               ; 0x1010d653c fcvt
if (score > 100.0) score = 100.0      ; 0x1010d6540 (100.0=0x42c80000) /0x654c
if (score <= 0.0)  score = 0.0        ; 0x1010d6550/0x6558
return score
```

Clamp is **[0, 100]**, not [1, 100]. Confidence **high**.

---

## Age/sex-adjusted targets (`0x1010c27d0` → `(T_dip, T_rem, T_deep)`)

Branches on age thresholds 30/39/49/59 (`0x1e/0x27/0x31/0x3b`) and a sex bit.
Decoded brackets (values **high** confidence; exact sex-vs-bracket pairing **medium**):

| age      | T_dip (slot1) | T_rem (slot2) | T_deep (slot3) |
|----------|--------------:|--------------:|---------------:|
| < 30     | 0.15          | 0.20          | 0.30           |
| 30–39    | 0.14          | 0.20          | 0.29           |
| 40–49    | 0.13          | 0.20          | 0.28           |
| 50–59    | 0.12          | 0.20          | 0.27           |
| no age data (`0x1010c7bc8`) | 0.125 | 0.20 | 0.255 |

Key constants: `0.30`=`0x3fd3333333333333`, `0.15`=`0x3fc3333333333333` (@`0x1010c27dc`);
`0.29`@`0x1042b7c00`, `0.28`@`0x1042b9d98`, `0.14`@`0x1042cc6a8`, `0.13`@`0x1042cb498`,
`0.27`@`0x10430b0e0`, `0.12`@`0x1042cc6a0`; defaults `0.255`@`0x1043612f8`, `0.20`(REM)@`0x1042b8848`.
REM target is a constant 0.20 across all brackets.

---

## Status thresholds (`0x1010d6598`)

Applied to `score = (ratio/target)^exp` (Float32 path). Cutoffs @ `0x1010d6650`/`0x6660`/`0x6670`:

- `0x3f666666` = **0.90**
- `0x3f2b851f` = **0.67**
- `0x3eae147b` = **0.34**

| score range            | status     |
|------------------------|------------|
| `> 0.90`               | excellent  |
| `0.67 < s ≤ 0.90`      | good       |
| `0.34 < s ≤ 0.67`      | fair       |
| `0 < s ≤ 0.34`         | poor       |
| (zero weight / missing)| noData     |

Cutoff values **high** confidence; the precise enum-tag → label binding **medium**.

---

## Component inputs (the `ratio_i` values)

The scorer consumes pre-computed ratios. Their provenance:

- **asleepRatio** (target 1.0): total asleep / time-in-bed (or asleep / sleep-need). ratio→1 is ideal. *med*.
- **heartRateDipPercentage** (target T_dip): nocturnal HR dip vs resting; raw term in `0x1010c2bcc`
  is `dip = drop_ratio*0.02 + 1.0` (const 0.02 @ `0x1010c3360`). *med*.
- **remSleepRatio** (target 0.20): REM time / total sleep. *high* (target const 0.20).
- **deepSleepRatio** (target T_deep): deep (SWS) time / total sleep. *high* (target).
- **sleepEfficiency** (target 0.97, exp 15): asleep / in-bed. The very high exponent 15 makes this
  a steep gate — only efficiencies near 0.97 score well. *high* (target/exp).
- **sleepContinuity** (target 1.0, exp 10): a fragmentation/consolidation ratio in roughly [0,1].
  Helper `0x1010d2d38` computes a Gini-style dispersion over per-day sleep-segment boundary positions:
  `cont% = (Σ_x [x(x-1) + (n-x)(n-x-1)]) / (n(n-1)) / 1440 * 100`
  (consts -1.0, 1440=min/day @`0x1010d5b98`, 100 @`0x1010d5ba8`). Exact `x` semantics (boundary
  minute-of-day vs epoch index) **medium/ambiguous**.

Helper `0x1010d2530` computes an exponentially-weighted timing-deficit:
`Σ_i [(bucketDur_i − param1*3600)/60] * exp((i−14)*0.3)` (consts 0.3, 3600, 60, -7 offsets) — a
circadian/recency-weighted deviation from a target duration (`param1` in hours). Feeds the
duration/timing inputs. **medium**.

---

## Confidence summary

| Part | Confidence |
|------|-----------|
| Final combination `100*Σ(w*min(1,(r/t)^e))/Σw`, clamp [0,100] | **high** |
| Weights [0.35,0.2,0.2,0.1,0.075,0.075] | **high** |
| Exponents [3,2,2,3,15,10] | **high** |
| Targets [1.0, T_dip, 0.20, T_deep, 0.97, 1.0] | **high** |
| Age/sex target values | **high** (pairing med) |
| Status cutoffs 0.90/0.67/0.34 | **high** |
| What each `ratio_i` is computed from (sub-helpers) | **medium** |
| sleepContinuity `x` units, helper 0x1010d2530 stage mapping | **low/medium** |
