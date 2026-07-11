# ADDR_MAP — Amazfit Zepp on-device sleep algorithm (GTS2 NEWTON_W_4.4.1.1.fw)

Flash base 0x08000000. Functions pinned by defeating the PC-relative log-string blocker.

## How the blocker was defeated
- Byte-search for stored pointers to the log strings: **0 hits** (none stored in the 4 MB image).
- Ghidra MOVW/MOVT/ADR/LDR-literal scan after auto-analysis: **0 hits** — because Ghidra
  marked the algorithm code regions as DATA and never disassembled them (so no references existed).
- ROOT CAUSE: the log macro is `ADR.T1 r1, [fmt_string - 2]; movs r0,#level; bl <logger>`.
  Every format string is loaded with a **16-bit Thumb ADR (T1)** pointing 2 bytes before the
  printable text (a 2-byte log-tag prefix precedes each string).
- FIX: raw-byte scan for the Thumb ADR-T1 encoding `0xA000|(Rd<<8)|imm8` whose computed
  target = Align(PC+4,4)+imm8*4 lands within +/-4 of a target string. This found all 13 call sites.
  Then force-disassembled each containing function, created it, cleared the wrongly-set
  "no-return" flag on the logger (FUN_0800831c / thunk_EXT_FUN_000bba84 / 000bbc18) and decompiled.

## Logger primitives (shared)
- `FUN_0800831c(buf,0x20)`  — snprintf/stack buffer setup (was mis-flagged no-return)
- `thunk_EXT_FUN_000bba84`  — format helper
- `thunk_EXT_FUN_000bbc18(level, fmt_ptr, buf, ...)` — actual log emit (level 2 = DVL, 3 = hrv)

## Pinned functions (code entry points, flash addresses)

| Algorithm role | Function entry | Log string(s) it emits | String addr |
|----------------|----------------|------------------------|-------------|
| **HRV -> stress / stress_sleep** | `FUN_080cd402` | `hrv_stress,pos=%d,all=%d,act_l=%d,act_h=%d,ts=%d` ; `hrv_stress,hrv=%f,stress=%d,stress_sleep=%f` ; `hrv_stress,err=%d` | 0x080cd828 / 0x080cd87e+2 / 0x080cd8d0 |
| **DVL motion-feature orchestrator** | `FUN_0802396c` | `DVL Warning motion feature...` ; `...prev_feaCount/cur_feaCount` | 0x08023b50 / 0x08023b7c |
| **DVL per-epoch motion feature math** | `FUN_080f6750` | (called by FUN_0802396c; emits DVL Warning #3) | 0x080f68bc |
| **SleepDVLSwitch (enable/disable)** | `FUN_08023c50` | `SleepDVLSwitch : %d` | 0x08023ca0 |
| **AS auto-sleep state machine** | `FUN_08112c00` | `AS: enter sleep` / `AS: exit sleep1` / `AS: exit sleep2` | 0x08113078 / 0x08113030 / 0x08113064 |
| **AS set science-sleep switch/alg** | `FUN_0815b3bc` (+ `FUN_0815b424`) | `AS: set science sleep alg %d` / `AS: set/update science sleep switch %d` | 0x08113400 region |

## ADR call-site -> function map (raw-byte ADR scan result)
```
site 0x080cd4a2  ADR r1,[0x080cd828-... pos=]    -> FUN_080cd402  (hrv_stress)
site 0x080cd77a  ADR r1,[0x080cd880  hrv=]       -> FUN_080cd402
site 0x080cd7ec  ADR r1,[0x080cd8d0  err=]       -> FUN_080cd402
site 0x08023a10  ADR r1,[0x08023b50  DVL motion] -> FUN_0802396c  (DVL orchestrator)
site 0x08023a34  ADR r1,[0x08023b7c  feaCount]   -> FUN_0802396c
site 0x08023afc  ADR r1,[0x08023b7c  feaCount]   -> FUN_0802396c
site 0x08023c6a  ADR r1,[0x08023ca0  SleepDVL]   -> FUN_08023c50  (SleepDVLSwitch)
site 0x080f6826  ADR r1,[0x080f68bc  DVL Warn3]  -> FUN_080f6750  (motion feature math)
site 0x08112c76  ADR r1,[0x08113030  AS exit1]   -> FUN_08112c00  (AS state machine)
site 0x08112cec  ADR r1,[0x08113064  AS exit2]   -> FUN_08112c00
site 0x08112d0a  ADR r1,[0x08113078  AS enter]   -> FUN_08112c00
site 0x0815b3ee  ADR r1,[0x0815b400  AS set sci] -> FUN_0815b3bc  (AS set science sleep)
site 0x0815b446  ADR r1,[0x0815b464  AS set sci] -> FUN_0815b424
```

## alg_science_sleep_init — NOT pinned to code (honest gap)
The name string `alg_science_sleep_init` @ 0x082e1e63 is a **passive data label** inside a packed
descriptor+coefficient table (0x082e1d80..0x082e1f80). That table is never referenced by any
ADR / MOVW-MOVT / LDR-literal / stored pointer (verified by full-image scan), so the init
*function* cannot be reached from the name. However its **parameter block was fully extracted**
(see ALGO_DECOMP.md): u32 version=1, three float -1.0 markers, then 26 int16 model coefficients.
The science-sleep mode is gated/driven by the pinned AS functions (FUN_0815b3bc / FUN_08112c00).

## Cross-check
GTS2 and GTR2 (LISBON_W_6.4.1.1.fw) carry the **identical** 26 int16 science_sleep
coefficient block -> stable shared model.
