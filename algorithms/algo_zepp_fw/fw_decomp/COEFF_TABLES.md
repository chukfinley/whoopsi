# Embedded Model-Coefficient Tables — Amazfit/Zepp Firmware

Extracted from raw, unencrypted ARM Cortex-M (Thumb-2, little-endian) firmware images.
**Flash address = 0x08000000 + file offset.** All multi-byte values little-endian.

- Primary: `GTS2/NEWTON_W_4.4.1.1.fw` (NEWTON, deviceSource 78)
- Cross-check: `GTR2/LISBON_W_6.4.1.1.fw` (LISBON, deviceSource 64)

The `alg_*` registration name-table lives at file 0x2e1dbc+ (GTS2). Symbol C-strings are stored
back-to-back, NUL-terminated; two of them are immediately followed by inline constant tables.

---

## 1. Name-table layout (GTS2, file 0x2e1dbc–0x2e1ec0)

A small byte index/lookup array precedes the name list (file 0x2e1e00–0x2e1e27,
`04 08 10 20 40 60 80 / 04 06 0d 1a 32 58 76 / 00 01 03 06 0a 09 0b / 00 02 04 07 08 0a 0c / 00 01 02 03`)
— these look like sorted lookup/bucket indices, NOT model coefficients.

Symbol names (each NUL-terminated, in order):

| file off | flash | symbol | inline table? |
|---|---|---|---|
| 0x2e1dbc | 0x082e1dbc | `pai_mp_reinit` | no |
| 0x2e1dca | 0x082e1dca | `ppg_intv_enable` | no |
| 0x2e1dda | 0x082e1dda | `ppg_spo2_disable` | no |
| 0x2e1deb | 0x082e1deb | `ppg_spo2_enable` | no |
| 0x2e1e38 | 0x082e1e38 | `science_sleep_enable` | no (packed adjacent) |
| 0x2e1e4d | 0x082e1e4d | `science_sleep_disable` | no (packed adjacent) |
| 0x2e1e63 | 0x082e1e63 | **`alg_science_sleep_init`** | **YES → int16 sleep table** |
| 0x2e1ec0 | 0x082e1ec0 | **`alg_spo2_v2_SpO2`** | **YES → float32 SpO2 model** |
| 0x2e274f | 0x082e274f | `alg_spo2_v2_postprocess` | no (ends SpO2 blob) |

`science_sleep_enable\0science_sleep_disable\0alg_science_sleep_init\0` are packed with **0 gap
bytes** between them — confirms they are a pure symbol-name list; only `*_init` and `*_SpO2`
carry trailing numeric blobs. `alg_spo2_v2_cnnforward` string is NOT present in this image
(SpO2 weights are referenced under the `_SpO2`/`_postprocess` pair).

---

## 2. Sleep coefficient table — follows `alg_science_sleep_init`

Structure of the inline blob (GTS2, file 0x2e1e7a–0x2e1ec0, 70 bytes total):

| field | file off | flash | bytes | value |
|---|---|---|---|---|
| pad | 0x2e1e7a | 0x082e1e7a | 2 | `00 00` |
| header int32 | 0x2e1e7c | 0x082e1e7c | 4 | `1` (likely version/flag) |
| float markers | 0x2e1e80 | 0x082e1e80 | 12 | `-1.0, -1.0, -1.0` |
| **int16 table** | **0x2e1e8c** | **0x82e1e8c** | **52** | **26 values (below)** |

The int16 table ends **exactly** at the next symbol name (`alg_spo2_v2_SpO2` @ 0x2e1ec0):
0x2e1e8c + 52 = 0x2e1ec0.
No ASCII-of-next-name bytes are included. (The previously-suspected tail 27745/24423 were the
ASCII 'al','g_' of `alg_spo2...` and are correctly excluded.)

**Int16 sleep table (26 values), file 0x2e1e8c / flash 0x82e1e8c, 52 bytes:**

```
[797, -797, 641, 395, -481, 28, -309, -495, 674, -1084, -90, 452, 115, -1, 696, 322, 675, -72, -141, 32, -128, -188, -166, -255, -169, 188]
```

Likely a fixed-point (Q-format) coefficient/threshold set for the per-epoch sleep-stage
classifier (the int16 model emitting Light/Deep/REM + deep/REM probabilities). The three
leading -1.0 floats are sentinel/init markers for the struct.

---

## 3. SpO2 model weights — follows `alg_spo2_v2_SpO2`

Cross-validation table (known-good floats). Our parse reproduces the expected
0.0149, 0.3838, 0.1463, 0.3782, 0.0122, 0.1727 → **offsets + LE float32 confirmed correct.**

| field | file off | flash | bytes | count |
|---|---|---|---|---|
| pad | 0x2e1ec0+name | — | 4 | `00 00 00 00` |
| **float32 weights** | **0x2e1ed4** | **0x82e1ed4** | **2168** | **542 floats** |

Block runs from 0x2e1ed4 up to the `alg_spo2_v2_postprocess` symbol (0x2e274f).
This is the full SpO2 v2 small-NN/linear model weight matrix.

First 12 weights: `[0.0149, 0.3838, 0.1463, 0.3782, 0.0122, 0.1727, 0.0617, 0.2136, 0.2182, 0.4994, -0.2821, 0.109]`

(Full 542-value array in `coeff_tables.json` under `alg_spo2_v2_SpO2`.)

---

## 4. GTS2 vs GTR2 cross-check

| table | GTS2 (NEWTON) | GTR2 (LISBON) | identical? |
|---|---|---|---|
| sleep int16 (26 vals) | file 0x2e1e8c / flash 0x82e1e8c | file 0x2e3c0c / flash 0x82e3c0c | **YES** |
| SpO2 float32 | 542 floats @ 0x2e1ed4 | 542 floats @ 0x2e3c54 | **YES** |

GTR2 sleep int16 table:
```
[797, -797, 641, 395, -481, 28, -309, -495, 674, -1084, -90, 452, 115, -1, 696, 322, 675, -72, -141, 32, -128, -188, -166, -255, -169, 188]
```

**Conclusion: the sleep-staging coefficient table is byte-identical across GTS2 4.4.1.1 and
GTR2 6.4.1.1** (offsets differ only by the ~0x1d80-byte shift of the whole name-table). The
model is **shared and stable** across these BioTracker-class devices — a valid, reusable proxy
for the Helio Strap algorithm. SpO2 weights identical: True.

---

## Raw arrays
Machine-readable extraction: `/root/fw_re/coeff_tables.json` (keyed by symbol name, per firmware).
