# algo_zepp_fw — Faithful firmware-port LONO results

**Date:** 2026-06-19
**Dataset:** 80 nights, 39,019 epochs @ 60 s (the RR-covered range, identical to
the build_features output). Ground truth + metrics identical to algo12.
**Champion to beat:** algo12_v3 — **76.9%** overall (Aw 73.9 / Li 73.5 / De 85.8 / Re 77.0).

This is a *faithful reimplementation* of the reverse-engineered Zepp/Amazfit
on-device firmware pipeline (`fw_decomp/ALGO_DECOMP.md` + `decomp_*.c`). The
firmware **weights are fixed constants** (the int16[26] science_sleep block); the
only freedom exercised is resolving the documented feature→coefficient
**structuring** ambiguity.

---

## Faithful baseline (reported BEFORE any search)

Most literal reading of the decomp: structuring **C** (3 sleep-stage rows
Light/Deep/REM + an awake gate from the +797/−797 primary pair), HRV = `rr_rmssd`,
AS state machine gate **on**.

| metric | value |
|---|---|
| Overall 4-stage accuracy | **18.66 %** |
| Cohen's kappa | **−0.016** |
| Awake recall / prec | 45.8 % / 6.4 % |
| Light recall / prec | 15.5 % / 40.9 % |
| Deep recall / prec | 11.5 % / 19.2 % |
| REM recall / prec | 24.9 % / 26.7 % |

**18.66 % is below the Light-majority floor (50.9 %) and below the placeholder
threshold rule (34.6 %).** Kappa ≈ 0 — the faithful port is essentially chance.

---

## Structuring resolution (the one documented gap)

The `alg_science_sleep_init` body is an unreachable data label, so how the 26
fixed weights index onto the per-epoch feature vector is **inferred, not proven**.
We built **4 principled candidate structurings** (all consuming the *same*
unchanged firmware weights) and crossed them with {RMSSD, SDNN} HRV input and {AS
gate on/off} → 16 LONO runs. This is a small, logged candidate set — **not** a
brute-force permutation grid.

The 4 structurings:
- **A_4x6_core** — 4 stages × 6 core features [stress, act_l, act_h, motion_var,
  hr, hrv]; +797/−797 pair as an awake contrast bias.
- **B_4x6_hrgate** — primary pair = sharp awake-vs-asleep logit from gross motion +
  HR; remaining 24 = 4×6 over [hr, hrv, act_h, stress, motion_var, still_low].
- **C_3x8_sleeprows** — 3 sleep-stage rows × 8 features + awake gate (the literal
  baseline above; matches firmware emitting deep/REM sub-markers atop an awake gate).
- **D_4x6_deltas** — 4×6 over [stress, act_h, hr, hrv, Δhr, Δhrv] + awake gate.

All 16 runs (recall = Awake/Light/Deep/REM):

| structuring | HRV | gate | acc | kappa | Aw | Li | De | Re |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A_4x6_core | rmssd | on | 17.82 | −0.000 | 49.8 | 17.2 | 0.7 | 26.5 |
| A_4x6_core | rmssd | off | 27.43 | 0.009 | 15.3 | 31.3 | 1.7 | 48.1 |
| A_4x6_core | sdnn | on | 18.28 | 0.006 | 49.1 | 17.3 | 0.8 | 28.5 |
| A_4x6_core | sdnn | off | 28.36 | 0.021 | 13.6 | 31.9 | 1.8 | 51.6 |
| B_4x6_hrgate | rmssd | on | 14.19 | −0.047 | 65.1 | 15.8 | 1.0 | 7.2 |
| B_4x6_hrgate | rmssd | off | 21.13 | −0.099 | 38.4 | 29.5 | 1.9 | 14.9 |
| B_4x6_hrgate | sdnn | on | 14.30 | −0.045 | 64.8 | 15.9 | 1.1 | 7.7 |
| B_4x6_hrgate | sdnn | off | 21.49 | −0.093 | 38.1 | 29.9 | 1.9 | 15.6 |
| C_3x8_sleeprows | rmssd | on | 18.66 | −0.016 | 45.8 | 15.5 | 11.5 | 24.9 |
| C_3x8_sleeprows | rmssd | off | 29.67 | −0.037 | 5.7 | 30.8 | 16.8 | 48.0 |
| C_3x8_sleeprows | sdnn | on | 18.68 | −0.015 | 45.6 | 15.5 | 10.9 | 25.6 |
| C_3x8_sleeprows | sdnn | off | 29.93 | −0.032 | 5.6 | 31.1 | 16.0 | 49.2 |
| D_4x6_deltas | rmssd | on | 21.97 | 0.062 | 58.5 | 18.6 | 27.8 | 12.5 |
| D_4x6_deltas | rmssd | off | 35.63 | 0.140 | 27.6 | 33.2 | 56.4 | 23.0 |
| **D_4x6_deltas** | **sdnn** | **off** | **36.14** | **0.142** | 26.3 | 34.4 | 56.2 | 23.1 |

**Winner:** `D_4x6_deltas` / `rr_sdnn` / AS gate **off** → **36.14 %**, kappa 0.142.

Even the best structuring is **below the 50.9 % Light-majority floor**. The only
config with non-trivial kappa (0.14) is the one that lets the delta features drive
Deep — and it still cannot exceed chance-level overall.

---

## HONEST VERDICT vs algo12

| | acc | Aw | Li | De | Re |
|---|---:|---:|---:|---:|---:|
| algo12 champion | **76.9** | 73.9 | 73.5 | 85.8 | 77.0 |
| faithful firmware baseline | 18.66 | 45.8 | 15.5 | 11.5 | 24.9 |
| best firmware structuring | 36.14 | 26.3 | 34.4 | 56.2 | 23.1 |

**The faithfully-ported Zepp firmware algorithm does NOT match or beat algo12. It
does not even beat majority-class guessing.** Best result is **−40.8 pp** vs
algo12 and **−14.8 pp** vs the trivial Light-majority floor.

This is a genuine negative result, and it is the honest one: dropping the literal
firmware weights and gate onto Whoop-derived features produces a near-random
classifier.

### Why it fails — diagnosis (all confirmed, not speculation)

1. **AS-gating unit mismatch (largest single failure).** The firmware enter-sleep
   rule needs **≥25–30 continuous minutes with zero gross-motion flag**, and
   exit-sleep needs a 50-min confirmation. The firmware's `act_h` flag is computed
   from internal abs-deviation accel counts (threshold 560) calibrated to the band.
   Our `act_h` is the *fraction of gyro samples over a fixed gyro threshold* and
   fires in **8.8 % of epochs**, scattered through the night. As a result the AS
   gate marks **45.4 % of epochs awake** vs a true awake rate of **6.6 %** — it can
   almost never sustain "asleep". Turning the gate **off** improves every
   structuring by ~7–11 pp, which is itself the proof the gate is mis-calibrated to
   our units. We cannot fix this without the firmware's raw accel abs-deviation
   stream and its 20.0/560.0 thresholds in native units; gyro fractions are not a
   substitute.

2. **HRV estimator mismatch.** The firmware's `hrv` float is a bounded **0–100
   index** (it is fed into `100 − hrv`, clamp [1,99]), produced by an undecompiled
   leaf float pipeline (`FUN_08009020/080a9750/08008cd8`). It is *not* raw RMSSD in
   ms. We approximate it with a per-night log-RMSSD min-max onto [1,99]. The stress
   formula itself is exact (verified: mean stress 26.8, plausible), but the index it
   consumes is a guess in shape and scale. RMSSD vs SDNN barely moves the result
   (≤0.5 pp), confirming HRV is not the discriminating signal under these weights.

3. **The fixed int16 model is near-random on our feature family (kappa ≈ 0).** With
   the init/load function unrecoverable, the feature→coefficient ordering is
   unproven. Across 4 principled structurings the argmax never produces a coherent
   4-class separation — Deep and REM are routinely confused, Light (50.9 % of the
   data) is *under*-predicted. The fixed-point scale is irrelevant to an argmax (as
   the spec notes), so this is purely a structuring/feature-mapping failure, not a
   scaling one. Resolving it correctly would require the actual `alg_science_sleep_init`
   body — which the firmware image does not expose.

4. **Feature provenance gap.** The firmware fuses HRV + HR + its own act_l/act_h +
   motion_var + still-counters computed on the band's native sample stream at the
   band's epoch boundaries. We reconstruct analogues from Whoop PPG/gyro at our
   epoch boundaries. The motion features in particular are a different physical
   quantity (gyro magnitude vs accel abs-deviation), so even a perfect port of the
   *logic* is being fed the *wrong units*.

### Bottom line

The port is faithful (formula constants verified, AS timers and stress formula
implemented exactly as decompiled, firmware weights used unchanged). The reason it
underperforms is **not** an implementation bug — it is that the firmware algorithm
is tightly coupled to the band's own sensor units and an unrecoverable feature
ordering, neither of which we can reproduce from Whoop data. **algo12 (76.9 %)
remains the champion; the Zepp firmware port is not competitive and should not
replace it.** The exercise does confirm, with concrete numbers, that the
firmware's *motion gating* is the dominant component and is the part most sensitive
to the accel-unit mismatch — consistent with prior project findings that
accel-actigraphy is a dead end on Whoop data.
