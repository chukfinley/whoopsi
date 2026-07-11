# Where to get a better sleep algorithm — research synthesis (2026-06-18)

Question: which apps/devices do the whole sleep-staging offline so we can extract the algorithm,
and is Garmin firmware worth stealing? Detail in [`research_garmin.md`](research_garmin.md),
[`research_apps.md`](research_apps.md), [`research_opensource.md`](research_opensource.md).

## Verdict: don't steal Garmin. Don't decompile more apps. Use open algorithms.

### 1. Garmin firmware — NOT worth it
- **Worst accuracy of the major wearables.** Independent PSG study (Sleep Advances 2025, n=62):
  Garmin Vivosmart 4 **κ=0.21** (wake 29%, REM 33%, deep 48%, light 60%) — last of six devices.
  Whoop 4.0 κ=0.37, Apple Watch κ=0.53, Fitbit κ≈0.42. **We already have Whoop, which is better.**
- **Engine = Firstbeat Analytics** (Garmin acquired 2020): a neural net on beat-to-beat HRV/RR +
  HRV-derived respiration + accelerometer. Computed on-device in firmware.
- **Extractable?** Firmware (.gcd/RGN) is freely downloadable, ARM Cortex-M, unsigned, loads in
  Ghidra/IDA. BUT every public Garmin RE effort targets Connect IQ bytecode, **never** the sleep NN,
  which is a stripped native blob with embedded weights. Effort: weeks–months, no head start.
- **You don't need to.** The method is published: Firstbeat white-paper + JMIR 2021 validation +
  open LSTM-on-HRV paper (Sci Rep 2019). Same method family as our already-unlocked RR data.

### 2. Other apps — the HR algorithm is almost never in the phone APK
HR-based staging lives in one of three places; only one is APK-extractable:
- **Watch/strap firmware** (Garmin, Samsung, Huawei TruSleep, Polar, Amazfit/Zepp) — watch stages
  on-chip, ships only labels. Needs firmware RE.
- **Cloud** (Fitbit/Google, Asleep/SleepRoutine mic→server) — nothing in the APK.
- **On-device in the phone app** — only Sleep Cycle + Sleep as Android, and both are
  **sound/accel engines with no HR** → already torn down, and we proved they fail on wrist data.
- Only realistic on-device HR-model target left: **Samsung Health Wear plugin** (WearOS package,
  possible `.tflite`/`.onnx`). Low priority.

### 3. Best path — use, don't steal (directly consumes our HR+RR)
1. **SleepECG** (BSD-3, github.com/cbrnr/sleepecg) — **top pick.** Purpose-built RR/HRV stager;
   `SleepRecord(heartbeat_times=...)` takes our beat-to-beat RR with no ECG. Ships pretrained
   Bi-GRU models (MESA/SHHS, thousands of nights), 2/3/4-class, ~0.77 acc / κ0.66. Drop-in baseline.
2. **DREAMT** (PhysioNet, 100 subjects, Empatica E4: PPG+accel+skin-temp+IBI+PSG) — closest match
   to our sensors; RF baseline AUC 0.92 (Wake/NREM/REM). Pretrain a wrist model, fine-tune on our
   deep-dive ground truth.
3. **Walch 2019 `sleep_classifiers`** (MIT) — HR+accel reference, our RR should beat it.

> We already exploit only part of our beat-to-beat RR (see [[project_rr_intervals_unlock]]).
> SleepECG + the HRV feature set is the highest-leverage next step — it would likely push past our
> current algo12 ~77% without reverse-engineering anyone's firmware.

## One-line answer
Garmin's algorithm is both **the hardest to extract and the worst performing** — skip it. No consumer
phone app ships an extractable HR-based stager we don't already have. Reimplement the **published**
HRV method (Firstbeat papers) and bootstrap from **SleepECG's pretrained models + DREAMT data**.
