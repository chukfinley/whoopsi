# Open / Reusable HR/HRV-Based Sleep-Staging Algorithms — Research Report

**Date:** 2026-06-18
**Context:** Whoop-like wrist sensor stream (HR, beat-to-beat RR/HRV, accel, gyro, SpO2, skin temp). Goal: find published/open-source HR+HRV staging algorithms we can run directly on our signals instead of reverse-engineering a proprietary one. Pure actigraphy fails; HR+HRV staging reaches ~75-80% vs PSG. Our current pipeline: HistGBT + Viterbi at ~77% LONO.

---

## Summary Table

| # | Method | Inputs needed | Model | Reported acc / kappa (vs PSG) | Stages | License | Maps to our data? |
|---|--------|---------------|-------|-------------------------------|--------|---------|-------------------|
| 1 | **SleepECG** (Brunner & Hofer) | Heartbeat/RR times (raw ECG optional) | Bi-GRU (pretrained `wrn-gru-mesa/shhs`) + HRV features | ~0.77 acc / 0.66 κ (4-class, MESA/SHHS) | 2/3/4-class | BSD-3 | **YES — best fit. Feed our RR directly** |
| 2 | **Walch 2019** `sleep_classifiers` | HR + accel + clock proxy | MLP / RF / kNN / LR (scikit-learn) | 72% acc, κ≈0.28 (3-class); κ≈0.60 sleep/wake | 2 or 3-class (wake/NREM/REM) | MIT | **YES — uses exactly HR+accel** |
| 3 | **Sridhar 2020** (Verily) | Instantaneous HR (from ECG/RR), 2 Hz | Fully-conv CNN, dilated blocks | **0.77 acc / 0.66 κ** (4-class, SHHS) | 4-class | Paper only — **no public weights/code** | Method yes, but must reimplement |
| 4 | **DREAMT** baselines | E4: BVP/PPG, accel, HR, IBI, EDA, temp | Random Forest / benchmarks | AUC up to 0.92 (Wake/NREM/REM) | 3-class (+5-class data) | Open dataset (PhysioNet); code varies | **YES — closest sensor match (PPG+accel+temp)** |
| 5 | **YASA** (Vallat) | **Raw EEG + EOG + EMG** | LightGBM | ~0.85+ acc / κ≈0.79 (5-class) | 5-class | BSD-3 | **NO — needs EEG. (Has EEG-HRV coupling only as analysis)** |
| 6 | **CPC / Cardiopulmonary Coupling** (Thomas) | RR + ECG/PPG-derived respiration | Spectral coupling (not direct staging) | Sleep-stability spectrogram, not WASO/REM labels | "stable/unstable" NREM, not AASM | Method published; impls scattered | Partial — feature source, not a stager |
| 7 | **openwearables.io / openwhoop-algos** | Whoop/Oura HR + stillness | Rule-based stillness sleep/wake | Not validated vs PSG | sleep/wake | MIT | Usable but weak (no real staging) |

---

## Per-Method Detail

### 1. SleepECG — TOP PICK
- **Repo:** https://github.com/cbrnr/sleepecg • **Docs:** https://sleepecg.readthedocs.io • **Paper (JOSS):** https://joss.theoj.org/papers/10.21105/joss.05411
- Python package explicitly built for **sleep staging from heart rate / HRV**. Pipeline: heartbeat detection (Pan-Tompkins, C-accelerated) → HRV feature extraction → classification.
- **Critically, you can skip ECG entirely**: the `SleepRecord` API accepts `heartbeat_times=` directly (docs example: `heartbeat_times = beats / fs`). We already have beat-to-beat RR in the unified DB (2026-01-28→05-27, ~15-20k beats/night per MEMORY), so we feed those straight in.
- **Features:** time-domain HRV + frequency-domain (`hrv-time`, `LF_norm`, `HF_norm`, `LF_HF_ratio`) — exactly the gold-standard HRV our ML algos currently underuse. Optionally adds a "recording metadata" / time-of-night signal.
- **Model:** ships **pretrained Bi-directional GRU classifiers** (`wrn-gru-mesa`, `wrn-gru-shhs`) trained on thousands of MESA/SHHS nights. Supports **2-class (wake/sleep), 3-class (wake/REM/NREM), and 4-class (wake/REM/light/deep)** groupings.
- **Accuracy:** matches Sridhar-class numbers, ~0.77 acc / 0.66 κ 4-class (MESA/SHHS lineage).
- **License:** BSD-3-Clause — fully reusable.
- **Why #1:** zero-training drop-in (pretrained weights), takes RR directly, BSD license, same stage taxonomy we target. Immediate baseline + can fine-tune on our deep-dive ground truth.

### 2. Walch et al. 2019 — `sleep_classifiers`
- **Repo:** https://github.com/ojwalch/sleep_classifiers (MIT) • **Paper:** https://academic.oup.com/sleep/article/42/12/zsz180/5549536 • **Data:** https://physionet.org/content/sleep-accel/ (Apple Watch HR+accel + PSG labels, 31 subjects) • **Docs:** https://github.com/nsrr/sleepaccel-documentation
- **Inputs = exactly our usable signals:** Apple-Watch PPG-derived HR + accelerometer + a cosine "clock proxy" (circadian). No ECG/EEG.
- **Models:** scikit-learn (MLP best, plus RF/kNN/LR). 3-class wake/NREM/REM **72% acc, κ≈0.28**; sleep/wake **κ≈0.60**. Per-stage (balanced thresholds): wake ~60%, NREM ~65%, REM ~65%.
- **Value:** the canonical open HR+accel reference pipeline AND an open labeled dataset to pretrain/validate. Code is directly forkable; HR features are coarse (PPG HR, not beat-to-beat), so our RR/HRV should beat it.

### 3. Sridhar et al. 2020 (Verily) — "Deep learning for automated sleep staging using instantaneous heart rate"
- **Paper:** https://www.nature.com/articles/s41746-020-0291-x (npj Digital Medicine)
- **Method:** instantaneous HR resampled to 2 Hz, padded to 10 h; fully-convolutional CNN with **dilated convolutional blocks** for local + long-range temporal features. Trained on >10,000 nights (SHHS + MESA).
- **Best non-EEG performance reported at the time: 0.77 acc / 0.66 κ, 4-class** (wake/light/deep/REM).
- **Inputs:** instantaneous HR derivable from our RR series → directly applicable conceptually.
- **Catch:** **no official public code or pretrained weights** (Verily). Use as the architecture blueprint; SleepECG's GRU is the practical, packaged equivalent.

### 4. DREAMT (PhysioNet) — closest sensor match
- **Dataset:** https://physionet.org/content/dreamt/ (v2.2.0); 100 subjects, Duke sleep lab, **Empatica E4 wristband** with PSG labels.
- **Signals = nearly identical to ours:** BVP (PPG), 3-axis ACC, EDA, skin TEMP, derived HR + **IBI (beat-to-beat intervals)**, epoch sleep labels.
- **Baselines:** Random Forest / Python benchmarks reach **AUC up to 0.92** for Wake/NREM/REM. v1 = 3-class (Wake/NREM/REM); newer versions include finer staging.
- **Value:** best **training/validation corpus** for a wrist PPG+accel+temp+IBI stager that mirrors our exact inputs (minus gyro/SpO2). Strong candidate to pretrain a model we then fine-tune on our Whoop ground truth. Baseline code is community/paper-supplied (check repos citing it), dataset is openly licensed via PhysioNet.

### 5. YASA — NOT usable (EEG-based)
- **Repo:** https://github.com/raphaelvallat/yasa (BSD-3) • **Paper:** https://elifesciences.org/articles/70092
- LightGBM 5-class stager, ~0.85 acc / κ≈0.79 — but **top features are 11 EEG + 7 EOG + 1 EMG**. Requires raw EEG/EOG/EMG we do not have. Its "EEG-HRV coupling" is a post-hoc analysis metric, **not** an HRV-only stager. **Excluded from usable set.**

### 6. Cardiopulmonary Coupling (CPC, Thomas et al.)
- **Refs:** https://pmc.ncbi.nlm.nih.gov/articles/PMC8633537/ , https://pmc.ncbi.nlm.nih.gov/articles/PMC6018901/
- Uses RR (HRV) + ECG/PPG-derived respiration to produce a coupling **spectrogram** distinguishing **stable vs unstable NREM** — not AASM wake/light/deep/REM. Best treated as a **feature generator** (high-/low-frequency coupling bands) we can compute from our RR + PDR and feed into our HistGBT, not a turnkey stager. Open reimplementations exist but are fragmented.

### 7. Open Whoop/Oura reimplementations
- **openwearables.io** (MIT, https://openwearables.io/health-scores) and **openwhoop / openwhoop-algos** (Rust, referenced via johnmiddleton12/wearable & bWanShiTong) — these are **rule-based stillness sleep/wake + scoring**, no PSG-validated multi-stage classifier. Useful for sanity-check/sleep-wake gating only, already adjacent to our `algo_openstrap`.

---

## Ranked Recommendation — "Directly Usable On Our Data"

1. **SleepECG (BSD-3)** — drop-in NOW. Feed our beat-to-beat RR via `heartbeat_times=`, load pretrained `wrn-gru-mesa`, get 3/4-class hypnograms with zero training. Gives an instant external baseline to compare against our 77% and a clean way to exploit the RR/HRV we currently underuse. **Start here this week.**
2. **DREAMT dataset + RF/baseline** — best *pretraining/validation* corpus; sensor set (PPG+accel+temp+IBI) almost matches Whoop. Use to pretrain a wrist model, then fine-tune on our deep-dive labels.
3. **Walch `sleep_classifiers` (MIT) + sleep-accel data** — forkable HR+accel pipeline and a second open labeled dataset; weaker (coarse PPG HR), but transparent and easy to integrate as a feature/architecture reference.
4. **Sridhar dilated-CNN architecture** — reimplement if SleepECG's GRU plateaus; proven 0.77/0.66 from HR alone, but no released weights.
5. **CPC features** — add as engineered HRV+respiration coupling features into our existing HistGBT, not as a standalone stager.

**Exclude:** YASA (needs EEG), openwhoop/openwearables staging (no validated multi-stage).

**Bottom line:** SleepECG is the single highest-leverage action — it is purpose-built for exactly our problem (stage from RR/HRV), ships pretrained weights, is BSD-licensed, and accepts our beat-to-beat RR with no ECG. DREAMT gives the matching training data to push past our 77%.

---

## Sources
- SleepECG: https://github.com/cbrnr/sleepecg • https://joss.theoj.org/papers/10.21105/joss.05411 • https://sleepecg.readthedocs.io/en/stable/examples/
- Walch 2019: https://academic.oup.com/sleep/article/42/12/zsz180/5549536 • https://github.com/ojwalch/sleep_classifiers • https://physionet.org/content/sleep-accel/
- Sridhar 2020: https://www.nature.com/articles/s41746-020-0291-x
- DREAMT: https://physionet.org/content/dreamt/
- YASA: https://github.com/raphaelvallat/yasa • https://elifesciences.org/articles/70092
- CPC: https://pmc.ncbi.nlm.nih.gov/articles/PMC8633537/ • https://pmc.ncbi.nlm.nih.gov/articles/PMC6018901/
- Multisensor sleep/wake (Roberts/Walch-related): https://pmc.ncbi.nlm.nih.gov/articles/PMC7355403/
- Open Whoop/Oura: https://openwearables.io/health-scores
