# Research: Garmin Sleep-Staging Algorithm as a Reverse-Engineering Target

**Date:** 2026-06-18
**Context:** Whoop/Sleep-Cycle/Sleep-as-Android already decompiled. Pure-actigraphy sleep
staging fails on wrist data; HR+HRV staging needed. Evaluating Garmin (engine = Firstbeat
Analytics, acquired by Garmin June 2020) as a target to extract a sleep-staging algorithm.

---

## 1. Accuracy of Garmin Sleep Staging vs PSG

### Garmin's official validation
- Internal study (vivosmart 3, ~2019, 55 participants, reference = Sleep Profiler/PSG):
  **overall 4-stage accuracy 69.7%**, sleep-detection sensitivity 95.8%, wake specificity 73.4%,
  **Cohen's kappa 0.54**. Most common errors: true deep → scored light (29.1%), true REM →
  scored light (26.4%). Deep/light/REM all classify at ~69%.
  ([Garmin blog](https://www.garmin.com/en-US/blog/health/garmin-health-announces-sleep-study-results/))

### Independent validation — the damning one (Sleep Advances 2025, 6 devices, n=62, 1 night PSG)
Per-device, epoch-by-epoch ([PMC12038347](https://pmc.ncbi.nlm.nih.gov/articles/PMC12038347/),
[Oxford SLEEP Advances zpaf021](https://academic.oup.com/sleepadvances/article/6/2/zpaf021/8090472)):

| Device | Cohen κ | Sens. | Spec. | Wake | Light | Deep | REM |
|---|---|---|---|---|---|---|---|
| **Garmin Vivosmart 4** | **0.21** | 95.9% | 29.4% | 27.6% | 60.3% | 47.5% | 33.1% |
| Whoop 4.0 | 0.37 | 93.6% | 40.1% | 40.1% | 62.0% | 69.6% | 62.0% |
| Apple Watch S8 | 0.53 | 96.3% | 52.2% | 52.2% | 83.3% | 50.7% | 68.6% |
| Fitbit Sense | 0.42 | — | — | — | — | — | — |
| Fitbit Charge 5 | 0.41 | — | — | — | — | — | — |

**Garmin was the WORST of the six devices** (κ=0.21, "fair" agreement; lowest wake specificity
29.4%, REM only 33.1%, deep only 47.5%). Whoop 4.0 (κ=0.37) and especially Apple Watch (κ=0.53)
clearly beat it. Other studies concur: Garmin overestimates light / underestimates deep sleep
significantly (MAE up to ~65 min, MAPE up to 116%); poorest wake detection in the cohort.

### Context / ceilings
- Human PSG inter-scorer agreement ~83%, κ≈0.78 — no consumer wearable approaches this.
- Firstbeat's own **method** (chest-strap / clean ECG-grade HRV, not wrist PPG) validated far
  better than the wrist product — see §4. The accuracy gap is largely the wrist PPG signal, not
  the algorithm.

**Takeaway:** Garmin's *shipped wrist accuracy* is the weakest of the major brands. There is
nothing to "steal" here that beats Whoop 4.0, which we already have data for.

---

## 2. The Engine: Firstbeat Analytics

- Garmin acquired Firstbeat Analytics June 2020. Firstbeat powers Garmin sleep, Body Battery,
  HRV Status, Stress, Respiration, plus training metrics (VO2max, Training Readiness, etc.)
  ([Garmin Wiki](https://wiki.garminrumors.com/Firstbeat_Analytics)).
- **Algorithm type:** neural-network–based model
  ([Firstbeat white paper, 2019](https://www.firstbeat.com/en/firstbeat-white-paper-sleep-analysis-method-based-on-heart-rate-variability/)).
- **Inputs:** beat-to-beat HR (HRV / RR intervals), **HRV-derived respiration rate**, wrist/body
  movement (accelerometer), time-of-day; demographic background (age, height, weight, sex).
  Classifies each epoch as Wake or Sleep, then sleep into Light (N1+N2), Deep (N3 / slow-wave),
  or REM. (Note: SpO2 / skin temp are NOT core sleep-staging inputs per the published method.)
- **Where it runs:** sleep staging is computed **on-device in firmware** (the watch), from
  Elevate optical-PPG HR/HRV + accelerometer; Garmin Connect cloud refines/displays but the
  classifier is on-device. ([the5krunner](https://the5krunner.com/garmin-features/sleep/sleep-stages/),
  Garmin support docs).

---

## 3. Firmware Extractability & RE Difficulty

### Firmware is downloadable & parseable
- Garmin firmware ships as **.gcd** (newer, TLV type-length-value) or **RGN** (older) images,
  freely downloadable from Garmin's update servers.
- Mature open tooling exists:
  - [RomainQuidet/garminExtractor](https://github.com/RomainQuidet/garminExtractor),
    [slxsh9/GARMIN_GCD_Extractor](https://github.com/slxsh9/GARMIN_GCD_Extractor),
    [rbran/gcd-rs](https://github.com/rbran/gcd-rs), mbirth/gcd-parser, gfw (SourceForge) — unpack
    GCD/RGN into region .bin blobs.
  - [jack898/rgntool](https://github.com/jack898/rgntool) — RGN parser/checksum/extractor.
  - [Garmin BIN format doc](https://www.memotech.franken.de/FileFormats/Garmin_BIN_Format.pdf).

### What's inside
- SoC: **ARM Cortex-M4** (e.g. Maxim MAX32630). Firmware is a **flat ARM binary**, loadable
  directly into IDA/Ghidra. Lightly obfuscated but **not cryptographically encrypted/signed** in
  the analyzed cases. ([Atredis Partners, Forerunner 235 RE](https://www.atredis.com/blog/2020/11/4/garmin-forerunner-235-dion-blazakis)).
- BUT: Atredis spent **~3 weeks** and focused on the **Monkey C TVM (Toybox VM)** bytecode
  interpreter and its opcode-handler vulns — **NOT** the Firstbeat/sleep algorithm. The blog has
  zero analysis of sleep staging.
- **No public RE of the Firstbeat sleep algorithm exists.** All RE effort targets Connect IQ /
  TVM / firmware patching, not the physiological-model native code. The NN model would be a
  proprietary native ARM blob with embedded weights — locating it, identifying the feature
  pipeline (RR-interval preprocessing → respiration derivation → NN), and recovering weights from
  a stripped binary is a large, uncertain effort with no existing map.

**Difficulty: HIGH.** Extraction of firmware = trivial. Locating + reconstructing the sleep NN
(weights, feature engineering, normalization) from stripped Cortex-M4 code = weeks-to-months,
no community head-start, and the payoff is the *worst-accuracy* classifier in the market.

---

## 4. Firstbeat Published Method — the easier path

The real documented algorithm is in the open literature, NOT only the binary:

- **White paper:** "A Sleep Analysis Method Based on Heart Rate Variability" (Firstbeat, Nov 7 2019)
  — describes inputs (HRV, HRV-derived respiration, movement, time-of-day, demographics), the
  NN approach, and validation. ([PDF](https://assets.firstbeat.com/firstbeat/uploads/2019/11/A-Sleep-Analysis-Method-Based-on-Heart-Rate-Variability-071119.pdf))
- **Peer-reviewed validation** (JMIR mHealth uHealth 2021, "HRV and Firstbeat Method for Detecting
  Sleep Stages", [e24704](https://mhealth.jmir.org/2021/2/e24704)) gives the method's own
  per-stage numbers vs PSG (clean HRV input):

  | Stage | Sensitivity | Specificity | Accuracy | Correct epochs |
  |---|---|---|---|---|
  | Wake | 0.95 | 0.77 | 0.93 | 76.6% |
  | Light (N1+N2) | 0.66 | 0.69 | 0.69 | 67.3% |
  | Deep (SWS/N3) | 0.72 | 0.91 | 0.87 | 70.6% |
  | REM | 0.60 | 0.92 | 0.84 | 59.2% |

  Underestimates REM ~18 min, overestimates wake ~14 min.
- Closely related published recipe we can implement directly:
  **Sleep stage classification from HRV using LSTM** (Sci Reports 2019,
  [s41598-019-49703-y](https://www.nature.com/articles/s41598-019-49703-y)) — open method, very
  close to Firstbeat's design.
- Patents: Firstbeat holds HRV-method patents but no specific sleep-NN patent number surfaced in
  this pass (USPTO/WIPO direct search recommended if a patent claim map is wanted). The white
  paper + JMIR paper already disclose enough to reimplement.

---

## Feasibility Verdict

**Reverse-engineering Garmin's firmware for the sleep algorithm is NOT worth it.**

1. **Accuracy is the worst in class** — Garmin Vivosmart 4 scored κ=0.21 vs Whoop 4.0's 0.37 and
   Apple's 0.53 in head-to-head PSG validation. We already have Whoop raw data + labels; copying
   a weaker algorithm is a downgrade.
2. **RE cost is high, payoff low** — firmware extracts trivially, but the Firstbeat NN is an
   undocumented stripped native ARM blob; no one has ever publicly RE'd it. Weeks-to-months to
   recover weights + feature pipeline, high failure risk.
3. **The algorithm is already published** — the Firstbeat white paper (2019) + JMIR validation
   (2021) + the open LSTM-on-HRV paper (Sci Rep 2019) document the *exact same method family*
   (beat-to-beat HRV + derived respiration + movement → NN → Wake/Light/Deep/REM). This is the
   real, easier "algorithm," and it directly matches our unlocked RR-interval data
   (beat-to-beat RR available 2026-01→05, ~15-20k beats/night).

**Recommendation:** Skip Garmin firmware RE entirely. Instead, **reimplement the published
Firstbeat HRV method** (white paper + JMIR + LSTM paper) on our own RR-interval feature pipeline,
and benchmark against our existing Whoop labels. This captures the documented physiological model
(HRV + HRV-derived respiration + movement + time-of-day NN) without RE risk, and aims to beat
Garmin's mediocre wrist accuracy by using cleaner cardiac features. Apple's approach (κ=0.53) is
the accuracy frontier to study if a higher bar is wanted, but its model is not publicly documented.

---

### Sources
- Garmin official study: https://www.garmin.com/en-US/blog/health/garmin-health-announces-sleep-study-results/
- 6-device PSG validation (Sleep Advances 2025): https://academic.oup.com/sleepadvances/article/6/2/zpaf021/8090472 / https://pmc.ncbi.nlm.nih.gov/articles/PMC12038347/
- Firstbeat white paper (2019): https://assets.firstbeat.com/firstbeat/uploads/2019/11/A-Sleep-Analysis-Method-Based-on-Heart-Rate-Variability-071119.pdf
- Firstbeat method validation (JMIR 2021): https://mhealth.jmir.org/2021/2/e24704
- LSTM-on-HRV staging (Sci Reports 2019): https://www.nature.com/articles/s41598-019-49703-y
- Firstbeat Analytics (Garmin Wiki): https://wiki.garminrumors.com/Firstbeat_Analytics
- Garmin firmware RE (Atredis): https://www.atredis.com/blog/2020/11/4/garmin-forerunner-235-dion-blazakis
- GCD/RGN tools: https://github.com/RomainQuidet/garminExtractor , https://github.com/jack898/rgntool , https://github.com/rbran/gcd-rs
- Sleep-stage UX/inputs: https://the5krunner.com/garmin-features/sleep/sleep-stages/
