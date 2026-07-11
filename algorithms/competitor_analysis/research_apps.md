# Sleep-Staging Android Apps/SDKs — Reverse-Engineering Survey

**Goal:** Find sleep-tracking Android apps/SDKs whose **HR/HRV-capable** sleep-staging algorithm runs **on-device (offline, in the phone APK)** so it is extractable via jadx + TFLite/ONNX dump — not server-side, not locked in watch firmware.

**Date:** 2026-06-18

---

## Key structural finding (read first)

Sleep staging in the wearable ecosystem lives in one of **three places**, and only one is extractable from a *phone* APK:

1. **Watch/strap firmware** (Garmin, Samsung Galaxy Watch, Huawei, Polar, Amazfit/Zepp) — the watch computes stages on-chip from PPG/HR + accel and ships only the *labels* to the phone. The phone APK contains UI + sync, **not** the staging algorithm. Extracting it means RE'ing the watch firmware, not the APK. **This is the Whoop situation we already have.**
2. **Cloud** (Fitbit/Google, Asleep/SleepRoutine) — raw HR/audio uploaded; stages computed server-side. **Not in the APK at all.**
3. **On-device in the phone app** (Sleep Cycle SDK, Sleep as Android) — genuinely extractable, but these are **sound/accelerometer** engines, **not HR-based**.

**Consequence:** The intersection "(HR-based) AND (staged on-device) AND (in the phone APK)" is nearly empty for off-the-shelf consumer apps. The HR-based algorithms that exist run on the wearable's MCU. The on-phone algorithms that exist are pure actigraphy/sound. To get an *extractable HR-based* algorithm you most likely have to either (a) RE a watch firmware, or (b) port a published academic HR/HRV staging model (several open ones cited below) rather than decompile an app.

---

## Candidate matrix

| App / SDK | Staging on-device? | Uses HR/HRV? | Extractable from APK (Java/TFLite) vs native .so / firmware / cloud | Validation / accuracy | Verdict |
|---|---|---|---|---|---|
| **Samsung Health** | On the **watch** (BioActive sensor); phone shows labels | Yes — PPG-derived HR + accel; feature-based **RNN**, 30s epochs → Wake/Light/Deep/REM | Algorithm is in **Galaxy Watch firmware / Wear plugin**, not the phone APK. Possibly extractable from the watch-side Tizen/WearOS package, not the handset app | Published RNN approach; vendor PSG validation | Firmware-bound, not handset-APK |
| **Fitbit (Google)** | **No** — cloud | Yes (HR, HRV, motion) — but interpreted server-side | **Cloud.** Only Smart-Wake uses a small on-device model. Staging not in APK | Vendor-validated; widely studied | Eliminated (cloud) |
| **Garmin Connect** | On the **watch** (Firstbeat) | Yes — PPG HR + **HRV** + accel | Firstbeat algorithm in **watch firmware**, not Connect APK | Validated vs Sleep Profiler EEG (2019, n=55); Firstbeat HRV method PSG-validated | Firmware-bound |
| **Huawei Health (TruSleep)** | On the **watch** | Yes — PPG + **CPC / cardiopulmonary coupling**, HRV, resp | TruSleep in **watch firmware**; phone app is sync/UI | Vendor PSG validation (unpublished); recent near-PSG study | Firmware-bound |
| **Polar (Sleep Plus Stages / Nightly Recharge)** | On the **watch** | Yes — HR + **HRV (RMSSD)** + resp + motion (ANS) | Algorithm in **watch firmware**; Polar Flow APK is UI | PSG-validated by Polar; independent studies OK for Deep/REM | Firmware-bound |
| **Amazfit / Zepp** | On the **watch** | Yes — HR + motion (Assisted Sleep Monitoring adds HR for REM) | In **watch firmware**; Zepp APK is sync/UI | REM weak; class accuracy ~mid-70s% in analogous HR models | Firmware-bound |
| **Withings (Sleep Analyzer mat / Health Mate)** | Ambiguous — likely **device + cloud**; Wi-Fi auto-sync | Yes — **ballistocardiography** → HR, resp, motion | Algorithm in the **mat's firmware** and/or cloud; **not** in the Health Mate phone APK | **Clinically calibrated at Paris-Béclère Hospital vs PSG**; strong | Firmware/cloud-bound |
| **Wellue O2Ring / SleepU (ViHealth)** | n/a | HR + SpO2 logged | App does **NOT stage sleep** — only SpO2/HR/motion logging + O2 score | No staging | **Eliminated — no staging** |
| **Asleep — SleepRoutine / Sleep AI (SDK)** | **No** — server | No HR — **microphone/breathing sound** | **Cloud.** SDK uploads mel-spectrogram every 30s, server infers | 70+ patents, 16+ papers; sound-based | Eliminated (cloud + no HR) |
| **Sleep Cycle (SDK)** | **Yes — on-device** | **No** — sound (mic) ± accel only | **On-device, extractable** (model in app) — but sound/motion, no HR | Real-time Wake/Light/Deep/REM; sound-analysis validated | On-device but **no HR**; already covered (Sleep Cycle done) |
| **Sleep as Android** | **Yes — on-device** | Indirect — ingests HR from BLE straps/Wear/oximeters, core engine is **accel + sonar + sound** | **On-device, extractable** (Java/Kotlin), but **not a true HR-staging model** | Actigraphy-grade | Already done; not HR-model |

---

## Ranked recommendation (most → least worth decompiling for an extractable, HR-based, validated algorithm)

Given the structural finding, there is **no clean "decompile-the-handset-APK" win** for an HR-based model. Ranked by realistic payoff:

### 1. Samsung Health — Wear/Galaxy Watch package (not the handset APK)
Best documented HR-based on-device design (PPG+accel feature **RNN**, 30s epochs, 4-class), and the staging runs on a **WearOS** device since GW4+, so the model may sit in an extractable Wear app/plugin (TFLite/ONNX) rather than opaque firmware. Highest chance of pulling a real HR neural net in a decompilable container. **Action:** pull the Wear-side `com.samsung.android.wear.shealth` / sleep plugin APK from the watch, not the phone Samsung Health APK; grep `assets/` for `.tflite`/`.onnx`/`.nb`.

### 2. Huawei Health (TruSleep) — Wear/lite-OS package
Uses **CPC / cardiopulmonary coupling + HRV** — algorithmically the richest and closest to a "real physiology" model, and HarmonyOS/LiteOS wearables sometimes expose model blobs more loosely. Validation exists (unpublished PSG + a recent near-PSG study). **Action:** target the watch-side package / firmware; expect native blobs, lower extractability than Samsung.

### 3. Garmin / Polar — only if you can read watch firmware
Both are genuinely **HRV-based** (Firstbeat / Polar ANS) and well PSG-validated, but the algorithm is firmly in **watch firmware**. Worth it only if firmware RE is on the table (you already have a firmware-RE toolkit in this repo). Garmin's 2019 EEG validation is the best public accuracy anchor.

### 4. Fallback (strongly recommended): port a published open HR/HRV staging model instead of decompiling
Because no consumer **phone APK** ships an extractable HR model, the highest-ROI path may be implementing a **published, validated HR/HRV→stage network** directly. Strong open candidates surfaced in the search:
- **"Deep learning for automated sleep staging using instantaneous heart rate"** (PMC7441407) — IHR-only DL, code/method public.
- **"A computationally efficient algorithm for wearable sleep staging in clinical populations"** (PMC10244431) — kappa 0.638, acc 77.8% vs PSG, designed for wearables.
- **"Generalizable automatic sleep staging using heart rate and movement"** (PMC10590335) and **"The Virtual Sleep Lab — 4-class HRV staging from low-cost wearables"** (PMC10006886).
These give you a known-accurate HR/HRV architecture to retrain on your Whoop RR-interval + accel data (the repo already has gold-standard beat-to-beat RR), bypassing the extraction dead-end entirely.

---

## Which candidates ship on-device ML models in `assets/`
- **Sleep Cycle SDK** — yes, on-device sleep-stage model in the app (but **sound**, not HR). Worth a quick `unzip → assets/*.tflite` confirm if not already done.
- **Sleep as Android** — on-device engine (accel/sonar/sound), Kotlin; already done.
- **Samsung Health Wear plugin** — most likely place to find an HR-based `.tflite`/`.onnx`/NPU blob; **primary extraction target.**
- **Fitbit, Asleep, Garmin/Polar/Huawei handset apps** — **no staging model in the phone APK** (cloud or watch firmware).

---

## Sources
- Samsung Health sleep / BioActive: https://www.samsung.com/us/support/answer/ANS10003657/ , https://www.androidauthority.com/galaxy-watch-sleep-tracking-3223742/
- Samsung RNN PPG+accel 30s-epoch staging: https://www.sciencedirect.com/science/article/abs/pii/S138994572400248X
- Fitbit stages computed in Google cloud: https://support.google.com/fitbit/answer/14236712 , https://academic.oup.com/sleep/article/48/3/zsae290/7954631
- Garmin/Firstbeat on-watch HRV staging + 2019 validation: https://the5krunner.com/garmin-features/sleep/sleep-stages/ , https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7889416/
- Huawei TruSleep (CPC/PPG/HRV): https://consumer.huawei.com/en/support/content/en-us15963854/ , https://helloexpress.net/trusleep-huaweis-dedication-toward-better-sleeps/
- Polar Sleep Plus Stages / Nightly Recharge ANS+HRV: https://support.polar.com/en/sleep-plus-stages-sleep-tracking , https://support.polar.com/en/nightly-recharge-recovery-measurement , https://www.polar.com/en/business/sleep
- Amazfit/Zepp HR-assisted staging: https://us.amazfit.com/pages/amazfit-technology-page-health-technology , https://liveworksleep.com/amazfit-sleep-tracking/
- Withings ballistocardiography + Paris-Béclère PSG calibration: https://liveworksleep.com/withings-sleep-analyzer-review/ , https://www.withings.com/us/en/sleep
- Wellue ViHealth — no staging, SpO2/HR only: https://getwellue.com/pages/faqs-vihealth-o2-insight , https://www.sleepfoundation.org/best-sleep-trackers/wellue-o2-ring-sleep-tracker-review
- Asleep/SleepRoutine cloud sound SDK: https://docs-en.asleep.ai/docs/system-overview , https://docs-en.asleep.ai/docs/android-get-started
- Sleep Cycle on-device sound SDK (Wake/Light/Deep/REM): https://sdk.sleepcycle.com/android , https://sleepcycle.com/sleep-talk/sound-analysis-android
- Sleep as Android sensors/oximeter/Wear: https://sleep.urbandroid.org/docs/sleep/sleep_tracking.html , https://sleep.urbandroid.org/docs/devices/oximeter.html
- Open HR/HRV staging models to port: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7441407/ , https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10244431/ , https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10590335/ , https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10006886/
