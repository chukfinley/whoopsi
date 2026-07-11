# Bevel Health App — Web Research Findings

**App:** Bevel ("Bevel: All-In-One Health App" / "Bevel: AI Health Coach")
**Maker:** Superset Health (brand: Bevel) — bundle id `com.supersethealth.superset`
**App Store ID:** 6456176249
**Researched:** 2026-06-17

---

## Bottom Line (2 sentences)

**(a) Where sleep stages come from:** Bevel does NOT compute sleep stages itself — it reads already-staged sleep data (Awake / Core / Deep / REM) that the Apple Watch (or Oura/Garmin) writes into Apple HealthKit, then layers its own *derived scores* (Sleep Score, Recovery, Strain) on top of those pre-existing stages and vitals. The "Core" label is Apple HealthKit's exclusive terminology, which is direct confirmation that the stage data is Apple Watch / HealthKit-sourced, not Bevel-computed.

**(b) Why someone would use Bevel:** Bevel's value proposition is being a "Connected Health Coach" — an aggregation + scoring + AI-coaching layer that turns data from wearables and bloodwork into Whoop-style metrics (Strain, Recovery, Biological Age) plus an AI assistant ("Bevel Intelligence"), letting Apple Watch owners get a Whoop-like experience without buying a Whoop.

---

## Q1: Does Bevel compute sleep stages itself, or import already-staged data?

**Answer: It IMPORTS already-staged sleep data. It does not run its own sleep-staging algorithm.**

- Bevel's own help center: *"Bevel relies entirely on Apple Health data"* for overnight vitals; data flows in via HealthKit. (help.bevel.health Data Sources)
- The official model is: when you wear your Apple Watch to sleep, *"the watch sends your sleep data to Apple Health. Bevel then reads that data to display your sleep and calculate your recovery."* (Yahoo/AT&T review quoting Bevel's flow; corroborated by help center)
- Third-party in-depth review: Bevel *"does not record data itself; instead, it relies on the sensors in your Apple Watch or other connected devices via Apple Health"* and can *"pull some data from Garmin or Oura via Apple Health."* (neura.health review)
- The App Store description says Bevel *"analyzes your sleep stages, duration, and interruptions"* — but "analyzes" here means scoring/interpreting the already-staged data, not detecting stages. The same listing clarifies Bevel *"takes the raw data from devices and does its own calculations"* for derived metrics like HRV-based scores — i.e., its compute is on scores, not stage detection.
- **"Core" terminology tell:** Bevel surfaces sleep stages using the labels Awake / Core / Deep / REM. "Core" (instead of "Light") is Apple HealthKit's exclusive naming for `HKCategoryValueSleepAnalysis.asleepCore`. Its presence in Bevel is a strong technical indicator that the stage timeseries is read verbatim from HealthKit, where Apple Watch wrote it.

**Marketing vs. reality:** Marketing ("analyzes your sleep stages") could read as if Bevel detects stages. Technical reality: stages are detected upstream by the Apple Watch (or Oura/Garmin), written to HealthKit, and Bevel consumes them.

## Q2: Does Bevel REQUIRE a wearable? What works with just an iPhone?

**Answer: A wearable is not strictly required, but without one Bevel cannot produce its core sleep/recovery output. Sleep STAGES specifically require a wearable that writes them (Apple Watch / Oura / Garmin).**

- *"Technically the app doesn't require an Apple Watch, but the Apple Watch is the device that sends the most compatible data, particularly sleep data."* (Yahoo review)
- Bevel help center ("Do You Need to Sleep with a Device to Use Bevel?"): *"You can use Bevel without wearing a device during sleep, but wearing a compatible wearable overnight is the best way to get accurate scores."*
- **iPhone-only mode is degraded:** *"Without overnight data like resting heart rate (RHR) and heart rate variability (HRV), Bevel can't generate key metrics such as Sleep Score, Recovery Score, Target Strain, or accurate Cardio Load."* Stage-level hypnograms also require a wearable to populate HealthKit.
- **What still works iPhone-only:** Strength Builder, Biology (biomarkers/biological age from bloodwork), Journal, manual logging (RHR, HRV, SpO2 entered by hand), nap logging, and any feature fed by manual Apple Health entries.

So: phone-only = manual logging + bloodwork/biological-age + workout building. Automatic sleep staging, Sleep Score, and Recovery = wearable required.

## Q3: Bevel's CORE value proposition / headline feature

**Answer: A "Connected Health Coach" — i.e., health-data aggregation + proprietary scoring + AI coaching. Biological Age and bloodwork are a major pillar, but the headline is the aggregation-and-scoring-plus-AI layer, marketed largely as "turn your Apple Watch into a Whoop."**

Bevel.health homepage tagline: *"Make sense of your health data, from wearables to bloodwork, and everything in between."* Emphasis order from the site / App Store:

1. **Health-data aggregation** — connects Apple Watch, Oura, Garmin, Amazfit/Helio, CGMs, plus lab results from 40+ lab/clinical providers.
2. **Proprietary Whoop-style scores** — Recovery Score, Strain Score, Stress Score, Energy Bank, Sleep Score (its own calculations on top of imported raw data/stages).
3. **AI coaching — "Bevel Intelligence"** — *"connects the dots across your data to give you instant feedback and personalized recommendations,"* answers questions, builds training plans.
4. **Biological Age** — estimated from sleep, activity, RHR, etc., improved by uploading blood tests; includes 20-year age projection and biomarker-impact breakdown.

Press framing reinforces it: *"Bevel (Sort of) Makes Your Apple Watch Act Like a Whoop"* (Yahoo/AT&T) — the pitch is Whoop-grade recovery/strain analytics for people who already own an Apple Watch, no extra subscription hardware needed.

## Q4: Explicit statements about reading from Apple Health / on-device analysis

- Help center: *"Bevel relies entirely on Apple Health data"* (overnight vitals via Apple Watch).
- Data-flow paths documented by Bevel:
  - Apple Watch → Apple Health (HealthKit) → Bevel
  - Oura: Oura Ring → Oura App → Oura Cloud → API → Bevel (direct cloud API, not only HealthKit)
  - Garmin: via Garmin Connect and/or Apple Health (can duplicate)
  - Other straps (e.g., Helio) and CGMs: via Apple Health permissions
- Troubleshooting guidance consistently says to verify the data exists in Apple Health first — confirming HealthKit is the foundational source layer, not Bevel's own sensors.
- **No claim of on-device sleep-stage detection anywhere.** Bevel's "own calculations" are explicitly about derived scores (HRV processing, Sleep/Recovery/Strain scoring), not raw stage classification. Bevel ships no sensor and runs no PPG/accelerometer pipeline — it has no raw signal to stage from; it only receives already-classified stages.

---

## Sources

- Bevel official site: https://www.bevel.health/
- Bevel App Store listing: https://apps.apple.com/us/app/bevel-all-in-one-health-app/id6456176249
- Bevel help — "Do You Need to Sleep with a Device to Use Bevel?": https://help.bevel.health/en/articles/10431297
- Bevel help — "Data Sources Troubleshooting": https://help.bevel.health/en/articles/11680065
- Bevel help — "Recovery Troubleshooting": https://help.bevel.health/en/articles/11258241
- Bevel help — "Understanding Biological Age and Confidence": https://help.bevel.health/en/articles/11586369
- Bevel feedback — "Can't see sleep stages" (bug report): https://feedback.bevel.health/bug-reports/p/cant-see-sleep-stages
- Bevel feedback — "Biological age" / "Direct Oura integration": https://feedback.bevel.health/feature-requests/p/biological-age
- Neura Health in-depth review: https://neura.health/insight/bevel-health-app-in-depth-review
- Yahoo/AT&T — "Bevel (Sort of) Makes Your Apple Watch Act Like a Whoop": https://tech.yahoo.com/wearables/articles/bevel-sort-makes-apple-watch-230000160.html
- Autonomous.ai — "Bevel App Review 2026": https://www.autonomous.ai/ourblog/bevel-app-review
