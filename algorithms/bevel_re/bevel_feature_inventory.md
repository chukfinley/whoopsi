# Bevel Health App — Complete Feature & Metric Inventory

**App:** Bevel: All-In-One Health App (a.k.a. "Bevel: AI Health Coach / Companion")
**Vendor:** Superset Health, Inc. (supersethealth)
**Platform:** iOS (App Store id `6456176249`); companion watchOS app
**Site / docs:** bevel.health · docs.bevel.health · help.bevel.health · feedback.bevel.health
**Compiled:** 2026-06-17

Bevel positions itself as a layer **on top of Apple Health** plus direct wearable integrations (Apple Watch, Garmin, Oura, Strava). It mostly does not produce raw sensor data itself — it ingests HR/HRV/RHR/SpO2/temp/steps/sleep-stages from wearables via HealthKit and computes its own composite scores. Several scores require a **60-day personal baseline** before they stabilize.

---

## 1. Core Daily Scores

| Metric | What it measures | Inputs | Scale / Range | Methodology (as stated) | Data source |
|---|---|---|---|---|---|
| **Recovery Score** | Body's readiness to perform / take on physical challenges | Sleep Score, HRV (during sleep), RHR, wrist/body temperature, respiratory rate, SpO2 (blood O2) | 1–100% | Computed once each morning after sleep data is available. Combines the 6 physiological inputs; each compared to personal 60-day baseline. Needs 2 full nights before appearing. Weights not disclosed. | Wearable |
| **Sleep Score** | How well you actually rested | Sleep stages, total duration, interruptions/disruptions, HRV + RHR during sleep | 1–100 (single number) | Condenses stages, duration, consistency vs 60-day baseline. Requires complete sleep data incl. HRV+RHR. Calibrates over 2–6 weeks. | Wearable |
| **Strain Score** | How hard the body worked across the day (physical exertion) | Time in personalized HR zones (primary driver), exercise intensity, workout duration, plus passive: motion, step count, all-day HR | 0–100%+ (logarithmic, **no upper cap**; 100% ≈ a high-intensity workout) | Active strain (workouts) + passive strain (daily movement). Rises logarithmically. Personalized to recovery/sleep. | Wearable |
| **Target Strain** | Recommended daily strain goal | Historical strain patterns, recent Recovery scores, activity trends | Same scale as Strain | High recovery + low recent strain → higher target; consecutive high-strain days or poor recovery → lower target. | Derived |
| **Stress Score / Stress Monitor** | Degree of *mental* stress shown physiologically | Heart rate + HRV (all-day, daytime), respiratory rate; **movement isolated/filtered out** | 0–100 (lower = relaxed, higher = stressed) | Real-time score. Combines HR & HRV while removing movement artifacts. Maps stress over activities (sleep, workouts, daily life). Reports time spent at each stress level → daily highest / lowest / average. Stress HRV is collected throughout the day (vs Recovery HRV during sleep). | Wearable |
| **Energy Bank (Energy / Energy Budget)** | Cumulative energy level — "body's battery" — building & draining through the day | Combines Recovery + Sleep + Strain + Stress | Battery-style cumulative metric | Single composite of the 4 core scores; visualizes energy build/drain over the day. | Derived |

---

## 2. Physiological Sub-Metrics (wearable-derived)

| Metric | What it measures | Inputs | Scale / Range | Methodology | Source |
|---|---|---|---|---|---|
| **HRV** | Beat-to-beat variation; nervous-system adaptability/recovery | Inter-beat intervals during sleep (deepest stages by default) for Recovery; all-day for Stress | ms, vs 60-day baseline | **RMSSD by default** (SDNN selectable). Recovery HRV measured in sleep for a standardized daily baseline. | Wearable |
| **Resting Heart Rate (RHR)** | Baseline heart rate (lower = better) | HR during sleep/rest | bpm, vs baseline | Required for Recovery & Sleep scores. | Wearable |
| **Respiratory Rate** | Breathing frequency during sleep | Sleep monitoring | breaths/min (12–20 normal adult) | Tracked during sleep; feeds Recovery. | Wearable |
| **Blood Oxygen (SpO2)** | Oxygen saturation supporting muscle repair | Wearable SpO2 | % | Recovery input. | Wearable |
| **Wrist / Body Temperature** | Temperature stability (spikes flag illness/stress) | Wearable skin temp | °, deviation from baseline | Recovery input. | Wearable |

---

## 3. Sleep Detail Features

| Feature | What it does | Source |
|---|---|---|
| **Sleep stage analysis** | Breakdown into stages (light/deep/REM/awake) feeding Sleep Score | Wearable |
| **Smart Alarm** | Wakes user during a lighter sleep cycle within a window | Wearable + app |
| **Sleep duration / interruptions** | Total time asleep and disruption count | Wearable |

---

## 4. Nutrition

| Metric | What it measures | Inputs | Scale / Range | Methodology | Source |
|---|---|---|---|---|---|
| **Nutrition Score** | Continuous evaluation of diet quality / metabolic health | Food Quality Contributors + Glucose Impact (if CGM) | 1–100 daily | Day starts "locked"; appears after enough calories logged; updates as meals added. Based on **Alternate Healthy Eating Index (AHEI)** (Harvard). Only foods logged *in Bevel* are scored (not Apple Health imports). | Manual log (+ optional CGM) |
| **Food Quality (Contributors)** | Per-food points added/subtracted | Vegetables, whole grains, healthy fats (+); processed meat, excess sugar (−) | Point contributors per entry | Component of Nutrition Score; shown on each food log entry. | Manual log |
| **Glucose Impact / Glucose Score** | How food choices affect blood sugar through the day and after meals | CGM glucose response | Contributes to Nutrition Score | Requires CGM; based on personal baselines — up to ~20 logged meals to become accurate. Without CGM, score = Food Quality only. | CGM (wearable) |
| **Calories** | Daily energy intake vs goal | Logged meals | kcal | Goal-based tracking. | Manual log |
| **Macros** (protein, carbs, fat) | Macronutrient intake vs targets | Logged meals | g vs target | Settable targets. | Manual log |
| **Micronutrients / nutrients** | Specific nutrients beyond macros (fiber, sugar, etc.) | Logged meals | vs target/limit | Settable target or limit goals. | Manual log |
| **Logging methods** | Barcode scan, image/photo search, recipe creation, "describe meal" (AI), 6M+ food database | — | — | — | Manual |

---

## 5. Biology / Biological Age

| Metric | What it measures | Inputs | Scale / Range | Methodology | Source |
|---|---|---|---|---|---|
| **Biological Age (BioAge)** | Physiological age vs chronological age | Bloodwork (PhenoAge) + physiological biomarkers (sleep, fitness, activity, RHR) + lifestyle biomarkers | Years (± vs real age) | Recalculated **weekly**. Requires 18+, age & sex. ~20 days of device data to baseline. | Blood + wearable + habits |
| **Blood biomarker component (PhenoAge)** | Mortality-risk-weighted composite of 9 labs | Albumin, Creatinine, Glucose, hs-CRP, Lymphocyte %, MCV, RDW, ALP, WBC count (+ chronological age) | Years | **Levine PhenoAge** (Dr. Morgan Levine, Yale), validated on NHANES, ages 20–84; strongest in middle-aged/older adults. | Blood test |
| **Confidence score** | Reliability of the BioAge estimate | Recency/completeness of blood + physiological + lifestyle data | Confidence level | Blood: "Up to date" (<3mo, full weight) / "Refresh suggested" (6–12mo, discounted) / "Missing" (>1yr). Physio/lifestyle: "Up to date" (20+/30 days) / "Calibrating" (1–19 days) / "Missing". Results <6mo full weight, older discounted progressively. | Derived |
| **Biomarker tracking (100+)** | Broad lab panel across body systems | Uploaded lab results | Per-marker values/ranges | Categories: Metabolic (HbA1c, Fasting Insulin), Cardiovascular (ApoB, Lipoprotein(a)), Hormonal, Nutritional/Inflammatory (Ferritin, Omega-3). | Blood test (manual upload) |
| **Health Records** | Import & store labs, clinical notes, imaging, prescriptions | Uploaded documents | — | Feeds biomarkers/BioAge. | Manual upload |

---

## 6. Fitness / Body

| Metric | What it measures | Inputs | Scale / Range | Methodology | Source |
|---|---|---|---|---|---|
| **VO2 Max** | Cardiorespiratory fitness | Pulled **directly from Apple Health** (Bevel does not compute it) | ml/kg/min | Bevel benchmarks the imported value against an age/sex reference dataset. | Wearable (HealthKit) |
| **Cardio Load** | Activity intensity / cardiovascular strain over time | Workout HR, intensity | Load metric | Train-in-zone guidance for aerobic fitness. | Wearable |
| **HR Zones** | Time in personalized heart-rate zones | Max HR / personalized zones, workout HR | 5 zones | Primary driver of Strain; basis for cardio guidance. | Wearable |
| **Steps / Activity** | Daily step count & movement | Wearable/phone | count | Feeds passive Strain; dedup across Oura/Apple. | Wearable |
| **Workouts** | Logged/auto exercise sessions | HR, duration, type | per-session strain | Active strain; syncs watch↔phone. | Wearable |
| **Calories / Active + Resting Energy** | Energy burned | Wearable energy data | kcal | TDEE-style daily energy (active + resting); imported. | Wearable |
| **Strength Builder** | Guided strength training, 700+ exercises | User-selected plans | reps/sets, muscular strain | Custom plans, real-time feedback, per-muscle strain; watch↔phone sync. | App + wearable |
| **Body Composition** | Body-fat % and lean body mass trends | Imported body-comp data (e.g. smart scale via HealthKit) | %, mass | 7-day smoothed trendline + 30-day projection for body fat % & lean mass. | Wearable/scale |
| **Cycle Tracking** | Menstrual cycle predictions & logging | Manual + physiological signals | cycle phases | Predictions and logging. | Manual + wearable |

---

## 7. Journal, Insights & Coaching

| Feature | What it does | Inputs | Methodology | Source |
|---|---|---|---|---|
| **Journal / Factors / Tags** | Track lifestyle factors and habits | Manual tags + **automatic tags** (e.g. hydration, sunlight, screen time) showing daily progress | Connects daily habits to health trends. | Manual + auto |
| **Hydration / Sunlight / Screen-time logging** | Specific journalable factors | Manual entries | Used to explain why days felt different. | Manual |
| **Journal Insights / Correlations** | Surfaces relationships between habits and metrics | Journal + score history | Presented as **signals, not conclusions**; labels like "Limited nutrient" / "Met nutrient goal". | Derived |
| **Bevel Intelligence (AI Coach)** | Personalized coaching, proactive check-ins, scheduled insights | All app data | 4 personalities: **Data Nerd, Guardian, Friend, Commander**. Generates custom visual artifacts from health data to explore metric relationships. | AI/derived |

---

## Input-requirement summary

| Requires a **wearable** | Requires a **blood test** | Requires **manual input** |
|---|---|---|
| Recovery, Sleep, Strain, Stress, Energy Bank, HRV, RHR, Respiratory Rate, SpO2, Temperature, VO2 Max, Cardio Load, HR Zones, Steps, Workouts, Active/Resting Energy, Body Composition (scale) | PhenoAge blood component, 100+ biomarkers, full-confidence Biological Age | Nutrition Score, Food Quality, Calories, Macros, Micronutrients (food logging); Health-record/lab uploads; Journal factors/tags; Cycle tracking (partly); CGM pairing for Glucose Impact |

*Biological Age and its Confidence score use all three input types simultaneously (wearable + blood + habits/manual).*

---

## Sources

- App Store listing — https://apps.apple.com/us/app/bevel-all-in-one-health-app/id6456176249
- Getting Started — https://docs.bevel.health/getting-started
- Recovery Common Questions — https://help.bevel.health/en/articles/11258177
- Common Questions (metrics) — https://help.bevel.health/en/articles/11257601
- What is Recovery Score? — https://www.bevel.health/blog/what-is-recovery-score
- What is Strain Score? — https://www.bevel.health/blog/what-is-strain-score
- The Basics: Stress Monitor — https://www.bevel.health/blog/stress-monitor
- The Basics: Heart Rate Variability — https://www.bevel.health/blog/the-basics-heart-rate-variability
- Energy Bank announcement — https://x.com/bevel_health/status/1788981427700105465
- The Basics: Nutrition Score — https://www.bevel.health/blog/the-basics-nutrition-score
- Bevel 2.0 — Introducing the Nutrition Score — https://docs.bevel.health/release-notes/b/F13E15B4-F979-4057-BC2B-CE7B5E5EFAE2/Feb-5-2025-Bevel-2.0---Introducin
- Nutrition category (help) — https://help.bevel.health/en/categories/2304705-nutrition
- Blood Biomarkers (PhenoAge) — https://www.bevel.health/blog/blood-biomarkers
- Understanding Biological Age and Confidence — https://help.bevel.health/en/articles/11586369
- Introducing Biology (release notes) — https://docs.bevel.health/release-notes/b/B8960E94-5FFA-4E19-B9B8-3AD357924457/Jun-28-2024-Introducing-Biology
- Strength Builder (release notes) — https://docs.bevel.health/release-notes/b/B82967CA-11CA-486D-A5A7-2B1B48A1EE4C/Mar-11-2024-Strength-Builder
- VO2 max feature request (confirms VO2 pulled from Apple Health) — https://feedback.bevel.health/feature-requests/p/vo2-max
- Membership & Pricing — https://help.bevel.health/en/articles/11583937
- Bevel 2025 home — https://www.bevel.health/2025-home
- Neura Health review — https://neura.health/insight/bevel-health-app-in-depth-review
- Autonomous review — https://www.autonomous.ai/ourblog/bevel-app-review
