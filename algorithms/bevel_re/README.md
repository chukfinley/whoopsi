# Bevel / Superset — Reverse-Engineered Algorithms

Complete reverse-engineering of the **Bevel** health app (iOS, `com.supersethealth.superset` v3.0.8,
by Superset Health). Decrypted arm64 Swift Mach-O, analyzed with Ghidra + r2 + Swift reflection
metadata. Every numeric constant below was resolved from the actual binary bytes, not guessed.

**What Bevel is:** a *consumer/scoring layer* over Apple Health / Oura / Garmin. It computes **almost
nothing from raw sensors itself** — it reads already-staged sleep, vitals, and workouts out of HealthKit
and applies Whoop-style scores + Biological Age + AI coaching on top. (See `sleep_staging_investigation.md`
and `bevel_web_research.md`: Bevel does **not** stage sleep — Apple Watch does, the "Core" label is the tell.)

## Algorithms extracted (each: `<name>.md` formula+constants+confidence, `<name>.py` runnable port)

| Algorithm | File | Confidence | One-line formula |
|---|---|---|---|
| **Sleep Score** | `sleep` | HIGH | `100·Σ wᵢ·min(1,(ratioᵢ/targetᵢ)^expᵢ)/Σwᵢ`, 6 components (asleep/HRdip/REM/deep/eff/continuity) |
| **Recovery** | `recovery_strain` | HIGH (consts) | `0.40·A+0.30·B+0.30·C+(sleep−50)·0.2+max(atan(resp/10)·30,−30)`, clamp[1,100] |
| **Strain (day)** | `recovery_strain`/`workout_strain` | HIGH | `atan(steps/7000)·16 + atan(workoutUnits/20000)·66` (log saturator), then z-scored |
| **Per-workout strain** | `workout_strain` | HIGH/MED | TRIMP stored at ingest; day = sum + atan saturator |
| **Stress Monitor** | `stress` | HIGH/MED | `0.4·HRscore + 0.6·HRVscore` per-sample; bands low<34≤med<67≤high |
| **Energy Bank** | `energy_bank` | HIGH | battery time-series: charged by recovery+sleep, drained by activity/strain |
| **TDEE / calories** | `tdee` | HIGH | Mifflin–St Jeor BMR + Atwater macros; branches (2500 / BMR·1.4 / BMR+active+10%) |
| **Temp baseline** | `temp_baseline` | HIGH | static sex default 97.9/98.1 °F (NOT a rolling mean) |
| **Nutrition / Food Quality** | `nutrition` | HIGH | `clamp(50 + Σ contributorImpact, 1, 100)` (additive, AHEI-style contributors) |
| **Glucose Score** | `nutrition` | metrics HIGH | Peak / AUC(trapezoid) / Delta vs baselines; final curve config-driven |
| **Biological Age** | `bioage` | HIGH | **PhenoAge = Levine 2018 verbatim** (9 blood markers) + physio/lifestyle hazard ratios |
| **Cardio Load** | `fitness` | HIGH/MED | ATL(7d)/CTL(6wk) EWMA of daily load (Banister), ACWR status |
| **HR zones / HR recovery** | `fitness` | MED | %maxHR / Karvonen HRR boundaries; HRR drop → poor..superior |
| **AI Coaching** | `ai_coaching` | — | Claude (server-side proxy); prompts server-side; full data payload (protobuf) documented |

**Not algorithms (imported verbatim):** sleep stages (Apple Watch/Oura/Garmin), VO2max (Apple Health),
per-workout calories (HealthKit). Strava = OAuth workout import.

## Validation against real Whoop data
`compare_dashboard.py` / `unified_dashboard.py` feed 78 nights of our Whoop sensor data into the
extracted formulas and compare to Whoop's official scores:
- **Recovery (Bevel formula ↔ Whoop): corr 0.71**
- **Sleep score (Bevel ↔ Whoop): corr 0.58**
→ `unified_dashboard.html` (Whoop staging + algo12 staging + Bevel scores side by side).

## Files
- `FINDINGS.md` — data-model + full extraction log
- `bevel_feature_inventory.md` — every Bevel feature (web research)
- `bevel_closure.c`, `bevel_calc.c` — decompiled score-calculator functions
- toolkit: `resolve_dat.py` (vaddr→double), `annotate.py`, `AGENT_BRIEF.md`, `EXTRACT_RECIPE.md`

## Legal
Reverse-engineering for interoperability: EU Directive 2009/24/EC Art. 6 + German UrhG §69e.
No proprietary code redistributed — only independently-derived analysis and clean-room ports.
