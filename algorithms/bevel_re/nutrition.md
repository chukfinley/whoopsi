# Bevel (Superset) Nutrition Scoring — Reverse-Engineering Findings

App `com.supersethealth.superset` v3.0.8, arm64 Swift Mach-O. All nutrition scoring is
computed **on-device**. Source: Ghidra decompile of the Bevel binary + constant tables
resolved from `__const` via `resolve_dat.py`.

Data model (Swift reflection metadata, from `FINDINGS.md`):
```
DayNutritionScores  { overallScore, glucoseScore, qualityScore, foodScores, aggregateQualityContributors }
FoodQualityScores   { qualityContributors, preFoodQualityScore, postFoodQualityScore }
FoodGlucoseScores   { glucoseScore, glucoseContributors, glucoseMetrics, glucoseBaselines }
AggregateFoodQualityContributorScore { score, percentage }
NutritionScoreCategory { low, fair, optimal }
```

Key functions located:

| addr | role | confidence |
|---|---|---|
| `FUN_1000b6dd0` | **DayNutritionScores builder** (`GlucoseScoreCalculator.swift`, str `scores: nutrition=`). Computes glucose metrics, calls quality aggregator + contributor builder, assembles overall. | structure HIGH, glucose-metric math HIGH, final glucose-score weighting LOW |
| `FUN_100122168` | **Food-Quality aggregator** — `baseline 50 + Σ contributor impacts`, clamp `[1,100]`. | HIGH (byte-confirmed) |
| `FUN_1000d2248` | **Food-Quality contributor descriptor** — switch(contributorCase) → (threshold, weight, maxPoints). | HIGH |

---

## 1. Food Quality Score — HIGH confidence

`FUN_100122168` is the aggregator. Decompile (cleaned):

```
qualityScore = 50.0
for contributor in foodQualityContributorSet:        # iterates a Swift Set (bitset loop)
    qualityScore += impact(contributor)              # per-contributor signed points
qualityScore = clamp(qualityScore, 1.0, 100.0)       # min(100, max(1, ...))
return qualityScore
```

Byte-confirmed at `0x1000b6dd0`-region:
- `dVar21 = 50.0` initial baseline (line 67 of decompile).
- final clamp: `dVar22 = min(100.0, dVar21); return (dVar21 >= 1.0) ? dVar22 : 1.0` → `clamp[1,100]`.

### Contributors + weights (table `@0x1042bd5c0`, resolved)

The contributor enum (string table `@0x104579f20`) and its per-case descriptor (from the
`switch(param_2)` in `FUN_1000d2248`). Each case yields a tuple
`(threshold, weight, maxImpactPoints)`:

| case | contributor | weight | maxImpact (sign) | kind |
|---:|---|---:|---:|---|
| 0 | `nutsSeedsLegumes` | 0.10 | +10 | beneficial |
| 1 | `vegetables`       | 0.06 | +10 | beneficial |
| 2 | `fruit`            | 0.05 | +10 | beneficial |
| 3 | `wholeGrains`      | 0.06 | +10 | beneficial |
| 4 | `fishSeafood`      | 0.03 | +10 | beneficial (3-payload) |
| 5 | `healthyOilUse`    | 0.07 | +10 | beneficial |
| 6 | `redMeat`          | 0.09 | −5  | detrimental |
| 7 | `processedMeat`    | 0.05 | −10 | detrimental |
| 8 | `excessSugar`      | 0.10 | −10 | detrimental (threshold 0.05) |
| 9 | `excessSodium`     | —    | −5  | detrimental, grams thresholds 1.5 g / 2.3 g |
| 10| `excessSodium`(alt)| —    | −10 | detrimental, grams thresholds 0 g / 14 g |

Notes / ambiguities:
- The **weight is the 2nd element** of each descriptor pair (`_UNK_*` slot). The 1st element
  is 0.0 for every contributor **except** `excessSugar` (0.05) — likely a lower threshold below
  which sugar is ignored.
- `maxImpact` = ±5/±10 is the cap on each contributor's signed contribution to the 50-baseline.
  Beneficial contributors add up to +10; `redMeat`/`excessSodium`(case 9) subtract up to −5;
  `processedMeat`/`excessSugar`/`excessSodium`(case 10) subtract up to −10.
- Cases 9 & 10 (`excessSodium`) build `NSUnitMass` gram `Measurement`s (1.5 g, 2.3 g for case 9;
  0 g, 14 g for case 10) — sodium thresholds in grams. Two cases ⇒ two sodium sub-rules
  (e.g. moderate vs high). Exact selection logic = MED.
- **How weight × value → impact is NOT fully resolved.** The aggregator's post-switch path stores
  the descriptor into a multi-payload enum and adds a per-contributor `dVar22`. The most consistent
  reading: each contributor reports a *percentage of its goal met* (`thresholdPercentage`,
  `previousPercentage` coding keys exist), and `impact = clamp(weight·100·(pct − ref), −cap, +cap)`,
  i.e. weight scales a goal-deviation into points, capped at ±maxImpact. The `weight·100` reading
  is inferred (weights 0.03–0.10 × 100 = 3–10 points ≈ the ±5/±10 caps), **confidence MED**.
- `preFoodQualityScore` / `postFoodQualityScore`: the score is evaluated **before and after** a
  logged food is added, so the per-food impact = post − pre (drives
  `CoachingFoodQualityScoreContributorImpact{previousValue,currentValue,impactOnScore,maxedOut}`).
  `maxedOut` = the ±cap was hit.

Sum of the 8 plain weights = 0.55 (0.10+0.06+0.05+0.06+0.03+0.07+0.09+0.05+0.10 incl. sugar = 0.61).
They do **not** sum to 1.0 — consistent with an *additive points-around-50* model, not a
convex weighted mean.

---

## 2. Glucose Score — metrics HIGH, score-mapping LOW

`FUN_1000b6dd0` computes three glucose **metrics** from the CGM sample array, matching the
3 `glucoseContributors` (`FUN_1000c2cf4`/`FUN_1000c2e78` label builders):

| contributor (case) | metric | computed as |
|---|---|---|
| 0 `Peak`     | peak glucose (mg/dL) | max over samples |
| 1 `Exposure` | area-under-curve / total exposure | Σ (4-sample trapezoid blocks) × interval — "total duration and level at which blood sugar stays elevated" (str `@0x4579c70`) |
| 2 `Delta`    | glucose delta / excursion | post-meal rise vs baseline |

Byte-confirmed: the disasm at `0x1000b84c4`-region sums glucose samples in 4-element blocks
(`fadd d0,d12,d0; +d2; +d1; +d3`) → the Exposure/AUC accumulator, then `fmul d8,d8,d11`
scales by an interval, and `fadd d9,d12,d13` combines two running sums. These are
`glucoseMetrics`.

`FoodGlucoseScores` also carries `glucoseBaselines`. The score is
`glucoseScore = f(glucoseMetrics, glucoseBaselines)` — each metric compared to a personal
baseline, mapped into a sub-score, combined. **The exact weights/curve for that final mapping
were NOT recovered** — no inline weight table feeds the glucose sub-scores (all the doubles in
the function are loaded from the sample/baseline arrays, not constants). The glucose
range-band strings (`Glucose.range.{veryLow,low,fair,excellent,elevated,high,poor}`) confirm a
banded mapping of glucose level → category, but the numeric band edges live in baseline/config
data, not as binary constants.

`glucose_score()` in `nutrition.py` is therefore a **documented placeholder** implementing the
most plausible structure (each metric → 0..100 sub-score vs baseline, equal-weight mean),
flagged LOW confidence for calibration against real data.

---

## 3. Overall Day Nutrition Score — MED confidence

`FUN_1000b6dd0` produces `DayNutritionScores{overallScore, glucoseScore, qualityScore, ...}`.
It calls the quality aggregator (`FUN_100122168` @ `0x1000b9df8`) and the contributor builder,
then assembles the struct. No inline weighting constant (e.g. 0.5/0.5) was isolated in the
overall-combine path — the decompile there is object-construction soup.

Most plausible combination (consistent with the data model and Bevel's UX where a day with no
CGM still shows a nutrition score):
```
overallScore = qualityScore                      if no glucose data
             = mean(qualityScore, glucoseScore)   if glucose data present   # weight split UNRESOLVED
```
**Confidence MED.** The 50/50 split is an assumption; could be a fixed weighted blend.

### Category thresholds — UNRESOLVED

`NutritionScoreCategory{low, fair, optimal}` (labels `NUTRITION_poor/fair/optimal`,
"LOW < FAIR < OPTIMAL"). The label-switch functions (`FUN_101874b3c` etc.) consume an
already-computed enum (0=low,1=fair,2=optimal); the score→category cutoffs are computed in the
inlined category initializer and were **not** isolated as binary constants. Typical Bevel-style
cutoffs would be on a 0–100 scale (e.g. <50 low, 50–80 fair, ≥80 optimal) — `nutrition.py`
uses those as a **placeholder**, flagged for empirical calibration.

---

## Confidence summary

| Output | Confidence | What's solid / what's not |
|---|---|---|
| Food quality: baseline 50, clamp [1,100], additive | **HIGH** | byte-confirmed |
| Food quality: contributor list + per-contributor weights + ±caps | **HIGH** | table `@0x1042bd5c0` resolved, enum strings matched |
| Food quality: weight→impact transform (×100·deviation) | **MED** | inferred from weight magnitudes vs caps |
| Glucose: 3 metrics (peak/exposure/delta) | **HIGH** | disasm-confirmed AUC summation |
| Glucose: metric→score mapping + baselines | **LOW** | no binary constants; baseline-driven |
| Overall: combination of quality+glucose | **MED** | mean() assumed, split unresolved |
| Category low/fair/optimal cutoffs | **LOW (placeholder)** | not in binary as constants |
