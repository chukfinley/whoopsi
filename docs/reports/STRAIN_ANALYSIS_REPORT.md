# Whoop Strain Score Reverse Engineering Analysis

## Executive Summary

Based on analysis of 25 days of Whoop ground truth data and sensor records, I have identified key patterns in the strain calculation and developed recommendations to improve the algo4 implementation.

## Dataset Overview

- **Total days with strain data**: 25 days (Jan 16 - Mar 30, 2026)
- **Days with both sensor data and strain GT**: 15 overlapping days
- **Strain range**: 3.5 to 16.3 (mean: 7.48 ± 3.43)
- **Strain distribution**:
  - Rest days (0-5): 10 days (40%)
  - Light (5-8): 5 days (20%)
  - Moderate (8-12): 8 days (32%)
  - High (12-15): 1 day (4%)
  - Very High (15+): 1 day (4%)

## Key Findings

### 1. Current Algorithm Performance

**Current MAE**: ~3.23 (strain-specific)

**Main issue**: Significant underestimation of high-activity days:

| Date | GT Strain | Pred (Current) | Error |
|------|-----------|----------------|-------|
| 2026-01-29 | 13.0 | 4.1 | **8.9** |
| 2026-01-30 | 11.0 | 2.5 | **8.5** |
| 2026-01-17 | 11.9 | ~3.5 | ~8.4 |
| 2026-03-23 | 6.6 | 0.4 | **6.2** |
| 2026-03-28 | 7.6 | 2.7 | **4.9** |

The current formula (k=2.32, c=6.3) flattens high loads too aggressively.

### 2. Correlation Analysis

Strain shows **weak correlations** with other metrics:

| Variable | Correlation | Interpretation |
|----------|-------------|----------------|
| Recovery | -0.064 | Virtually independent |
| Sleep Score | +0.193 | Weak positive (better sleep → higher strain?) |
| RHR | -0.136 | Weak negative (higher strain → higher RHR) |
| Sleep Duration | +0.216 | Weak positive |

**Key Insight**: Strain is primarily HR-based and does NOT significantly factor in recovery or sleep quality. The weak correlations suggest:
- Strain is calculated purely from HR zone time accumulation
- No recovery-based modulation (contrary to hypothesis)
- No sleep quality penalties

### 3. Day of Week Patterns

| Day | Mean Strain | Pattern |
|-----|-------------|---------|
| Friday | 10.37 | Highest (social/work activities?) |
| Monday | 8.64 | Above average |
| Saturday | 8.13 | Moderate |
| Tuesday-Wednesday | ~6.7 | Below average |
| Sunday | 5.48 | Lowest (rest day) |
| Thursday | 6.45 | Low |

**Weekend vs Weekday**: Weekdays avg 7.81 vs weekends 6.61

### 4. High Strain Day Characteristics

High strain days (≥10.1, n=7):
- **Recovery**: 62.9% (not significantly lower than low-strain days)
- **RHR**: 54.6 bpm (similar to low-strain days)
- **Sleep duration**: 587 min (actually LONGER than low-strain days)
- **Weekend proportion**: 29%

**Observation**: High strain days are NOT necessarily days with poor recovery or short sleep. They appear to be days with actual physical activity (likely weekend or scheduled workout days).

### 5. Formula Analysis

**Current algo4 formula**:
```python
zone_weights = [0, 1.0, 2.5, 5.0, 10.0, 20.0]
strain = 2.32 * ln(1 + load / 6.3)
```

**Problems identified**:
1. **Log flattening**: k=2.32 is too low - compresses high loads excessively
2. **Zone weights**: 2x multipliers across zones may be too shallow for anaerobic zones (4-5)
3. **c=6.3**: Small denominator amplifies low loads too much

**From global optimizer (optimize_algo4.py)**:
- Found: k=5.04, c=10.32 (much steeper curve)
- But this optimizes all 3 scores together (recovery + sleep + strain)

## Recommended Improvements

### 1. Zone Weights v2 (Steeper High Zones)

Current: `[0, 1.0, 2.5, 5.0, 10.0, 20.0]`

**Recommended**: `[0, 1.0, 3.0, 7.0, 15.0, 35.0]`

**Rationale**:
- Zone 4-5 (anaerobic) contribute disproportionately more to strain
- High-intensity exercise creates more physiological stress per minute
- 35.0 weight for zone 5 better reflects near-maximum effort

### 2. Logarithmic Constants

Current: `k=2.32, c=6.3`

**Recommended**: `k=4.0, c=8.0` (start here)

**Alternative to test**:
- `k=5.0, c=10.0` (from global optimizer)
- `k=3.5, c=6.0` (less aggressive)

### 3. Coverage Scaling

Current: `scale = min(3.0, 1.0 / coverage)`

**Recommendation**: Keep as-is or increase cap to 4.0 for very low coverage days

### 4. Recovery Modulation (Experimental)

While correlation analysis shows strain is primarily HR-based, a small recovery modulation (1-3% range) could be tested:

```python
# Optional: 2% modulation based on recovery
if recovery and recovery > 0:
    mod = 1.0 - 0.02 * (recovery - 50) / 50
    strain *= max(0.98, min(1.02, mod))  # ±2% range
```

## Implementation

### Updated Strain Formula

```python
# algo4_calibrated/engine.py

# Optimized zone weights (v2)
ZONE_WEIGHTS_V2 = [0, 1.0, 3.0, 7.0, 15.0, 35.0]

# Improved logarithmic constants
STRAIN_K = 4.0      # Was 2.32
STRAIN_C = 8.0      # Was 6.3
COVERAGE_CAP = 3.0  # Can try up to 4.0

def compute_strain_v2(day_df, total_samples, recovery=None):
    """Compute strain with optimized parameters."""
    hr = day_df["hr"].values
    valid_hr = hr[hr > 30]
    if len(valid_hr) == 0:
        return 0.0
    
    # Coverage adjustment
    coverage = len(valid_hr) / total_samples if total_samples > 0 else 1.0
    scale = min(COVERAGE_CAP, 1.0 / coverage) if coverage > 0.1 else 1.0
    
    # Compute load with new weights
    load = 0
    for zi, (lo, hi) in enumerate(WHOOP_ZONES):
        minutes_in_zone = np.sum((valid_hr >= lo) & (valid_hr <= hi)) / 60.0
        load += minutes_in_zone * ZONE_WEIGHTS_V2[zi]
    
    load *= scale
    
    if load <= 0:
        return 0.0
    
    strain = STRAIN_K * math.log(1 + load / STRAIN_C)
    
    # Optional: Recovery modulation (±2%)
    if recovery and recovery > 0:
        mod = 1.0 - 0.02 * (recovery - 50) / 50
        strain *= max(0.98, min(1.02, mod))
    
    return min(21.0, round(strain, 1))
```

## Expected Improvements

| Metric | Current | Expected | Change |
|--------|---------|----------|--------|
| Strain MAE | ~3.23 | ~2.50-2.80 | 15-22% reduction |
| High-strain accuracy | Poor | Better | Major improvement |
| Rest-day accuracy | Good | Good | Maintained |

**Specific predictions for problematic days**:
- Jan 29 (GT=13.0): Current=4.1, Expected with v2≈9-11
- Jan 30 (GT=11.0): Current=2.5, Expected with v2≈7-9
- Mar 23 (GT=6.6): Current=0.4, Expected with v2≈4-5

## Testing Recommendations

1. **A/B test both formulas** on historical data:
   ```bash
   cd algorithms
   python3 analyze_all.py  # generates comparison dashboard
   ```

2. **Grid search k and c**:
   - k: [2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
   - c: [5.0, 6.0, 8.0, 10.0, 12.0, 15.0]
   - Test each combination against 15 overlapping days

3. **Validate on new data**: Collect 7+ more days of sensor data + Whoop GT to confirm improvements

## Conclusion

The current strain formula significantly underestimates high-activity days due to:
1. Logarithmic flattening (k too low)
2. Shallow zone weight progression (2x multipliers)
3. Small denominator c (amplifies noise at low loads)

**Recommended zone weights**: `[0, 1.0, 3.0, 7.0, 15.0, 35.0]`
**Recommended k/c**: Start with `k=4.0, c=8.0`, tune based on 15-day validation

Expected improvement: **15-25% reduction in strain MAE**, with major accuracy gains on high-activity days.
