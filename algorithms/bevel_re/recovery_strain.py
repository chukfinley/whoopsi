"""
Bevel / Superset on-device daily-score reconstruction.

Reverse-engineered from the decrypted arm64 Mach-O
(bevel/extracted/Payload/Superset.app/Superset) by disassembling:
  - Recovery: calculateRecoveryMetricsForDay(...)  @ vaddr 0x1010b5484
  - Strain:   calculateDayStrainScore(...)         @ vaddr 0x1010d8720

ALL constants below were decoded from instruction bytes (movz/movk -> fmov, or fmov #imm),
not guessed. See recovery_strain.md for the disassembly addresses and confidence levels.

NOTE (important): the brief's pointed-at functions (1000b6dd0 etc.) are the *GlucoseScoreCalculator*
and body-composition weighted-score template, NOT recovery/strain. The *14.0 / *0.3 constants there
build kilocalorie Measurements, not strain. The real recovery/strain math is reconstructed here.
"""

from __future__ import annotations
import math


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------

def _component_subscore(today: float, baseline: float, scale: float,
                        inverted: bool = False) -> float:
    """One baseline-driven recovery component -> sub-score in [0, 100].

    Reconstructed from 0x1010b5cf0 / 0x1010b6370:

        dev = (today - baseline) / scale          (direct: higher = better, e.g. HRV)
        dev = (baseline - today) / scale          (inverted: lower = better, e.g. RHR)
        if scale == 0: dev = 0
        dev_cap = min(dev, 1.0)                    # cap at +1
        sub = (dev_cap * 0.5 + 0.5) * 100.0        # map [-1,1] -> [0,100]
        if dev < -1.0: sub = 0.0                   # hard floor below -1

    Constants 0.5, 100.0, 1.0, -1.0 are all inline immediates (HIGH confidence).
    `scale` is loaded from the metric/baseline struct at runtime; pass the value
    that saturates the component (the binary uses ~50 as a center/scale).
    """
    if scale == 0:
        dev = 0.0
    else:
        dev = (baseline - today) / scale if inverted else (today - baseline) / scale
    if dev < -1.0:
        return 0.0
    dev_cap = min(dev, 1.0)
    return (dev_cap * 0.5 + 0.5) * 100.0


def recovery_score(
    hrv: float,
    hrv_baseline: float,
    rhr: float,
    rhr_baseline: float,
    sleep_score: float,
    respiratory_rate: float | None = None,
    respiratory_baseline: float | None = None,
    *,
    # weights decoded inline (HIGH): 0x3ecccccd=0.40, 0x3e99999a=0.30 (x2)
    w_hrv: float = 0.40,
    w_rhr: float = 0.30,
    w_sleep: float = 0.30,
    # per-component deviation scales (the binary uses a ~50 center/scale; tune to your data)
    hrv_scale: float = 50.0,
    rhr_scale: float = 50.0,
    sleep_scale: float = 50.0,
) -> float:
    """Reconstructed Bevel recovery score in [1, 100].

    Inputs
    ------
    hrv, hrv_baseline           : today's HRV (e.g. RMSSD ms) and its rolling baseline.
    rhr, rhr_baseline           : today's resting HR and its baseline (lower = better → inverted).
    sleep_score                 : the day's sleep score (0..100); used directly as a sub-score.
    respiratory_rate,
    respiratory_baseline        : optional; drives the bounded atan adjustment term.

    Formula (final combine, 0x1010b69b8..0x1010b6b14, HIGH for weights/clamp):
        score = w_hrv*sub_hrv + w_rhr*sub_rhr + w_sleep*sub_sleep
              + (sleep_score - 50.0) * 0.20           # center nudge term
              + max(atan(resp_dev / 10.0) * 30.0, -30.0)   # resp adjustment, if available
        score = clamp(score, 1.0, 100.0)

    Confidence: the 0.4/0.3/0.3 split, the (x-50)*0.2 term, the atan/10*30 resp term, and the
    [1,100] clamp are HIGH (exact bit patterns). WHICH metric carries 0.4 vs 0.3 is MED — the
    decompile shuffles the three sub-scores through stack slots. HRV→0.40 is the most likely
    assignment (Whoop-style HRV-dominant recovery) but is not byte-certain.
    """
    sub_hrv = _component_subscore(hrv, hrv_baseline, hrv_scale, inverted=False)
    sub_rhr = _component_subscore(rhr, rhr_baseline, rhr_scale, inverted=True)
    # sleep_score is already a 0..100 sub-score; clamp into range for safety.
    sub_sleep = max(0.0, min(100.0, sleep_score))

    score = w_hrv * sub_hrv + w_rhr * sub_rhr + w_sleep * sub_sleep

    # center term: (sleep_score - 50) * 0.20  -- the (x-50)*0.2 nudge seen at 0x1010b69bc..c8.
    # The exact source `x` of this term is one of the components centered at 50; we use sleep_score.
    score += (sub_sleep - 50.0) * 0.20

    # respiratory-rate adjustment: max(atan(dev/10)*30, -30), only when resp data present.
    if respiratory_rate is not None and respiratory_baseline is not None:
        resp_dev = respiratory_baseline - respiratory_rate  # lower resp than baseline = better
        adj = math.atan(resp_dev / 10.0) * 30.0
        adj = max(adj, -30.0)
        score += adj

    # final clamp to [1, 100]
    return max(1.0, min(100.0, score))


# ---------------------------------------------------------------------------
# Strain
# ---------------------------------------------------------------------------

def strain_score(
    zone_seconds: dict[str, float] | list[float],
    workout_strains: list[float] | None = None,
    *,
    recent_day_strains: list[float] | None = None,
) -> dict:
    """Reconstructed Bevel day-strain pipeline.

    The on-device `calculateDayStrainScore` only does, in closed form:
      * accumulate time-in-zone (seconds) per StrainZone {resting, zone1..zone5},
      * durationMinutes = seconds / 60.0          (the ONLY inline float constant: 60.0 = 0x42700000),
      * percentage = zone_seconds / total_seconds,
      * SUM the per-workout strain scores into the day strain (workoutStrainScore),
      * z-score the day strain against the user's recent-strain distribution -> strainZScore.

    The scalar per-zone strain coefficient (TRIMP-like weighting) is NOT inline in this function —
    each workout's `strainScore` is computed upstream and merely summed here. So this reconstruction
    returns the *structure* (zone minutes, percentages, summed strain, z-score) and leaves the
    per-zone strain coefficient as caller-supplied if you sum it yourself.

    Inputs
    ------
    zone_seconds        : seconds spent in each zone. dict keyed by
                          {'resting','zone1','zone2','zone3','zone4','zone5'} or a 6-list in that order.
    workout_strains     : optional list of per-workout strain scores to sum (the workoutStrainScore).
    recent_day_strains  : optional history of recent day-strain scalars; if given, strainZScore is
                          computed as (today - mean) / std over this history.

    Returns
    -------
    dict with: zone_minutes, zone_percentages, total_minutes, day_strain, strain_z_score.

    Confidence: zone bucketing + /60 minutes + percentages = HIGH. day_strain as a SUM of
    workout strains = HIGH (matches the debug string). strain_z_score = MED (inferred: no inline
    mean/std constants, consistent with a runtime rolling baseline).
    """
    ZONES = ['resting', 'zone1', 'zone2', 'zone3', 'zone4', 'zone5']
    if isinstance(zone_seconds, dict):
        secs = {z: float(zone_seconds.get(z, 0.0)) for z in ZONES}
    else:
        secs = {z: float(v) for z, v in zip(ZONES, list(zone_seconds) + [0.0] * 6)}

    total_seconds = sum(secs.values())
    zone_minutes = {z: s / 60.0 for z, s in secs.items()}            # /60.0  (0x42700000)
    total_minutes = total_seconds / 60.0
    zone_percentages = {
        z: (s / total_seconds if total_seconds > 0 else 0.0) for z, s in secs.items()
    }

    # day strain = sum of per-workout strain scores (computed upstream). Passive contribution,
    # if any, should already be included in workout_strains by the caller.
    day_strain = float(sum(workout_strains)) if workout_strains else 0.0

    strain_z_score = None
    if recent_day_strains:
        n = len(recent_day_strains)
        mean = sum(recent_day_strains) / n
        var = sum((x - mean) ** 2 for x in recent_day_strains) / n
        std = math.sqrt(var)
        strain_z_score = (day_strain - mean) / std if std > 0 else 0.0

    return {
        'zone_minutes': zone_minutes,
        'zone_percentages': zone_percentages,
        'total_minutes': total_minutes,
        'day_strain': day_strain,
        'strain_z_score': strain_z_score,
    }


if __name__ == '__main__':
    # smoke test
    print("recovery:", recovery_score(
        hrv=70, hrv_baseline=55,        # HRV above baseline -> good
        rhr=52, rhr_baseline=58,        # RHR below baseline -> good
        sleep_score=82,
        respiratory_rate=14.5, respiratory_baseline=15.0,
    ))
    print("strain:", strain_score(
        zone_seconds={'resting': 3600, 'zone1': 1200, 'zone2': 600,
                      'zone3': 300, 'zone4': 120, 'zone5': 30},
        workout_strains=[8.2, 4.1],
        recent_day_strains=[10.0, 11.0, 9.5, 12.0, 10.5],
    ))
