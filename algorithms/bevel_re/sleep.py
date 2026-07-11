"""
Bevel / Superset on-device Sleep Score — reverse-engineered port.

Source: arm64 Mach-O `Superset` v3.0.8, function 0x1010d6330 (the scorer),
0x1010c27d0 (age/sex targets), 0x1010d6598 (status). Every constant below was
resolved from the binary; see sleep.md for instruction addresses and confidence.

Final formula (clamped to [0, 100], Float32 in app):

    sleep_score = 100 * sum_i( w_i * min(1, (ratio_i / target_i) ** exp_i) )
                        / sum_i( w_i )

over the 6 SleepScoreComponents, skipping any component whose ratio is None
(status == noData), whose weight then drops out of both sums.
"""

from __future__ import annotations

from typing import Optional

# ---- fixed constants (binary-resolved) -------------------------------------

# enum order: asleepRatio, heartRateDipPercentage, remSleepRatio,
#             deepSleepRatio, sleepEfficiency, sleepContinuity
WEIGHTS = [0.35, 0.20, 0.20, 0.10, 0.075, 0.075]   # @0x104361370/0x380 + 0.075 dup
EXPONENTS = [3.0, 2.0, 2.0, 3.0, 15.0, 10.0]       # @0x10434c940/0x104361390/0x3a0

# Fixed targets; positions 1/2/3 are overridden by age/sex (see target_triple).
# slot0=1.0, slot2(REM)=0.20, slot4(eff)=0.97, slot5(continuity)=1.0
FIXED_TARGETS = [1.0, None, 0.20, None, 0.97, 1.0]

# status cutoffs on s = (ratio/target)**exp   @0x1010d6650/0x6660/0x6670
STATUS_EXCELLENT = 0.90
STATUS_GOOD = 0.67
STATUS_FAIR = 0.34


def target_triple(age: Optional[int], sex: Optional[int] = None):
    """Age/sex-adjusted (T_dip, T_rem, T_deep) from FUN_1010c27d0.

    age: years (None -> default bracket). sex bit present in the binary but the
    exact pairing is medium-confidence; values are age-driven and identical for
    the resolved brackets, so `sex` is accepted but unused here.
    Returns (T_dip, T_rem, T_deep).
    """
    if age is None:
        return (0.125, 0.20, 0.255)   # defaults @0x1010c7bc8 / 0x1043612f8
    if age < 30:
        return (0.15, 0.20, 0.30)
    if age < 40:
        return (0.14, 0.20, 0.29)
    if age < 50:
        return (0.13, 0.20, 0.28)
    if age < 60:
        return (0.12, 0.20, 0.27)
    # >=60: binary continues past 0x3b; falls through to the last bracket here.
    return (0.12, 0.20, 0.27)


def component_status(ratio: Optional[float], target: float, exp: float) -> str:
    """Per-component status (FUN_1010d6598)."""
    if ratio is None or target <= 0:
        return "noData"
    s = (ratio / target) ** exp
    if s > STATUS_EXCELLENT:
        return "excellent"
    if s > STATUS_GOOD:
        return "good"
    if s > STATUS_FAIR:
        return "fair"
    return "poor"


def sleep_score(
    asleep_ratio: Optional[float],
    heart_rate_dip: Optional[float],
    rem_sleep_ratio: Optional[float],
    deep_sleep_ratio: Optional[float],
    sleep_efficiency: Optional[float],
    sleep_continuity: Optional[float],
    age: Optional[int] = None,
    sex: Optional[int] = None,
) -> Optional[float]:
    """Compute the Bevel/Superset sleep score in [0, 100].

    Inputs are the 6 SleepScoreComponent *ratios* (the raw measured quantities,
    NOT yet divided by target). Pass None for a component with no data; it is
    skipped exactly as the binary does (weight removed from numerator + Σweight).

    Args:
        asleep_ratio:     total asleep / sleep target (ideal ~1.0).          target 1.0,  exp 3
        heart_rate_dip:   nocturnal HR dip metric.                           target T_dip, exp 2
        rem_sleep_ratio:  REM time / total sleep.                            target 0.20, exp 2
        deep_sleep_ratio: deep (SWS) / total sleep.                          target T_deep,exp 3
        sleep_efficiency: asleep / time-in-bed (e.g. 0.0-1.0).               target 0.97, exp 15
        sleep_continuity: consolidation ratio in ~[0,1] (1.0 = unfragmented).target 1.0,  exp 10
        age:  user age in years (selects T_dip/T_deep). None -> default bracket.
        sex:  optional sex code (binary has a sex bit; not numerically load-bearing here).

    Returns:
        float score in [0, 100], or None if every component is missing
        (the binary's .noData sentinel, i.e. total active weight == 0).
    """
    t_dip, t_rem, t_deep = target_triple(age, sex)

    ratios = [
        asleep_ratio,
        heart_rate_dip,
        rem_sleep_ratio,
        deep_sleep_ratio,
        sleep_efficiency,
        sleep_continuity,
    ]
    targets = [
        FIXED_TARGETS[0],   # 1.0
        t_dip,
        t_rem,              # == FIXED_TARGETS[2] == 0.20
        t_deep,
        FIXED_TARGETS[4],   # 0.97
        FIXED_TARGETS[5],   # 1.0
    ]

    acc = 0.0   # d8: sum of w * min(1, (r/t)^e)
    wsum = 0.0  # d9: sum of active weights

    for ratio, target, weight, exp in zip(ratios, targets, WEIGHTS, EXPONENTS):
        if ratio is None:          # status == noData -> component skipped
            continue
        r = (ratio / target) if target != 0 else 0.0   # percentOfTarget; div-by-0 guard
        s = r ** exp
        if s > 1.0:                # min(1, ...)
            s = 1.0
        acc += weight * s
        wsum += weight

    if wsum <= 0.0:
        return None                # .noData

    score = acc * 100.0 / wsum
    if score > 100.0:
        score = 100.0
    if score < 0.0:
        score = 0.0
    return score


if __name__ == "__main__":
    # Sanity check: a near-perfect night (all ratios at/above target) -> ~100.
    print("perfect:", sleep_score(
        asleep_ratio=1.0, heart_rate_dip=0.16, rem_sleep_ratio=0.22,
        deep_sleep_ratio=0.31, sleep_efficiency=0.98, sleep_continuity=1.0,
        age=28))
    # A mediocre night.
    print("mediocre:", sleep_score(
        asleep_ratio=0.8, heart_rate_dip=0.10, rem_sleep_ratio=0.12,
        deep_sleep_ratio=0.18, sleep_efficiency=0.90, sleep_continuity=0.7,
        age=35))
    # Missing HR dip + continuity.
    print("partial:", sleep_score(
        asleep_ratio=0.9, heart_rate_dip=None, rem_sleep_ratio=0.20,
        deep_sleep_ratio=0.25, sleep_efficiency=0.95, sleep_continuity=None,
        age=45))
