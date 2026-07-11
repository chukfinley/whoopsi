"""
Bevel (Superset) TemperatureBaselineDefaultCalculator — pure-Python port.

Reverse-engineered from Superset.app v3.0.8 (arm64).
Source: FUN_100fa4454 (async compute of FUN_100fa4308),
class _TtC8Superset36TemperatureBaselineDefaultCalculator.

KEY FINDING: the class has a single stored field (`userAttributesService`) and NO
skin-temperature history, so it returns a STATIC default skin-temperature baseline
in Fahrenheit, chosen by biological sex, with a stale-data fallback. It is NOT a
rolling mean. See temp_baseline.md for the disassembly evidence + confidence.

All °F constants were read from the binary (contiguous Double table @0x104359130).
"""
from __future__ import annotations
from enum import IntEnum
from typing import Optional

# ---- resolved Fahrenheit constants (binary @0x104359130..0x104359150) ----
BASELINE_A_F      = 97.9   # one sex group (likely male)        [0x130 / 0x148]
BASELINE_B_F      = 98.1   # other sex group (likely female)    [0x138 / 0x140]
BASELINE_STALE_F  = 95.7   # fallback when data is stale         [0x150]

# `valid = days < 65`  (cmp x23, 0x41 ; cset lt)
STALE_THRESHOLD_DAYS = 65


class BiologicalSex(IntEnum):
    """Tag values for the sex enum read at FUN_100fa4454 (w19>>8).

    Exact enum ordering is the documented ambiguity. Convention used here:
      MALE   -> 97.9 F   (sex_lowbyte != 1)
      FEMALE -> 98.1 F   (sex_lowbyte == 1)
      OTHER/UNSPECIFIED == 3 -> secondary-flag dependent
    """
    MALE = 0
    FEMALE = 1
    OTHER = 2
    UNSPECIFIED = 3


def default_temperature_baseline_f(sex: BiologicalSex,
                                   days_since_last_reading: Optional[float] = None,
                                   secondary_flag: bool = True,
                                   special_0x400: bool = False) -> float:
    """Default skin-temperature baseline in Fahrenheit (FUN_100fa4454).

    Args:
        sex: biological sex enum tag.
        days_since_last_reading: age of the relevant data; if >= 65 (or None)
            the universal stale fallback (95.7 F) is returned.
        secondary_flag: the auxiliary boolean used only in the UNSPECIFIED branch
            (binary 'flag != 1 and x20 != 1' gate). Defaults to the common path.
        special_0x400: the '(sexword & 0xff00) == 0x400' special case -> 97.9 F.

    Returns:
        Baseline skin temperature in degrees Fahrenheit.
    """
    valid = (days_since_last_reading is not None
             and days_since_last_reading < STALE_THRESHOLD_DAYS)

    if special_0x400:
        baseline = BASELINE_A_F                       # 97.9  [0x148]
    elif sex == BiologicalSex.UNSPECIFIED:
        if secondary_flag:
            baseline = BASELINE_B_F                   # 98.1  [0x140]
        else:
            baseline = (BASELINE_B_F if sex == BiologicalSex.FEMALE
                        else BASELINE_A_F)            # [0x130 + (8 or 0)]
    else:
        # sex_lowbyte == 1 (FEMALE) -> 98.1 ; else 97.9
        baseline = BASELINE_B_F if sex == BiologicalSex.FEMALE else BASELINE_A_F

    if not valid:
        baseline = BASELINE_STALE_F                   # 95.7  [0x150]
    return baseline


def temperature_deviation_f(measured_skin_temp_f: float, baseline_f: float) -> float:
    """Deviation of a reading from the baseline, in Fahrenheit.

    Downstream (BaselineDeviationChart.swift); stored as
    `temperatureBaselineFahrenheit`. Simple difference.
    """
    return measured_skin_temp_f - baseline_f


# convenience: Fahrenheit <-> Celsius (Bevel stores baseline in F)
def f_to_c(f: float) -> float:
    return (f - 32.0) * 5.0 / 9.0


def c_to_f(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


if __name__ == "__main__":
    print("male, fresh  :", default_temperature_baseline_f(BiologicalSex.MALE, 3))    # 97.9
    print("female, fresh:", default_temperature_baseline_f(BiologicalSex.FEMALE, 3))  # 98.1
    print("male, stale  :", default_temperature_baseline_f(BiologicalSex.MALE, 90))   # 95.7
    print("no data      :", default_temperature_baseline_f(BiologicalSex.MALE, None)) # 95.7
    base = default_temperature_baseline_f(BiologicalSex.FEMALE, 3)
    print("dev (+0.6F)  :", temperature_deviation_f(base + 0.6, base))                # 0.6
