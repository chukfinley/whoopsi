"""
Bevel (Superset) TDEE / calorie calculator — pure-Python port.

Reverse-engineered from Superset.app v3.0.8 (arm64).
  - BMR:    Mifflin-St Jeor          (FUN_1013adb40)
  - Active: Atwater-weighted macros  (FUN_1013adff8 + FUN_1013ade34)
  - TDEE:   3-branch aggregation     (FUN_100137438 / FUN_1001376a8)

All numeric constants were resolved from the binary, not guessed.
See tdee.md for the decompilation evidence and confidence levels.
"""
from __future__ import annotations
from typing import Sequence, Optional
import math

# ---- resolved constants (from binary) ----
BMR_W_WEIGHT = 10.0      # kcal per kg
BMR_W_HEIGHT = 6.25      # kcal per cm
BMR_W_AGE    = 5.0       # kcal per year (subtracted)
BMR_OFF_MALE = 5.0       # 0x1013adb40 inline
BMR_OFF_FEMALE = -161.0  # 0x1013adb40 inline

ATWATER_PROTEIN = 4.0    # 0x10437a7b8[0]
ATWATER_FAT     = 9.0    # 0x10437a7b8[1]
ATWATER_CARBS   = 4.0    # inline 4.0
MACRO_W_CARBS   = 0.25   # inline 0.25
MACRO_W_PROTEIN = 0.07   # 0x10437a7c0[0] (double)
MACRO_W_FAT     = 0.03   # 0x10437a7c0[1] (double)
MEAN_GATE       = 0.8    # 0x1042b8c18 (validity gate in FUN_1013ade34)

TDEE_FALLBACK   = 2500.0     # no-data default (kcal)
TDEE_BMR_FACTOR = 1.4        # BMR-only activity multiplier
TDEE_EXTRA_PCT  = 0.1        # +10% adjustment (0x1042b9460)


def bmr_mifflin_st_jeor(weight_kg: float, height_cm: float, age_years: float,
                        is_female: bool) -> float:
    """Mifflin-St Jeor BMR in kcal/day (FUN_1013adb40)."""
    sex_offset = BMR_OFF_FEMALE if is_female else BMR_OFF_MALE
    return (weight_kg * BMR_W_WEIGHT + height_cm * BMR_W_HEIGHT) \
        - age_years * BMR_W_AGE + sex_offset


def _valid_mean(samples: Sequence[float], gate: float = MEAN_GATE) -> float:
    """Mean of finite samples (FUN_1013ade34).

    The binary filters out non-finite values, then if the *fraction* of valid
    samples is below `gate` (0.8) it returns 0.0; otherwise the arithmetic mean.
    """
    if not samples:
        return 0.0
    finite = [x for x in samples if math.isfinite(x)]
    if not finite:
        return 0.0
    if len(finite) / len(samples) < gate:
        return 0.0
    return sum(finite) / len(finite)


def active_energy_from_macros(protein_g: Sequence[float],
                              carbs_g: Sequence[float],
                              fat_g: Sequence[float]) -> float:
    """Atwater-weighted macro energy term (FUN_1013adff8).

    Each macro is a list of per-day gram values; they are averaged
    (validity-gated) then combined with Atwater factors and Bevel weights.
    """
    p = _valid_mean(protein_g)
    c = _valid_mean(carbs_g)
    f = _valid_mean(fat_g)
    term_carbs   = (c * ATWATER_CARBS)   * MACRO_W_CARBS
    term_protein = (p * ATWATER_PROTEIN) * MACRO_W_PROTEIN
    term_fat     = (f * ATWATER_FAT)     * MACRO_W_FAT
    return term_carbs + term_protein + term_fat


def compute_tdee(weight_kg: Optional[float] = None,
                 height_cm: Optional[float] = None,
                 age_years: Optional[float] = None,
                 is_female: bool = False,
                 protein_g: Sequence[float] = (),
                 carbs_g: Sequence[float] = (),
                 fat_g: Sequence[float] = (),
                 apply_extra_margin: bool = True) -> float:
    """Total Daily Energy Expenditure in kcal (FUN_100137438 / FUN_1001376a8).

    Branches (mode flags in the binary are HK-availability booleans):
      - no body data            -> 2500.0
      - BMR only (no macro data)-> BMR * 1.4
      - full                    -> round(BMR + active + extra)
                                   extra = (BMR+active)*0.1 if apply_extra_margin
    """
    if weight_kg is None or height_cm is None or age_years is None:
        return TDEE_FALLBACK

    bmr = bmr_mifflin_st_jeor(weight_kg, height_cm, age_years, is_female)

    have_macros = bool(protein_g) or bool(carbs_g) or bool(fat_g)
    if not have_macros:
        return bmr * TDEE_BMR_FACTOR

    active = active_energy_from_macros(protein_g, carbs_g, fat_g)
    extra = (bmr + active) * TDEE_EXTRA_PCT if apply_extra_margin else 0.0
    return float(round(bmr + active + extra))


if __name__ == "__main__":
    # sanity: 30 yo, 80 kg, 180 cm male
    bmr = bmr_mifflin_st_jeor(80, 180, 30, is_female=False)
    print("BMR (M,80kg,180cm,30y):", bmr)          # 10*80+6.25*180-5*30+5 = 1780
    print("TDEE BMR-only:", compute_tdee(80, 180, 30, is_female=False))   # 1780*1.4
    print("TDEE full:", compute_tdee(80, 180, 30, is_female=False,
                                     protein_g=[120], carbs_g=[250], fat_g=[70]))
    print("TDEE no data:", compute_tdee())          # 2500.0
