"""
Bevel (Superset) Biological Age — reverse-engineered port.

Three public functions:
  pheno_age(...)      -> bloodEstimate  (Levine 2018 PhenoAge, EXACT from binary)
  physio_age(...)     -> bioEstimate    (physio hazard-ratio path, structure exact,
                                         final years-scaling approximate)
  biological_age(...) -> combined Biological Age + confidence tier

All constants resolved from the arm64 binary (see bioage.md). PhenoAge is verbatim
Levine et al. 2018. The physio hazard-ratio shapes/betas/clamps are exact; the final
log-hazard -> years accumulation is reconstructed (the one ambiguous part).

NOTE on Whoop data: the blood panel (albumin..WBC) needs lab tests Whoop cannot supply.
Whoop CAN drive resting HR, VO2max, sleep duration and HR-zone time in physio_age().
"""
import math

# ----------------------------------------------------------------------------
# 1. PhenoAge  (PhenoAgeCalculator) — EXACT (Levine 2018), all consts from binary
# ----------------------------------------------------------------------------
# coeff table @0x105355e78, log flag only on CRP. Canonical units in comments.
_PHENO = [
    # (key,            coeff,    log?)   unit
    ("albumin_gL",    -0.0336,  False),  # g/L
    ("creatinine_umolL", 0.0095, False), # umol/L
    ("glucose_mmolL",  0.1953,  False),  # mmol/L
    ("crp_mgdL",       0.0954,  True),   # mg/dL, then ln
    ("lymphocyte_pct",-0.0120,  False),  # %
    ("mcv_fL",         0.0268,  False),  # fL
    ("rdw_pct",        0.3306,  False),  # %
    ("alp_UL",         0.0019,  False),  # U/L
    ("wbc_k",          0.0554,  False),  # 1000 cells/uL
]
_B0    = -19.9067     # intercept @0x1044fbcb0
_AGE_B =  0.0804      # age coeff  @0x1044fbcb8
_GAMMA =  0.0076927   # gamma      @0x1044fbcc8
_TFACT =  (math.exp(_GAMMA * 120.0) - 1.0) / _GAMMA   # = 1.51714167042929 / gamma form
_CV_K  = -0.00553     # @0x1044fbc98
_CV_D  =  0.090165    # @0x1044fbca0
_CV_O  =  141.50225   # @0x1044fbca8


def pheno_age(albumin_gL, creatinine_umolL, glucose_mmolL, crp_mgdL,
              lymphocyte_pct, mcv_fL, rdw_pct, alp_UL, wbc_k, age):
    """Levine PhenoAge in years (= Bevel bloodEstimate). Units as named.

    crp is mg/dL (Levine convention) and is log-transformed internally.
    """
    vals = dict(albumin_gL=albumin_gL, creatinine_umolL=creatinine_umolL,
                glucose_mmolL=glucose_mmolL, crp_mgdL=crp_mgdL,
                lymphocyte_pct=lymphocyte_pct, mcv_fL=mcv_fL, rdw_pct=rdw_pct,
                alp_UL=alp_UL, wbc_k=wbc_k)
    xb = _B0 + _AGE_B * age
    for key, coeff, is_log in _PHENO:
        x = vals[key]
        xb += coeff * (math.log(x) if is_log else x)
    # 10-year mortality CDF
    mort = 1.0 - math.exp(-math.exp(xb) * _TFACT)
    # mortality -> PhenoAge
    return math.log(_CV_K * math.log(1.0 - mort)) / _CV_D + _CV_O


def blood_confidence(present_biomarker_count, total=9, threshold=0.95):
    """BloodConfidenceCalculator gate: blood estimate only counts if fraction >= 0.95."""
    frac = present_biomarker_count / float(total)
    return 1.0 if frac >= threshold else 0.0


# ----------------------------------------------------------------------------
# 2. Physio hazard ratios (PhysioHazardRatioCalculator) — shapes/betas/clamps EXACT
# ----------------------------------------------------------------------------
def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def hr_sleep_duration(hours):
    """idx0 FUN_103548cec: U-shape, optimum 7.5-9 h. clamp [0.9802,1.24608]."""
    z = (hours - 9.0) * (hours - 7.5) * 0.05
    return _clamp(math.exp(z), 0.9802, 1.24608)


def hr_vo2max(vo2max):
    """idx1 FUN_103548890: (70 - x)*0.007. clamp [0.74082,1.16183]."""
    z = (70.0 - vo2max) * 0.007
    return _clamp(math.exp(z), 0.74082, 1.16183)


def hr_resting_hr(rhr, slope=0.08041, ref=60.0):
    """idx4 FUN_10354a1c8: higher RHR -> higher hazard. clamp [0.95123,1.03045].
    ref midpoint not fully resolved; 60 bpm is the conventional reference."""
    z = (rhr - ref) * slope
    return _clamp(math.exp(z), 0.95123, 1.03045)


def hr_zone_time(zone_minutes, ref_minutes=30.0, beta=0.012):
    """idx6 FUN_103548474: HR-zone time (zone2to3/zone4to5). clamp [0.63763,1.2214]."""
    z = (zone_minutes - ref_minutes) * beta
    return _clamp(math.exp(z), 0.63763, 1.2214)


def hr_steps(steps):
    """idx2 FUN_103549214: piecewise, plateaus above ~10000 steps."""
    if steps >= 10000:
        return 0.74082          # best (uses VO2max-style lower clamp)
    if steps >= 8000:
        return 0.85
    return _clamp(1.0 + (8000 - steps) / 8000.0 * 0.3, 1.0, 1.24608)


def hr_lean_body_mass(lbm_z, scale=15.14, a=0.827, ref=0.3348):
    """idx5 FUN_1035496c8: exp(-x/scale) family. clamp [0.84366,1.10517].
    Inputs only partly resolved; modeled as monotone protective."""
    z = -(lbm_z - ref) / scale
    return _clamp(math.exp(z * a), 0.84366, 1.10517)


# ----------------------------------------------------------------------------
#  Lifestyle / smoking / alcohol / nutrition (LifestyleHazardRatioCalculator)
#  FUN_103545a68: product of lifestyle HRs, clamped to [1.0, 1.65] (can only age you).
# ----------------------------------------------------------------------------
def lifestyle_hazard(smoking_hr=1.0, alcohol_hr=1.0, nutrition_hr=1.0):
    prod = smoking_hr * alcohol_hr * nutrition_hr
    return _clamp(prod, 1.0, 1.65)


# ----------------------------------------------------------------------------
#  physio bioEstimate aggregation (BioAgeCalculator FUN_1003485a4)
#  Per present input: take ln(HR); sum log-hazards; map to years; add to chrono age.
#  The ln(HR)*10 + confidence(min(count/20,1)) sequence is reconstructed -> APPROX.
# ----------------------------------------------------------------------------
def physio_age(chronological_age, *, resting_hr=None, vo2max=None,
               sleep_hours=None, zone23_min=None, zone45_min=None,
               steps=None, lean_body_mass_z=None,
               lifestyle_hr=1.0, years_scale=10.0):
    """Bevel bioEstimate from physiology. Pass only the inputs you have (None=skip).

    years_scale corresponds to the binary's `ln(HR) * 10.0` step. Returns
    (bio_estimate_years, present_count).
    """
    hrs = []
    if sleep_hours is not None: hrs.append(hr_sleep_duration(sleep_hours))
    if vo2max is not None:      hrs.append(hr_vo2max(vo2max))
    if resting_hr is not None:  hrs.append(hr_resting_hr(resting_hr))
    if zone23_min is not None:  hrs.append(hr_zone_time(zone23_min))
    if zone45_min is not None:  hrs.append(hr_zone_time(zone45_min))
    if steps is not None:       hrs.append(hr_steps(steps))
    if lean_body_mass_z is not None: hrs.append(hr_lean_body_mass(lean_body_mass_z))
    hrs.append(lifestyle_hazard() if lifestyle_hr is None else lifestyle_hr)

    present = len([h for h in hrs if abs(h - 1.0) > 1e-9])
    # log-hazard sum mapped to a years offset (approx; see bioage.md ambiguity note)
    log_haz = sum(math.log(h) for h in hrs)
    delta_years = log_haz * years_scale
    # confidence weighting on coverage, as in the binary (min(count/20,1))
    w = min(present / 20.0, 1.0)
    bio = chronological_age + delta_years * w
    return bio, present


# ----------------------------------------------------------------------------
# 3. Final biological age + confidence
# ----------------------------------------------------------------------------
def confidence_tier(present_physio, present_blood, total_blood=9):
    """BioAgeScoreConfidence {max,high,medium,low,missingData}."""
    if present_physio == 0:
        return "missingData"
    blood_frac = present_blood / float(total_blood)
    physio_cov = min(present_physio / 8.0, 1.0)
    if blood_frac >= 0.95 and physio_cov >= 0.75:
        return "max"
    if blood_frac >= 0.95 or physio_cov >= 0.75:
        return "high"
    if physio_cov >= 0.5:
        return "medium"
    return "low"


def biological_age(chronological_age, *, blood=None, present_blood=0,
                   physio_kwargs=None):
    """Combine PhenoAge (bloodEstimate) and physio (bioEstimate) into one number.

    blood: dict of the 9 PhenoAge inputs + 'age', or None.
    physio_kwargs: dict passed to physio_age().
    Returns dict mirroring DerivedAgeScore.
    """
    physio_kwargs = physio_kwargs or {}
    bio_est, present_physio = physio_age(chronological_age, **physio_kwargs)

    blood_est = None
    if blood is not None and blood_confidence(present_blood) > 0:
        blood_est = pheno_age(**blood)

    if blood_est is not None:
        biological = 0.5 * blood_est + 0.5 * bio_est   # blend when blood available
    else:
        biological = bio_est                            # physio-only fallback

    return {
        "chronologicalAge": chronological_age,
        "bloodEstimate": blood_est,
        "bioEstimate": bio_est,
        "biologicalAge": biological,
        "presentBloodBiomarkerCount": present_blood,
        "confidence": confidence_tier(present_physio, present_blood),
    }


if __name__ == "__main__":
    # PhenoAge sanity check: healthy-ish 50-yo
    pa = pheno_age(albumin_gL=47, creatinine_umolL=70, glucose_mmolL=5.5,
                   crp_mgdL=0.05, lymphocyte_pct=30, mcv_fL=90, rdw_pct=13,
                   alp_UL=70, wbc_k=6, age=50)
    print(f"PhenoAge (healthy 50yo) = {pa:.2f} yr")

    # Physio-only (Whoop-style): good metrics
    bio, n = physio_age(40, resting_hr=50, vo2max=55, sleep_hours=8.0,
                        zone23_min=40, zone45_min=15)
    print(f"physio bioEstimate (fit 40yo) = {bio:.2f} yr  ({n} inputs)")

    full = biological_age(45,
        blood=dict(albumin_gL=47, creatinine_umolL=70, glucose_mmolL=5.5,
                   crp_mgdL=0.05, lymphocyte_pct=30, mcv_fL=90, rdw_pct=13,
                   alp_UL=70, wbc_k=6, age=45),
        present_blood=9,
        physio_kwargs=dict(resting_hr=52, vo2max=50, sleep_hours=7.5,
                           zone23_min=35, zone45_min=12))
    print("biological_age():", {k: (round(v,2) if isinstance(v,float) else v)
                                 for k,v in full.items()})
