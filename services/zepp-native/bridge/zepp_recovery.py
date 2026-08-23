"""Faithful Python port of Zepp / Huami's readiness (recovery) algorithm.

Reverse-engineered from the native libreadiness.so decompilation
(/tmp/fitiv/readiness_decomp/*.c). This module ports the directly computable
core of the daily readiness pipeline:

  * RMSSD computation                 -> R3_hrv_compute_2a9a38.c
  * HRV subscore (baseline+pop+blend) -> heart_health_module_process.c
  * RHR subscore (baseline+pop+blend) -> rest_hr_module_process.c
  * Sleep subscore (optional)         -> R2_calculate_sleep_score.c + 4 sub funcs
  * Weakest-link fusion               -> final_fusion_module_process.c

The fusion expects 7 subscores {phy, ment, rhr, hrv, skinTemp, ahi, afib}.
Any subscore set to None (the native code's 0xFF "invalid" sentinel) is
*excluded* from the weighted average, so the fusion runs fine with only the
HRV + RHR subscores we can compute from raw RR + HR.

All score outputs are integer-truncated to match the native `(char)(int)x` casts.
"""

import math

INVALID = None  # native 0xFF sentinel -> excluded from fusion
EPS = 1e-8      # DAT_00105ca0 in the decompilation


# ---------------------------------------------------------------------------
# RMSSD  (R3_hrv_compute_2a9a38.c)
# ---------------------------------------------------------------------------
def compute_rmssd(rr_ms):
    """RMSSD (ms) from a sequence of consecutive RR intervals (ms).

    Mirrors hrv_compute():
      1. physiological window: keep RR in [0.75*meanRR, 1.5*meanRR]
         (the native 60/500 absolute clamps are sensor-unit specific and are
          omitted here since our RR is already in ms; the relative window is
          what shapes the result)
      2. ectopic rejection: drop RR with |RR - mean| > 3*SD  (the native
         `(rr-mean)^2 * count <= 9*SS` test is exactly the 3-sigma rule)
      3. RMSSD = sqrt(mean(diff(kept_RR)^2))
    """
    import numpy as np
    rr = np.asarray([x for x in rr_ms if x is not None], dtype=float)
    rr = rr[(rr > 0)]
    if rr.size < 6:
        return 0.0

    mean_rr = rr.mean()
    lo, hi = 0.75 * mean_rr, 1.5 * mean_rr
    rr = rr[(rr >= lo) & (rr < hi)]
    if rr.size < 5:
        return 0.0

    # 3-SD ectopic rejection (population SD, matches the SS/count form)
    m = rr.mean()
    sd = rr.std()  # ddof=0
    if sd > 0:
        rr = rr[np.abs(rr - m) <= 3.0 * sd]
    if rr.size < 5:
        return 0.0

    diffs = np.diff(rr)
    if diffs.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(diffs ** 2)))


# ---------------------------------------------------------------------------
# HRV subscore  (heart_health_module_process.c)
# ---------------------------------------------------------------------------
def _hrv_population(rmssd, young):
    """Population HRV curve mapping RMSSD(ms) -> 0..~100 baseline-free score."""
    if young:                       # age <= 50, threshold 101 ms
        if rmssd >= 101:
            return -0.4 * rmssd + 140.0
        if rmssd < 31:
            return 2.667 * rmssd
        return 0.286 * rmssd + 71.429
    else:                           # age > 50, threshold 61 ms
        if rmssd >= 61:
            return -1.333 * rmssd + 180.0
        if rmssd < 21:
            return 4.0 * rmssd
        return 0.5 * rmssd + 70.0


def hrv_subscore(today_rmssd, history_rmssd, last_score, age=28):
    """HRV readiness subscore 0..100 (None if today's RMSSD missing).

    today_rmssd  : today's nightly RMSSD in ms (int-ish) or None
    history_rmssd: list of prior valid nightly RMSSD (ms), most recent last
    last_score   : yesterday's HRV subscore (None if invalid)
    age          : used only to pick the young/old threshold + curve
    """
    if today_rmssd is None:
        return INVALID
    today = int(round(today_rmssd))
    young = age <= 50

    hist = [h for h in history_rmssd if h is not None]
    n = len(hist)
    pop = _hrv_population(today, young)

    if n == 0:
        return _clamp_int(pop)

    import numpy as np
    h = np.asarray(hist[-30:], dtype=float)   # 30-day rolling baseline window
    mean = float(h.mean())
    std = max(2.0, float(h.std()))             # std = max(2, sqrt(var))
    z = (today - mean) / (std + EPS)

    thresh = 101 if young else 61
    above = today >= thresh

    # decay coefficient d and blend weights
    d = -20.0 if z >= 0 else 10.0
    k = math.exp(z / d)

    if above:
        baseline = pop                          # res_with_bl == res_without_bl
    else:
        baseline = k * z * 10.0 + 80.0          # W=10, B=80

    if n < 7:
        bt = 0.0
        at = 0.9 if young else 0.8
    else:
        bt = min(1.0, n / 30.0)
        at = 1.0 if n > 30 else (0.9 if young else 0.8)

    if last_score is None:                      # last invalid -> trust today fully
        at = 1.0
        last = 0.0
    else:
        last = float(last_score)

    score = (1.0 - at) * last + at * (bt * baseline + (1.0 - bt) * pop)
    return _clamp_int(score)


# ---------------------------------------------------------------------------
# RHR subscore  (rest_hr_module_process.c)
# ---------------------------------------------------------------------------
def _rhr_population(rhr):
    """Population RHR curve mapping resting HR(bpm) -> 0..~100."""
    if rhr < 40:
        return 4.1 * rhr - 64.0
    if rhr < 80:
        return -0.525 * rhr + 121.0
    return -1.9 * rhr + 231.0


def rhr_subscore(today_rhr, history_rhr, last_score):
    """RHR readiness subscore 0..100 (None if today's RHR missing)."""
    if today_rhr is None:
        return INVALID
    today = int(round(today_rhr))

    hist = [h for h in history_rhr if h is not None]
    n = len(hist)
    pop = _rhr_population(today)

    if n == 0:
        return _clamp_int(pop)

    import numpy as np
    h = np.asarray(hist[-30:], dtype=float)
    mean = float(h.mean())
    std = max(2.0, float(h.std()))
    z = (today - mean) / (std + EPS)

    d = -20.0 if z >= 0 else 10.0
    k = math.exp(z / d)

    if today < 40:
        baseline = 4.1 * today - 64.0           # == pop for low RHR
    else:
        baseline = k * z * -12.5 + 85.0         # W=-12.5, B=85

    if n < 7:
        bt = 0.0
        at = 0.9
    else:
        bt = min(1.0, n / 30.0)
        at = 1.0 if n > 30 else 0.9

    if last_score is None:
        at = 1.0
        last = 0.0
    else:
        last = float(last_score)

    score = (1.0 - at) * last + at * (bt * baseline + (1.0 - bt) * pop)
    return _clamp_int(score)


# ---------------------------------------------------------------------------
# Sleep subscore  (R2_calculate_sleep_score.c + 4 sub funcs)  -- OPTIONAL
# ---------------------------------------------------------------------------
def _sleep_duration_target(age):
    """Target sleep hours by age (compute_sleep_duration_score)."""
    if age > 64:   # 0x40
        return 7.5
    if age > 17:   # 0x11
        return 8.0
    if age > 13:   # 0x0d
        return 9.0
    if age > 5:
        return 10.0
    return 12.0


def sleep_subscore(duration_h, start_hour, waso_minutes, waso_count, age=28):
    """Composite sleep subscore 0..100 (mean of the 4 component scores).

    duration_h  : total sleep hours
    start_hour  : sleep-onset clock hour (e.g. 23.5 == 23:30); centred on 22:00
    waso_minutes: minutes awake after sleep onset
    waso_count  : number of wake episodes
    The native R2_calculate_sleep_score returns the 4 components; the homepage
    module averages them into the sleep readiness subscore.
    """
    tgt = _sleep_duration_target(age)
    dur = math.exp(-((duration_h - tgt) ** 2) / 18.0) * 100.0
    # start hour wraps: map e.g. 0..6h to 24..30 so the 22:00 centre is sane
    sh = start_hour + 24.0 if start_hour < 12 else start_hour
    start = math.exp(-((sh - 22.0) ** 2) * 0.125) * 100.0
    waso_d = math.exp(-(waso_minutes ** 2) / 80.0) * 100.0
    waso_f = math.exp(-(waso_count ** 2) / 2.6666) * 100.0
    comps = [min(100.0, max(0.0, c)) for c in (dur, start, waso_d, waso_f)]
    return _clamp_int(sum(comps) / len(comps))


# ---------------------------------------------------------------------------
# Weakest-link fusion  (final_fusion_module_process.c)
# ---------------------------------------------------------------------------
def fuse(subscores):
    """Weakest-link weighted average of subscores.

    subscores: iterable of values; each is 0..100, or None (excluded, == 0xFF).
    weight w_i = exp(-(s_i/100)^2)  for s_i <= 100, else 0 (excluded).
    recovery = sum(s_i * w_i) / (sum(w_i) + EPS), truncated to int.
    """
    num = 0.0
    den = 0.0
    for s in subscores:
        if s is None or s > 100:
            continue
        w = math.exp(-((s / 100.0) ** 2))
        num += s * w
        den += w
    if den <= 0:
        return 0
    return int(num / (den + EPS))   # native (char)(int) truncation


def recovery_from_subs(phy=None, ment=None, rhr=None, hrv=None,
                       skin_temp=None, ahi=None, afib=None):
    """Convenience wrapper: fuse the 7 named subscores in native order."""
    return fuse([phy, ment, rhr, hrv, skin_temp, ahi, afib])


def _clamp_int(x):
    if x <= 0.0:
        return 0
    if x > 100.0:        # native NEON_fminnm(x, 100.0) then (char)(int)
        x = 100.0
    return int(x)
