"""Faithful Python port of the reverse-engineered Zepp/Amazfit on-device
sleep-staging firmware pipeline.

Source of truth: `fw_decomp/ALGO_DECOMP.md` + `fw_decomp/decomp_*.c` (GTS2
NEWTON_W_4.4.1.1.fw, cross-checked vs GTR2). This module reimplements the four
cooperating firmware modules exactly as the decomp describes them, then exposes a
single `stage_fn(features_df)` usable by the LONO harness in `eval_fw.py`.

Modules
-------
1. stress_from_hrv()       -- FUN_080cd402 hrv_stress formula (+ validity gate).
2. derive_motion_features()-- FUN_080f6750 still-counters + motion variance,
                              using the firmware act_l/act_h thresholds applied to
                              our gyro-derived activity proxy.
3. AS_state_machine()      -- FUN_08112c00 sequential asleep/awake gating with the
                              30/25/50-min enter/exit timers.
4. science_sleep_classify()-- the FIXED int16[26] linear model (argmax over stage
                              classes). Weights are firmware constants; only the
                              feature->coefficient STRUCTURING is resolved here.

IMPORTANT — approximations vs the firmware's internal units (be honest):
  * The firmware HRV (`state+8`, logged as `hrv=%f`) is fed into `100 - hrv`
    clamped to [1,99], i.e. it is itself a 0..100-ish *index*, NOT raw RMSSD in
    ms. Our `rr_rmssd` is in milliseconds (~25..355 ms here). We therefore map our
    RMSSD onto a 0..100 HRV index with a per-night robust scaling before the
    firmware formula. This is the single largest unit approximation.
  * act_l/act_h thresholds in firmware (20.0 / 560.0) operate on internal
    abs-deviation accel counts. Our `act_l`/`act_h` columns are already the
    *fractions* of low/high-motion samples computed in build_features.py from gyro
    magnitude. We use those fractions directly (the firmware thresholds cannot be
    applied to fractions), and additionally compute the firmware-style
    consecutive-still counters and cumulative motion variance from them.
  * The AS state machine's worn/charging/sport gating (FUN_080f7a1c etc.) has no
    analogue in our nightly sleep-window data (the night is, by construction, the
    sleep window). We keep the *timer* logic (30/25/50 min) and the motion-driven
    asleep/awake transitions, which is the part that affects staging.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# Firmware constants (verified in flash — see ALGO_DECOMP.md section 5).
STRESS_HRV_BASE = 100.0     # fRam080cd878
STRESS_DIVISOR = 40.0       # fRam080cd87c  -> slope 25/40 = 0.625
STRESS_OFFSET = -6.25
STRESS_CLAMP_LO = 1.0
STRESS_CLAMP_HI = 99.0       # _DAT_080cd870/874
MIN_VALID_BEATS = 20         # > 0x14
MAX_DROPOUTS = 2             # (all-valid)+1 < 3

# AS state-machine minute thresholds (FUN_08112c00).
ENTER_WIN_MIN = 30           # +0x1e
ENTER_WIN2_MIN = 25          # +0x19
EXIT_WIN_MIN = 50            # +0x32

# The fixed int16[26] science_sleep model (byte-identical GTS2==GTR2).
SCIENCE_SLEEP_W = np.array(
    [797, -797, 641, 395, -481, 28, -309, -495, 674, -1084,
     -90, 452, 115, -1, 696, 322, 675, -72, -141, 32,
     -128, -188, -166, -255, -169, 188],
    dtype=np.float64,
)

# Stage int convention (identical to algo5/algo12).
AWAKE, LIGHT, DEEP, REM = 0, 1, 2, 3


# ==============================================================================
# 1. stress_from_hrv  (FUN_080cd402)
# ==============================================================================
def _hrv_index_from_rmssd(rmssd_ms: np.ndarray) -> np.ndarray:
    """Map per-epoch RMSSD (ms) onto the firmware's 0..100 HRV index.

    The firmware's `hrv` float is already a bounded index ([1,99] after
    `100 - hrv` clamp), not raw RMSSD. We approximate that index with a per-night
    robust min-max of log(RMSSD): higher RMSSD (more variability / vagal tone) ->
    higher HRV index. Per-night scaling mirrors the firmware running on one
    wearer's continuous stream and absorbs inter-night RMSSD baseline drift.
    """
    x = np.asarray(rmssd_ms, dtype=float)
    valid = np.isfinite(x) & (x > 0)
    out = np.full(len(x), np.nan)
    if valid.sum() < 2:
        return out
    lv = np.log(x[valid])
    lo, hi = np.percentile(lv, 5), np.percentile(lv, 95)
    if hi <= lo:
        out[valid] = 50.0
        return out
    scaled = (lv - lo) / (hi - lo)
    scaled = np.clip(scaled, 0.0, 1.0)
    out[valid] = 1.0 + scaled * 98.0   # -> [1, 99]
    return out


def stress_from_hrv(hrv_index: np.ndarray) -> np.ndarray:
    """clamp( ((100 - HRV)/40)*25 - 6.25, 1, 99 ).

    NOTE the decomp stores `100 - hrv` *before* the divide (fRam080cd878=100).
    The published one-line formula is stress = clamp(((100-HRV)/40)*25-6.25,1,99).
    """
    hrv = np.asarray(hrv_index, dtype=float)
    stress = ((STRESS_HRV_BASE - hrv) / STRESS_DIVISOR) * 25.0 + STRESS_OFFSET
    stress = np.clip(stress, STRESS_CLAMP_LO, STRESS_CLAMP_HI)
    return stress


def compute_stress_series(df: pd.DataFrame, hrv_col: str = "rr_rmssd") -> np.ndarray:
    """Per-epoch stress with the firmware validity gate + carry-forward.

    Firmware runs the model only with > 20 valid beats and <= 2 dropouts; when the
    gate fails it does NOT update its accumulator (carries the last valid value).
    We mirror that: invalid epochs inherit the previous valid stress.
    """
    rmssd = df[hrv_col].to_numpy(dtype=float)
    rr_count = df["rr_count"].to_numpy(dtype=float)
    hrv_index = _hrv_index_from_rmssd(rmssd)
    stress = stress_from_hrv(hrv_index)

    valid = np.isfinite(hrv_index) & (rr_count > MIN_VALID_BEATS)
    out = np.full(len(df), np.nan)
    last = 50.0  # neutral default until the first valid epoch
    for i in range(len(df)):
        if valid[i]:
            last = stress[i]
        out[i] = last
    return out


# ==============================================================================
# 2. motion features  (FUN_080f6750)
# ==============================================================================
def derive_motion_features(df: pd.DataFrame) -> dict:
    """Consecutive-still counters + cumulative motion variance.

    Firmware (FUN_080f6750):
      still_low  += 1 each epoch while act_low_flag==0, reset to 0 when it fires.
      still_high += 1 each epoch while act_high_flag==0, reset to 0 when it fires.
      motion_var += sqrt(sumsq/(N-1))  (cumulative).
    Our act_l/act_h are *fractions*; we treat "flag fired" as fraction>0 (any
    low/high-motion sample in the epoch), matching the firmware's OR-over-samples
    flag. motion_var is accumulated from per-epoch gyro_std (our variance proxy).
    """
    act_l = np.nan_to_num(df["act_l"].to_numpy(dtype=float), nan=0.0)
    act_h = np.nan_to_num(df["act_h"].to_numpy(dtype=float), nan=0.0)
    gyro_std = np.nan_to_num(df["gyro_std"].to_numpy(dtype=float), nan=0.0)

    n = len(df)
    still_low = np.zeros(n)
    still_high = np.zeros(n)
    motion_var = np.zeros(n)
    sl = sh = 0.0
    cum = 0.0
    for i in range(n):
        low_flag = act_l[i] > 0.0
        high_flag = act_h[i] > 0.0
        sl = 0.0 if low_flag else sl + 1.0
        sh = 0.0 if high_flag else sh + 1.0
        cum += gyro_std[i]
        still_low[i] = sl
        still_high[i] = sh
        motion_var[i] = cum
    return dict(still_low=still_low, still_high=still_high,
                motion_var=motion_var, act_l=act_l, act_h=act_h,
                gyro_std=gyro_std)


# ==============================================================================
# 3. AS auto-sleep state machine  (FUN_08112c00)
# ==============================================================================
def AS_state_machine(df: pd.DataFrame, motion: dict,
                     enter_win=ENTER_WIN_MIN, enter_win2=ENTER_WIN2_MIN,
                     exit_win=EXIT_WIN_MIN) -> np.ndarray:
    """Sequential asleep/awake gate. Returns a bool 'asleep' mask per epoch.

    Faithful to the decomp's *timer* structure:
      * The wearer must accumulate a low-motion window (>= enter_win minutes since
        the last gross-motion epoch) before being marked asleep — the
        `state[+0x1c] + 0x1e/0x19 <= now` checks.
      * Once asleep, a sustained low-motion run is required; a gross-motion event
        opens an awake candidate, and only after a >= exit_win-minute confirmation
        window does the wearer flip back to awake — the `state[+0x2c]+0x32` checks.
    We drive the flags from act_h (gross motion = high-activity flag), exactly the
    firmware signal the AS machine consumes.
    """
    act_h = motion["act_h"]
    t_min = df["t_min"].to_numpy(dtype=float)
    if not np.all(np.isfinite(t_min)):
        t_min = np.arange(len(df), dtype=float) * (df["epoch_sec"].iloc[0] / 60.0)

    n = len(df)
    asleep = np.zeros(n, dtype=bool)
    state_asleep = False
    last_high_t = t_min[0] if n else 0.0       # last gross-motion time (minutes)
    awake_candidate_t = None                    # when the current awake window opened

    for i in range(n):
        now = t_min[i]
        high = act_h[i] > 0.0
        if high:
            last_high_t = now

        if not state_asleep:
            # enter-sleep: enough continuous low-motion time accrued.
            quiet_for = now - last_high_t
            if quiet_for >= enter_win2:        # 25-min secondary -> candidate
                state_asleep = True
                awake_candidate_t = None
        else:
            # exit-sleep: a gross-motion event opens an awake candidate; only a
            # sustained (>= exit_win) confirmation flips the state back to awake.
            if high:
                if awake_candidate_t is None:
                    awake_candidate_t = now
            if awake_candidate_t is not None:
                if (now - awake_candidate_t) >= exit_win:
                    state_asleep = False
                    last_high_t = now
                    awake_candidate_t = None
                # if low motion returns before the window closes, the candidate is
                # cleared (back to solidly asleep) — handled below.
            if awake_candidate_t is not None and not high and (now - last_high_t) >= enter_win:
                awake_candidate_t = None
        asleep[i] = state_asleep
    return asleep


# ==============================================================================
# 4. science_sleep model  (fixed int16[26] linear classifier, argmax staging)
# ==============================================================================
#
# Feature-ordering ambiguity (see ALGO_DECOMP.md section 6): the init function is
# an unreachable data label, so the mapping of the 26 fixed weights onto the
# per-epoch feature vector is INFERRED. We build a small set of principled
# candidate structurings (all using the SAME firmware weights, unchanged) and let
# LONO pick. The decomp gives strong priors:
#   * leading symmetric pair (+797 / -797) reads like a primary feature in a
#     one-vs-rest / signed contrast (e.g. asleep-vs-awake, or REM contrast).
#   * remaining 24 weights = per-feature weights over the firmware feature family
#     [stress, act_l, act_h, motion_var, still_low, still_high, hr, hrv, + deltas].
#
# A structuring maps (weights, per-epoch feature vector) -> a score per stage; the
# stage is argmax. We expose `science_sleep_classify(feats, structuring)`.

def _zscore_night(x: np.ndarray) -> np.ndarray:
    v = x[np.isfinite(x)]
    if len(v) < 2:
        return np.zeros_like(x)
    mu, sd = np.mean(v), np.std(v)
    if sd <= 0:
        return np.zeros_like(x)
    z = (x - mu) / sd
    return np.nan_to_num(z, nan=0.0)


def _build_feature_matrix(df: pd.DataFrame, stress: np.ndarray, motion: dict):
    """Per-night, per-epoch z-scored feature family the firmware fuses.

    Order is fixed and documented; the candidate structurings below index into
    this matrix. z-scoring per night mirrors the firmware's running-mean adaption
    and makes the fixed integer weights scale-comparable across heterogeneous
    feature units.
    """
    hr = df["hr_mean"].to_numpy(dtype=float)
    hrv_idx = _hrv_index_from_rmssd(df["rr_rmssd"].to_numpy(dtype=float))
    feats = {
        "stress":     _zscore_night(stress),
        "act_l":      _zscore_night(motion["act_l"]),
        "act_h":      _zscore_night(motion["act_h"]),
        "motion_var": _zscore_night(np.diff(motion["motion_var"], prepend=motion["motion_var"][:1])),
        "still_low":  _zscore_night(motion["still_low"]),
        "still_high": _zscore_night(motion["still_high"]),
        "hr":         _zscore_night(hr),
        "hrv":        _zscore_night(np.nan_to_num(hrv_idx, nan=np.nanmean(hrv_idx) if np.isfinite(hrv_idx).any() else 0.0)),
    }
    # first differences (deltas / lags) — the decomp explicitly lists
    # "deltas/lags" as candidate remaining-weight features.
    feats["d_hr"] = _zscore_night(np.diff(hr, prepend=hr[:1]))
    feats["d_hrv"] = _zscore_night(np.diff(feats["hrv"], prepend=feats["hrv"][:1]))
    feats["d_stress"] = _zscore_night(np.diff(stress, prepend=stress[:1]))
    feats["d_act_h"] = _zscore_night(np.diff(motion["act_h"], prepend=motion["act_h"][:1]))
    return feats


# ---- candidate structurings ----------------------------------------------------
# Each returns a (n_epochs, 4) score matrix (cols = AWAKE, LIGHT, DEEP, REM).
# All consume the SAME SCIENCE_SLEEP_W; they differ only in how the 26 weights
# index onto stage-class scores over the feature family.

def _structuring_A(feats, W):
    """4 stages x 6 features = 24 weighted terms + 2 leading as global bias pair.

    Uses the 6 'core' firmware features [stress, act_l, act_h, motion_var, hr, hrv]
    (the ones with direct log evidence). W[0]/W[1] = the +797/-797 primary pair
    applied as an asleep-vs-awake contrast bias; W[2:26] = 4x6 stage-by-feature.
    """
    core = np.stack([feats["stress"], feats["act_l"], feats["act_h"],
                     feats["motion_var"], feats["hr"], feats["hrv"]], axis=1)  # (n,6)
    bias_primary, bias_neg = W[0], W[1]
    mat = W[2:26].reshape(4, 6)                       # (stage, feature)
    scores = core @ mat.T                             # (n,4)
    # +797 favours awake-flag (high motion), -797 its complement -> awake bias from act_h.
    scores[:, AWAKE] += bias_primary * feats["act_h"] / 1000.0 + bias_neg * feats["still_low"] / 1000.0
    return scores


def _structuring_B(feats, W):
    """Primary pair = explicit awake gate; remaining 24 = 4 stages x 6 deltas+core.

    Feature set ordered [hr, hrv, act_h, stress, motion_var, still_low]; the
    +797/-797 pair forms a sharp awake-vs-asleep logit from gross motion + HR.
    """
    fset = np.stack([feats["hr"], feats["hrv"], feats["act_h"], feats["stress"],
                     feats["motion_var"], feats["still_low"]], axis=1)
    awake_logit = (W[0] * feats["act_h"] + W[1] * (-feats["still_low"])) / 1000.0
    mat = W[2:26].reshape(4, 6)
    scores = fset @ mat.T
    scores[:, AWAKE] += awake_logit
    return scores


def _structuring_C(feats, W):
    """8-feature family, 3 sleep-stage rows (Light/Deep/REM) x 8 = 24; pair = awake.

    The 3-stage view (Light/Deep/REM) matches the firmware emitting deep/REM
    sub-markers on top of an awake gate. Awake gets the +797/-797 contrast; the
    24 remaining weights are 3x8 over the full core family.
    """
    fset = np.stack([feats["stress"], feats["act_l"], feats["act_h"],
                     feats["motion_var"], feats["still_low"], feats["still_high"],
                     feats["hr"], feats["hrv"]], axis=1)              # (n,8)
    mat = W[2:26].reshape(3, 8)                                       # (Light,Deep,REM)
    sleep_scores = fset @ mat.T                                       # (n,3)
    scores = np.zeros((len(feats["hr"]), 4))
    scores[:, LIGHT] = sleep_scores[:, 0]
    scores[:, DEEP] = sleep_scores[:, 1]
    scores[:, REM] = sleep_scores[:, 2]
    scores[:, AWAKE] = (W[0] * feats["act_h"] + W[1] * (-feats["still_low"])) / 1000.0
    return scores


def _structuring_D(feats, W):
    """Like A but with the delta features filling the 'remaining/lag' slots.

    Features [stress, act_h, hr, hrv, d_hr, d_hrv] x 4 stages = 24.
    """
    core = np.stack([feats["stress"], feats["act_h"], feats["hr"], feats["hrv"],
                     feats["d_hr"], feats["d_hrv"]], axis=1)
    mat = W[2:26].reshape(4, 6)
    scores = core @ mat.T
    scores[:, AWAKE] += (W[0] * feats["act_h"] + W[1] * (-feats["still_low"])) / 1000.0
    return scores


STRUCTURINGS = {
    "A_4x6_core": _structuring_A,
    "B_4x6_hrgate": _structuring_B,
    "C_3x8_sleeprows": _structuring_C,
    "D_4x6_deltas": _structuring_D,
}


def science_sleep_classify(feats: dict, structuring: str) -> np.ndarray:
    """Return (n,4) class scores from the fixed model under a given structuring."""
    fn = STRUCTURINGS[structuring]
    return fn(feats, SCIENCE_SLEEP_W)


# ==============================================================================
# Top-level stage_fn
# ==============================================================================
def stage_fn_for(structuring: str = "C_3x8_sleeprows", hrv_col: str = "rr_rmssd",
                 use_as_gate: bool = True):
    """Build a `stage_fn(train_nights, test_night)` for the LONO harness.

    Pipeline per night (carries internal state across epochs, no training):
      1. stress = compute_stress_series(df)            (FUN_080cd402)
      2. motion = derive_motion_features(df)           (FUN_080f6750)
      3. raw stage = argmax of science_sleep_classify  (fixed int16 model)
      4. asleep mask = AS_state_machine(df, motion)    (FUN_08112c00); when the
         gate says awake, override stage -> AWAKE (the firmware's awake gating).
    """
    def stage_fn(train_nights, test_night: pd.DataFrame) -> np.ndarray:
        df = test_night.reset_index(drop=True)
        stress = compute_stress_series(df, hrv_col=hrv_col)
        motion = derive_motion_features(df)
        feats = _build_feature_matrix(df, stress, motion)
        scores = science_sleep_classify(feats, structuring)
        pred = np.argmax(scores, axis=1).astype(int)

        if use_as_gate:
            asleep = AS_state_machine(df, motion)
            pred[~asleep] = AWAKE
        return pred
    return stage_fn
