"""Shared helpers for the raw-feature experiments (raw_*.py).

Not part of ctx_lib; ctx_lib stays untouched.
"""
from __future__ import annotations

import numpy as np

A12 = "/home/user/git/whoop/algorithms/algo12_seq/dataset_aug.npz"

_RAW = None
_NAMES = None


def raw():
    global _RAW, _NAMES
    if _RAW is None:
        ds = np.load(A12, allow_pickle=True)
        _RAW = ds["X"].astype(np.float32)
        _NAMES = [str(n) for n in ds["feature_names"]]
    return _RAW, _NAMES


def idx(names):
    _, all_names = raw()
    return [all_names.index(n) for n in names]


# Feature families, by name so a reordering of the npz cannot silently shift them.
FAMILIES = {
    "hr": ["hr_mean", "hr_median", "hr_std", "hr_iqr", "hr_min", "hr_max",
           "hr_p10", "hr_p90", "hr_above_rhr", "hr_trend", "hr_range",
           "hr_masd", "hr_skewness", "hr_kurtosis", "hr_entropy", "hr_accel",
           "hr_cv", "hr_range_norm"],
    "hrv": ["rmssd", "sdnn", "pnn50", "pnn20", "rr_mean", "rr_std", "rr_trend",
            "lf_hf", "hrv_available", "rr_cv", "rr_entropy", "sd1", "sd2",
            "sd1_sd2_ratio", "rr_sampen", "vlf_power", "lf_power_abs",
            "hf_power_abs", "total_power"],
    "move": ["mv_mean", "mv_std", "mv_max", "mv_p90", "mv_p95", "mv_energy",
             "mv_zcr", "mv_active_frac", "mv_burst_count", "acc_x_std",
             "acc_y_std", "acc_mag_std", "acc_z_var"],
    "gyro": ["gyro_mean", "gyro_std", "gyro_max"],
    "spo2": ["spo2_mean", "spo2_min", "spo2_std", "spo2_range"],
    "time": ["hours_since_onset", "fraction_of_night", "ultradian_sin",
             "ultradian_cos", "expected_cycle_phase", "sleep_cycle_number",
             "cumulative_sleep_hrs", "hr_cycle_position"],
    "inter": ["hr_mv_interaction", "hrv_hr_ratio", "autonomic_balance",
              "hr_var_x_level"],
    "delta": ["delta_hr", "delta_mv", "delta_hrv", "delta_lf_hf", "prev1_hr",
              "prev1_mv", "prev1_hrv", "prev2_hr", "prev2_mv", "prev3_hr",
              "prev1_hr_delta", "hr_trend_5win", "mv_trend_5win"],
    "roll": ["roll_hr_mean", "roll_hr_std", "roll_mv_mean", "roll_mv_std",
             "roll_hrv_mean", "roll10_hr_mean", "roll10_hr_std",
             "roll10_lf_hf_mean", "roll10_mv_mean", "hr_dev_from_roll",
             "hr_dev_from_roll10", "roll30_hr_trend", "roll30_hrv_std",
             "roll30_hr_range", "roll90_hr_std", "roll90_hrv_trend"],
    "cumul": ["cumulative_deep_proxy", "cumulative_rem_proxy",
              "cumulative_awake_proxy"],
    "znorm": ["hr_vs_night_pct", "hr_below_night_p10", "hr_vs_night_median",
              "hr_stability", "hr_range_below_5", "deep_likelihood",
              "stability_vs_night", "hr_above_local_p25", "temp_vs_night",
              "hr_z"],
    "temp": ["temp_mean", "temp_std", "temp_range"],
    "ppg": ["ppg_amp_mean", "ppg_amp_std", "ppg_amp_cv", "red_ir_ratio",
            "signal_quality"],
    "misc": ["stress_mean", "hr_rise_after_burst", "atonia_score",
             "breath_irreg", "hr_accel_var", "hr_masd_std"],
}


def family_cols(*fams):
    names = []
    for f in fams:
        names += FAMILIES[f]
    return idx(names), names


def with_context(cols, offsets, order):
    """Per-window raw columns plus the same columns at neighbour offsets.

    Neighbours are taken inside a night only, clamped at the edges, exactly the
    way ctx_lib.context_features does it for the posteriors.
    """
    R, _ = raw()
    sub = R[:, cols]
    offs = list(offsets)
    out = np.zeros((R.shape[0], len(cols) * len(offs)), dtype=np.float32)
    for night in order:
        m = len(night)
        blk = sub[night]
        for j, off in enumerate(offs):
            src = np.clip(np.arange(m) + off, 0, m - 1)
            out[night, j * len(cols):(j + 1) * len(cols)] = blk[src]
    return out
