"""REM-specialist feature engineering.

Builds REM-specific temporal / positional / autonomic-elevation features on top
of dataset_aug.npz, plus the per-night z-scored ZCOLS the base model uses. These
exploit structure the single-window rem-gate ignores:

  position-in-night            : fraction_of_night, hours_since_onset (already present;
                                 we add squared + late-half indicator)
  cycle structure              : sleep_cycle_number, expected_cycle_phase, within-cycle phase
  REM-pressure proxy           : cumulative non-REM time since onset / total, time-since-last-REM proxy
  autonomic-elevation-vs-trend : HR / HRV smoothed deviation from the night's slow baseline
  rising-edge over previous K   : HR / HRV slope over last K windows (REM onset = autonomic rise)

All features are computed per-night, time-ordered. NO leakage across nights.
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

# per-night z-scored base columns (same as regen_gates.ZCOLS)
ZCOLS = ["hr_std", "rr_std", "sdnn", "rmssd", "hr_range", "hr_delta", "gyro_std",
         "gyro_mean", "hr_max", "hr_mean", "rr_cv", "hr_masd_std", "breath_irreg",
         "hr_accel_var", "atonia_score"]


def load_raw():
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    X = np.nan_to_num(d["X"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    return X, d["y"], d["night_ids"], d["timestamps"], list(d["feature_names"])


def _col(X, fn, name):
    return X[:, fn.index(name)] if name in fn else np.zeros(len(X))


def _ewma(v, alpha):
    out = np.empty_like(v)
    acc = v[0]
    for i in range(len(v)):
        acc = alpha * v[i] + (1 - alpha) * acc
        out[i] = acc
    return out


def _slope_k(v, k):
    """Linear slope of v over trailing window of length k (causal)."""
    out = np.zeros_like(v)
    x = np.arange(k, dtype=float)
    x -= x.mean()
    denom = (x * x).sum()
    for i in range(len(v)):
        lo = max(0, i - k + 1)
        seg = v[lo:i + 1]
        if len(seg) < 2:
            continue
        xs = np.arange(len(seg), dtype=float)
        xs -= xs.mean()
        d = (xs * xs).sum()
        if d > 1e-9:
            out[i] = (xs * (seg - seg.mean())).sum() / d
    return out


def build_rem_features(X, y, night_ids, ts, fn):
    """Returns (Xr, names) where Xr is base znight feats + REM-specific feats."""
    n = len(X)
    # --- per-night z-scored base columns (same as base model) ---
    zcols = [c for c in ZCOLS if c in fn]
    Z = np.zeros((n, len(zcols)))
    # --- REM-specific accumulators ---
    feat = {k: np.zeros(n) for k in [
        "frac", "frac_sq", "late_half", "hrs_onset", "cycle_num", "cyc_phase",
        "within_cyc", "nonrem_pressure", "rem_recency", "auto_elev_hr",
        "auto_elev_hrv", "hr_rise_k3", "hr_rise_k5", "hrv_rise_k3",
        "hr_dev_slow", "hrv_dev_slow", "lfhf_dev_slow", "auto_elev_smooth",
        "elev_x_late", "rise_x_late",
    ]}

    hr = _col(X, fn, "hr_mean")
    hrv = _col(X, fn, "rmssd")
    lfhf = _col(X, fn, "lf_hf")
    frac_all = _col(X, fn, "fraction_of_night")
    hrs_all = _col(X, fn, "hours_since_onset")
    cyc_all = _col(X, fn, "sleep_cycle_number")
    cycphase_all = _col(X, fn, "expected_cycle_phase")

    for nid in sorted(set(night_ids.tolist())):
        idx = np.where(night_ids == nid)[0]
        idx = idx[np.argsort(ts[idx])]
        m = len(idx)
        # znight base
        for j, c in enumerate(zcols):
            v = X[idx, fn.index(c)]
            Z[idx, j] = (v - v.mean()) / (v.std() + 1e-6)

        f = frac_all[idx]
        feat["frac"][idx] = f
        feat["frac_sq"][idx] = f * f
        feat["late_half"][idx] = (f >= 0.5).astype(float)
        feat["hrs_onset"][idx] = hrs_all[idx]
        feat["cycle_num"][idx] = cyc_all[idx]
        feat["cyc_phase"][idx] = cycphase_all[idx]
        # within-cycle phase: fractional position inside the current ~90-min cycle
        feat["within_cyc"][idx] = (hrs_all[idx] / 1.5) % 1.0

        # REM pressure: cumulative non-REM (= everything not yet labelled REM is
        # unknown at inference; use a model-free proxy = cumulative time elapsed
        # minus a running estimate of REM. We use elapsed-time-since-onset as the
        # monotone pressure proxy normalised by night length).
        elapsed = np.arange(m, dtype=float)
        feat["nonrem_pressure"][idx] = elapsed / max(m - 1, 1)

        # autonomic elevation vs the night's SLOW baseline (long EWMA)
        h = hr[idx]; v = hrv[idx]; lh = lfhf[idx]
        slow_h = _ewma(h, 0.05)
        slow_v = _ewma(v, 0.05)
        slow_lh = _ewma(lh, 0.05)
        feat["hr_dev_slow"][idx] = h - slow_h
        feat["hrv_dev_slow"][idx] = v - slow_v
        feat["lfhf_dev_slow"][idx] = lh - slow_lh
        # normalised autonomic elevation (z vs night)
        ae_h = (h - h.mean()) / (h.std() + 1e-6)
        ae_v = -(v - v.mean()) / (v.std() + 1e-6)  # REM = lower HRV -> higher elevation
        feat["auto_elev_hr"][idx] = ae_h
        feat["auto_elev_hrv"][idx] = ae_v
        ae = 0.5 * (ae_h + ae_v)
        feat["auto_elev_smooth"][idx] = _ewma(ae, 0.4)

        # rising-edge slopes over previous K windows
        feat["hr_rise_k3"][idx] = _slope_k(h, 3)
        feat["hr_rise_k5"][idx] = _slope_k(h, 5)
        feat["hrv_rise_k3"][idx] = _slope_k(v, 3)

        # REM recency proxy: distance (in windows) since the last strong autonomic
        # elevation peak; REM bouts cluster, so recent elevation predicts REM.
        peak = ae > 0.8
        rec = np.zeros(m)
        last = -999
        for i in range(m):
            if peak[i]:
                last = i
            rec[i] = i - last if last >= 0 else m
        feat["rem_recency"][idx] = np.clip(rec, 0, 30)

        # interactions: elevation matters more in late half
        feat["elev_x_late"][idx] = feat["auto_elev_smooth"][idx] * feat["late_half"][idx]
        feat["rise_x_late"][idx] = feat["hr_rise_k3"][idx] * feat["late_half"][idx]

    znames = [c + "_zn" for c in zcols]
    rnames = list(feat.keys())
    R = np.column_stack([feat[k] for k in rnames])
    Xr = np.hstack([X, Z, R])
    names = fn + znames + ["rem_" + k for k in rnames]
    return Xr, names, len(fn), len(znames), len(rnames)


if __name__ == "__main__":
    X, y, nid, ts, fn = load_raw()
    Xr, names, nb, nz, nr = build_rem_features(X, y, nid, ts, fn)
    print(f"base={nb} znight={nz} rem-specific={nr} total={Xr.shape[1]}")
    print("rem feats:", [n for n in names if n.startswith("rem_")])
