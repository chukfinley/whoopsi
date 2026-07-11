"""Awake-specialist feature block, row-aligned to dataset_aug.npz.

Builds extra features specifically engineered to separate AWAKE from the rest,
appended to the existing 137-feat (123 raw + 14 znight) matrix used by v2.

Feature groups
  off_wrist / worn-count : proxy for poor skin contact while awake. We don't have
      a raw per-sample worn count in dataset_aug, so we use signal_quality,
      ppg_amp_*, red_ir_ratio plus the TRUE clean-RR count rr_n (from exp_rr) and
      its per-night z-score (the prior agent's AUC 0.810 lever).
  hr_instability : micro-arousal bursts -- short HR spikes vs local baseline.
      Derived from existing hr_masd_std, hr_accel_var, hr_rise_after_burst,
      roll10_hr_std combined into a burst-intensity feature, plus per-night z.
  movement x HR co-occurrence : awake motion is followed by HR rise; quiet
      light/REM motion is not. Use mv_burst_count * delta_hr style interactions.
  positional : awake concentrates at sleep onset (frac small) and final wake
      (frac large) and brief mid-night arousals. Encode distance-to-edges and a
      U-shaped onset/offset prior.
  ambiguity : HR-near-night-median is the classic awake-looks-like-light trap.
      Encode |hr_vs_night_median| explicitly so the model can learn the trap and
      lean on OTHER signals when HR is ambiguous.

All per-night transforms use only that night's own rows -> no GroupKFold leakage.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

SEQ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SEQ))
from regen_gates import add_znight, ZCOLS  # noqa: E402


def _zn(v, nid):
    """Per-night z-score of a 1-D array."""
    out = np.zeros(len(v))
    for n in set(nid.tolist()):
        m = nid == n
        x = v[m]
        sd = x.std()
        out[m] = (x - x.mean()) / (sd + 1e-6)
    return out


def _col(X, fn, name):
    return X[:, fn.index(name)].astype(float)


def build_awake_feats(X, fn, nid, R, rfn):
    """Return (A, anames): extra awake feature columns + names.

    X : raw 123-feat matrix (NOT znight-augmented). fn: its names.
    R : true-RR feature matrix (38450,15) raw. rfn: its names.
    """
    feats = {}

    # ── 1. clean-RR count (off-wrist / poor contact proxy) ──
    rr_n = R[:, rfn.index("rr_n")].astype(float)
    feats["aw_rr_n"] = rr_n
    feats["aw_rr_n_zn"] = _zn(rr_n, nid)
    # low clean-beat fraction relative to a "full" window (~50 beats median)
    feats["aw_rr_n_lowfrac"] = np.clip(1.0 - rr_n / 50.0, 0, 1)

    # signal-quality / contact proxies already in X
    sq = _col(X, fn, "signal_quality")
    feats["aw_sigq_zn"] = _zn(sq, nid)
    pamp = _col(X, fn, "ppg_amp_mean")
    feats["aw_ppg_amp_zn"] = _zn(pamp, nid)

    # ── 2. HR instability / micro-arousal bursts ──
    masd = _col(X, fn, "hr_masd_std")
    accelv = _col(X, fn, "hr_accel_var")
    roll10 = _col(X, fn, "roll10_hr_std")
    rise = _col(X, fn, "hr_rise_after_burst")
    # composite burst intensity (per-night z of each, summed)
    burst = _zn(masd, nid) + _zn(accelv, nid) + _zn(roll10, nid)
    feats["aw_burst_intensity"] = burst
    feats["aw_hr_rise_zn"] = _zn(rise, nid)

    # ── 3. movement x HR-rise co-occurrence ──
    mvb = _col(X, fn, "mv_burst_count")
    dhr = _col(X, fn, "delta_hr")
    gyro = _col(X, fn, "gyro_std")
    mv_active = _col(X, fn, "mv_active_frac")
    # motion present AND HR rising in same window -> awake signature
    feats["aw_mv_hr_cooc"] = np.clip(mvb, 0, None) * np.clip(dhr, 0, None)
    feats["aw_gyro_hr_cooc"] = _zn(gyro, nid) * np.clip(_zn(dhr, nid), 0, None)
    feats["aw_active_x_rise"] = mv_active * np.clip(_zn(rise, nid), 0, None)

    # ── 4. positional (onset / offset / edges) ──
    frac = _col(X, fn, "fraction_of_night")
    feats["aw_frac"] = frac
    # U-shape: high near both ends, ~0 in middle
    feats["aw_edge_u"] = (2.0 * np.abs(frac - 0.5)) ** 2
    feats["aw_dist_onset"] = np.clip(frac, 0, 1)         # small = near onset
    feats["aw_dist_offset"] = np.clip(1.0 - frac, 0, 1)  # small = near final wake
    hso = _col(X, fn, "hours_since_onset")
    feats["aw_onset_close"] = np.exp(-hso / 0.5)  # decays over first ~30 min

    # ── 5. ambiguity: HR-near-night-median trap ──
    hvm = _col(X, fn, "hr_vs_night_median")
    feats["aw_hr_ambig"] = np.abs(hvm)        # small = ambiguous (looks like light)
    feats["aw_hr_vs_med"] = hvm
    # interaction: when HR is ambiguous, motion/burst should dominate the call
    feats["aw_ambig_x_burst"] = np.exp(-np.abs(hvm) * 3.0) * burst
    feats["aw_ambig_x_mvhr"] = np.exp(-np.abs(hvm) * 3.0) * feats["aw_mv_hr_cooc"]

    names = list(feats.keys())
    A = np.column_stack([np.nan_to_num(feats[k], nan=0.0, posinf=0.0, neginf=0.0)
                         for k in names])
    return A, names


def load_base():
    d = np.load(SEQ / "dataset_aug.npz", allow_pickle=True)
    X = np.nan_to_num(d["X"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    y, nid, ts = d["y"].astype(int), d["night_ids"].astype(int), d["timestamps"].astype(np.int64)
    fn = list(d["feature_names"])
    r = np.load(SEQ / "exp_rr" / "rr_feats.npz", allow_pickle=True)
    assert np.array_equal(ts, r["ts"].astype(np.int64)), "ts misaligned"
    assert np.array_equal(nid, r["night_ids"].astype(int)), "night misaligned"
    R = np.nan_to_num(r["R"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    rfn = [str(s) for s in r["feat_names"]]
    Xz, fnz = add_znight(X, nid, fn)  # 137-feat v2 base
    return X, fn, Xz, fnz, y, nid, ts, R, rfn
