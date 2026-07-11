"""REM-vs-LIGHT/DEEP separation analysis from raw per-second signals.

Mission: find raw-signal patterns that cleanly separate REM (label 3) from
LIGHT (1) and DEEP (2), to push REM recall toward 80% while protecting light
recall.

Physiology recap:
  REM   = muscle atonia (almost no movement) + irregular/elevated HR
          + high beat-to-beat HR variability + irregular breathing
  DEEP  = low stable HR, high HRV (slow regular), no movement, slow regular breathing
  LIGHT = intermediate / transitional

Pipeline:
  1. Load raw per-second sensor data (data/db_loader.load_from_db).
  2. Per night, parse per-second ground-truth labels
     (algo5_ml.features._parse_deep_dive_sleep_bounds).
  3. Build 2-min windows (120s, stride 60s) with majority-vote label, compute
     a battery of raw-signal + REM-specific engineered features per window.
  4. Separation analysis: Cohen's d + ROC-AUC for REM-vs-LIGHT and REM-vs-DEEP.
  5. Train LightGBM REM-vs-rest and 3-class (light/deep/rem) with GroupKFold by
     night; report REM recall holding light & deep recall >= 70%.

Run:
  OMP_NUM_THREADS=4 .venv/bin/python3 algo12_seq/analysis/rem_features.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.db_loader import load_from_db
from algo5_ml.features import _parse_deep_dive_sleep_bounds

WINDOW_SEC = 120
STRIDE_SEC = 60

LABEL_NAMES = {0: "awake", 1: "light", 2: "deep", 3: "rem"}
PHASE_TO_INT = {"awake": 0, "light": 1, "deep": 2, "rem": 3}


# --------------------------------------------------------------------------- #
# Signal helpers
# --------------------------------------------------------------------------- #
def _safe(x, default=0.0):
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def _sample_entropy(x, m=2, r=0.2):
    """Sample entropy of a short series. r is fraction of std."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < m + 2:
        return 0.0
    sd = np.std(x)
    if sd < 1e-9:
        return 0.0
    tol = r * sd

    def _phi(mm):
        templates = np.array([x[i:i + mm] for i in range(n - mm + 1)])
        count = 0
        for i in range(len(templates)):
            d = np.max(np.abs(templates - templates[i]), axis=1)
            count += np.sum(d <= tol) - 1  # exclude self
        return count

    a = _phi(m + 1)
    b = _phi(m)
    if b == 0 or a == 0:
        return 0.0
    return float(-np.log(a / b))


def _spectral_lf_hf(rr_ms):
    """LF/HF ratio from RR intervals via Lomb-style interpolated FFT.

    Resamples RR tachogram at 4 Hz, computes power in LF (0.04-0.15 Hz) and
    HF (0.15-0.40 Hz). Returns (lf_hf, lf_power, hf_power, total_power).
    """
    rr = np.asarray([r for r in rr_ms if np.isfinite(r) and 200 < r < 2500], dtype=float)
    if len(rr) < 8:
        return 0.0, 0.0, 0.0, 0.0
    # tachogram time axis (cumulative ms -> s)
    t = np.cumsum(rr) / 1000.0
    t -= t[0]
    if t[-1] < 8:  # need at least ~8s of beats
        return 0.0, 0.0, 0.0, 0.0
    fs = 4.0
    tnew = np.arange(0, t[-1], 1.0 / fs)
    if len(tnew) < 16:
        return 0.0, 0.0, 0.0, 0.0
    rr_i = np.interp(tnew, t, rr)
    rr_i = rr_i - np.mean(rr_i)
    # window + FFT
    win = np.hanning(len(rr_i))
    spec = np.abs(np.fft.rfft(rr_i * win)) ** 2
    freqs = np.fft.rfftfreq(len(rr_i), 1.0 / fs)
    lf = np.sum(spec[(freqs >= 0.04) & (freqs < 0.15)])
    hf = np.sum(spec[(freqs >= 0.15) & (freqs < 0.40)])
    total = np.sum(spec[(freqs >= 0.0033) & (freqs < 0.40)])
    lf_hf = lf / hf if hf > 1e-9 else 0.0
    return _safe(lf_hf), _safe(lf), _safe(hf), _safe(total)


def _resp_rate_from_rr(rr_ms):
    """Respiratory rate proxy + variability from RR via HF-band peak.

    Returns (resp_rate_bpm, resp_band_power_frac).
    """
    rr = np.asarray([r for r in rr_ms if np.isfinite(r) and 200 < r < 2500], dtype=float)
    if len(rr) < 8:
        return 0.0, 0.0
    t = np.cumsum(rr) / 1000.0
    t -= t[0]
    if t[-1] < 8:
        return 0.0, 0.0
    fs = 4.0
    tnew = np.arange(0, t[-1], 1.0 / fs)
    if len(tnew) < 16:
        return 0.0, 0.0
    rr_i = np.interp(tnew, t, rr)
    rr_i = rr_i - np.mean(rr_i)
    win = np.hanning(len(rr_i))
    spec = np.abs(np.fft.rfft(rr_i * win)) ** 2
    freqs = np.fft.rfftfreq(len(rr_i), 1.0 / fs)
    band = (freqs >= 0.15) & (freqs < 0.40)
    if not np.any(band) or np.sum(spec[band]) < 1e-12:
        return 0.0, 0.0
    peak_f = freqs[band][np.argmax(spec[band])]
    resp_rate = peak_f * 60.0
    frac = np.sum(spec[band]) / (np.sum(spec) + 1e-12)
    return _safe(resp_rate), _safe(frac)


def _resp_rate_from_accel(acc_mag, fs=1.0):
    """Breathing-rate variability proxy from accel magnitude (chest motion).

    Band-passes accel magnitude into respiration band (0.1-0.5 Hz) and returns
    (resp_rate_bpm, resp_power_frac, resp_amp_cv).
    """
    x = np.asarray(acc_mag, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 16:
        return 0.0, 0.0, 0.0
    x = x - np.mean(x)
    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    band = (freqs >= 0.1) & (freqs < 0.5)
    if not np.any(band) or np.sum(spec[band]) < 1e-15:
        return 0.0, 0.0, 0.0
    peak_f = freqs[band][np.argmax(spec[band])]
    resp_rate = peak_f * 60.0
    frac = np.sum(spec[band]) / (np.sum(spec) + 1e-15)
    return _safe(resp_rate), _safe(frac), 0.0


# --------------------------------------------------------------------------- #
# Per-window feature extraction
# --------------------------------------------------------------------------- #
def window_features(w):
    """Compute features for one 2-min window dataframe `w` (per-second rows)."""
    f = {}
    hr = w["hr"].values.astype(float)
    hr = hr[(hr > 30) & (hr < 200)]
    rr = w["rr1_ms"].values.astype(float)
    rr = rr[(rr > 200) & (rr < 2500)]
    mv = w["movement"].values.astype(float)
    mv = mv[np.isfinite(mv)]
    accx = w["acc_x"].values.astype(float)
    accy = w["acc_y"].values.astype(float)
    accz = w["acc_z"].values.astype(float)
    acc_mag = np.sqrt(accx ** 2 + accy ** 2 + accz ** 2)
    acc_mag = acc_mag[np.isfinite(acc_mag)]
    temp = w["skin_temp"].values.astype(float)
    temp = temp[(temp > 25) & (temp < 42)]

    # ---- HR statistics ----
    if len(hr) >= 3:
        f["hr_mean"] = np.mean(hr)
        f["hr_std"] = np.std(hr)
        f["hr_cv"] = np.std(hr) / (np.mean(hr) + 1e-9)
        f["hr_range"] = np.ptp(hr)
        diffs = np.abs(np.diff(hr))
        f["hr_masd"] = np.mean(diffs)            # mean abs successive diff
        f["hr_masd_std"] = np.std(diffs)
        # HR-acceleration variance (2nd diff): irregular HR -> high
        f["hr_accel_var"] = np.var(np.diff(hr, 2)) if len(hr) >= 4 else 0.0
        # successive-diff (HR irregularity) entropy
        if len(diffs) >= 4:
            hist, _ = np.histogram(diffs, bins=6, range=(0, max(6, diffs.max())))
            p = hist / (hist.sum() + 1e-9)
            p = p[p > 0]
            f["hr_diff_entropy"] = float(-np.sum(p * np.log(p)))
        else:
            f["hr_diff_entropy"] = 0.0
        f["hr_sampen"] = _sample_entropy(hr, m=2, r=0.2)
    else:
        for k in ["hr_mean", "hr_std", "hr_cv", "hr_range", "hr_masd",
                  "hr_masd_std", "hr_accel_var", "hr_diff_entropy", "hr_sampen"]:
            f[k] = 0.0

    # ---- HRV from RR ----
    if len(rr) >= 4:
        rr_diff = np.diff(rr)
        f["rmssd"] = np.sqrt(np.mean(rr_diff ** 2))
        f["sdnn"] = np.std(rr)
        f["rr_cv"] = np.std(rr) / (np.mean(rr) + 1e-9)
        f["pnn50"] = np.mean(np.abs(rr_diff) > 50)
        f["pnn20"] = np.mean(np.abs(rr_diff) > 20)
        f["rr_sampen"] = _sample_entropy(rr, m=2, r=0.2)
        # Poincare
        sd1 = np.sqrt(0.5) * np.std(rr_diff)
        sd2 = np.sqrt(max(2 * np.var(rr) - 0.5 * np.var(rr_diff), 0.0))
        f["sd1"] = sd1
        f["sd2"] = sd2
        f["sd1_sd2"] = sd1 / (sd2 + 1e-9)
        lf_hf, lf, hf, total = _spectral_lf_hf(rr)
        f["lf_hf"] = lf_hf
        f["lf_power"] = lf
        f["hf_power"] = hf
        f["lf_norm"] = lf / (lf + hf + 1e-9)
        resp_rr, resp_frac = _resp_rate_from_rr(rr)
        f["resp_rate_rr"] = resp_rr
        f["resp_frac_rr"] = resp_frac
        f["rr_n"] = len(rr)
    else:
        for k in ["rmssd", "sdnn", "rr_cv", "pnn50", "pnn20", "rr_sampen",
                  "sd1", "sd2", "sd1_sd2", "lf_hf", "lf_power", "hf_power",
                  "lf_norm", "resp_rate_rr", "resp_frac_rr", "rr_n"]:
            f[k] = 0.0

    # ---- Movement (atonia) ----
    if len(mv) >= 3:
        f["mv_mean"] = np.mean(mv)
        f["mv_std"] = np.std(mv)
        f["mv_max"] = np.max(mv)
        f["mv_p90"] = np.percentile(mv, 90)
        f["mv_active_frac"] = np.mean(mv > 0.02)
        f["mv_energy"] = np.sum(mv ** 2)
    else:
        for k in ["mv_mean", "mv_std", "mv_max", "mv_p90", "mv_active_frac", "mv_energy"]:
            f[k] = 0.0
    if len(acc_mag) >= 3:
        f["acc_mag_std"] = np.std(acc_mag)
    else:
        f["acc_mag_std"] = 0.0

    # ---- Respiratory from accel ----
    rr_acc, resp_frac_acc, _ = _resp_rate_from_accel(acc_mag)
    f["resp_rate_acc"] = rr_acc
    f["resp_frac_acc"] = resp_frac_acc

    # ---- Skin temp dynamics ----
    if len(temp) >= 3:
        f["temp_mean"] = np.mean(temp)
        f["temp_std"] = np.std(temp)
        f["temp_range"] = np.ptp(temp)
        f["temp_trend"] = np.polyfit(np.arange(len(temp)), temp, 1)[0] if len(temp) >= 4 else 0.0
    else:
        for k in ["temp_mean", "temp_std", "temp_range", "temp_trend"]:
            f[k] = 0.0

    # ---- REM-specific engineered combos ----
    # Atonia score: movement near zero while HR is variable.
    # REM => high HR variability + near-zero movement. Deep => both low.
    hr_var = f["hr_masd"]
    f["atonia_score"] = hr_var / (1.0 + 50.0 * f["mv_mean"])
    f["atonia_score2"] = f["hr_std"] / (1.0 + 50.0 * f["mv_active_frac"])
    # HR irregularity per unit movement
    f["hr_irreg_no_move"] = f["hr_diff_entropy"] / (1.0 + 20.0 * f["mv_mean"])
    # Autonomic: REM = sympathetic surge -> high LF/HF + low rmssd relative to deep
    f["lfhf_over_rmssd"] = f["lf_hf"] / (f["rmssd"] + 1e-3)
    # breathing irregularity (lower HF-band concentration -> irregular breathing)
    f["breath_irreg"] = (1.0 - f["resp_frac_rr"]) * f["hr_std"]
    # elevated + variable HR (REM signature)
    f["hr_var_x_level"] = f["hr_masd"] * max(f["hr_mean"], 1.0) / 60.0
    # composite REM signature: high HRV-irregularity (rr_cv,hr_std) AND atonia
    # (low movement). Light has either lower HRV irregularity or more movement.
    f["rem_signature"] = (f["rr_cv"] + 0.02 * f["hr_std"]) / (1.0 + 30.0 * f["mv_active_frac"])
    # sympathovagal: REM = high LF + low HF-band concentration vs deep's strong HF
    f["lf_minus_resp"] = f["lf_norm"] - f["resp_frac_rr"]

    return f


def add_night_relative(feat_df, nid):
    """Add per-night z-scored versions of key REM features (captures within-night
    elevation that absolute thresholds miss; light is the night's baseline)."""
    out = feat_df.copy()
    cols = ["rr_cv", "hr_std", "sd2", "hr_mean", "rem_signature", "breath_irreg"]
    for c in cols:
        z = np.zeros(len(out))
        for n in np.unique(nid):
            m = nid == n
            v = out.loc[m, c].values
            mu, sd = np.mean(v), np.std(v)
            z[m] = (v - mu) / (sd + 1e-9)
        out[c + "_znight"] = z
    return out


# --------------------------------------------------------------------------- #
# Dataset assembly
# --------------------------------------------------------------------------- #
def build_dataset():
    print("Loading raw sensor DB...", flush=True)
    df = load_from_db()
    df = df.sort_values("timestamp").reset_index(drop=True)
    ts_all = df["timestamp"].values

    sensor_dates = sorted(
        set(str(d) for d in df["date"].unique() if hasattr(d, "year") and d.year >= 2025)
    )

    rows = []
    labels = []
    night_ids = []
    night_idx = 0
    seen = set()

    for date_str in sensor_dates:
        second_gt, start_ts, end_ts = _parse_deep_dive_sleep_bounds(date_str)
        if second_gt is None or len(second_gt) < 600:
            continue
        key = (start_ts, end_ts)
        if key in seen:
            continue
        seen.add(key)

        lo = np.searchsorted(ts_all, start_ts, "left")
        hi = np.searchsorted(ts_all, end_ts, "right")
        night_df = df.iloc[lo:hi]
        if len(night_df) < 60:
            continue

        n_added = 0
        t = start_ts
        while t + WINDOW_SEC <= end_ts:
            w = night_df[(night_df["timestamp"] >= t) & (night_df["timestamp"] < t + WINDOW_SEC)]
            if len(w) >= 20:
                # majority-vote label across the window's per-second GT
                secs = range(int(t), int(t + WINDOW_SEC))
                votes = [PHASE_TO_INT.get(second_gt[s], -1) for s in secs if s in second_gt]
                votes = [v for v in votes if v >= 0]
                if votes:
                    lab = int(np.bincount(votes).argmax())
                    feats = window_features(w)
                    rows.append(feats)
                    labels.append(lab)
                    night_ids.append(night_idx)
                    n_added += 1
            t += STRIDE_SEC
        if n_added > 0:
            night_idx += 1

    feat_df = pd.DataFrame(rows).fillna(0.0)
    y = np.array(labels)
    nid = np.array(night_ids)
    feat_df = add_night_relative(feat_df, nid)
    print(f"Windows: {len(feat_df)}  nights: {night_idx}  features: {feat_df.shape[1]}", flush=True)
    return feat_df, y, nid


# --------------------------------------------------------------------------- #
# Separation analysis
# --------------------------------------------------------------------------- #
def cohens_d(a, b):
    a, b = np.asarray(a), np.asarray(b)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    if pooled < 1e-12:
        return 0.0
    return (np.mean(a) - np.mean(b)) / pooled


def roc_auc(pos, neg):
    """ROC-AUC of a single feature separating pos vs neg (Mann-Whitney)."""
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos), np.asarray(neg)
    n1, n2 = len(pos), len(neg)
    if n1 == 0 or n2 == 0:
        return 0.5
    ranks = rankdata(np.concatenate([pos, neg]))
    r1 = np.sum(ranks[:n1])
    auc = (r1 - n1 * (n1 + 1) / 2) / (n1 * n2)
    return max(auc, 1 - auc)  # report separability magnitude


def separation_report(feat_df, y):
    rem = feat_df[y == 3]
    light = feat_df[y == 1]
    deep = feat_df[y == 2]
    results = []
    for col in feat_df.columns:
        d_rl = cohens_d(rem[col], light[col])
        d_rd = cohens_d(rem[col], deep[col])
        auc_rl = roc_auc(rem[col].values, light[col].values)
        auc_rd = roc_auc(rem[col].values, deep[col].values)
        results.append({
            "feature": col,
            "d_rem_vs_light": d_rl,
            "d_rem_vs_deep": d_rd,
            "auc_rem_vs_light": auc_rl,
            "auc_rem_vs_deep": auc_rd,
            "auc_avg": 0.5 * (auc_rl + auc_rd),
        })
    res = pd.DataFrame(results).sort_values("auc_avg", ascending=False)
    return res


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def train_models(feat_df, y, nid):
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import recall_score, confusion_matrix

    X = feat_df.values
    cols = list(feat_df.columns)

    # ---------- REM vs rest (within sleep: light/deep/rem only) ----------
    sleep_mask = np.isin(y, [1, 2, 3])
    Xs, ys, ns = X[sleep_mask], y[sleep_mask], nid[sleep_mask]
    y_rem = (ys == 3).astype(int)

    gkf = GroupKFold(n_splits=5)
    oof_rem = np.zeros(len(ys))
    for tr, te in gkf.split(Xs, y_rem, ns):
        pos_w = (y_rem[tr] == 0).sum() / max((y_rem[tr] == 1).sum(), 1)
        clf = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=31,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=pos_w, n_jobs=4, verbose=-1,
        )
        clf.fit(Xs[tr], y_rem[tr])
        oof_rem[te] = clf.predict_proba(Xs[te])[:, 1]

    # ---------- 3-class light/deep/rem ----------
    oof_proba = np.zeros((len(ys), 3))   # cols -> light(1),deep(2),rem(3)
    class_map = {1: 0, 2: 1, 3: 2}
    ys_mapped = np.array([class_map[v] for v in ys])
    for tr, te in gkf.split(Xs, ys_mapped, ns):
        clf = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.03, num_leaves=31,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced", n_jobs=4, verbose=-1,
        )
        clf.fit(Xs[tr], ys_mapped[tr])
        oof_proba[te] = clf.predict_proba(Xs[te])

    # feature importance from a full-data fit (3-class)
    full = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.03, num_leaves=31,
        min_child_samples=40, class_weight="balanced", n_jobs=4, verbose=-1,
    )
    full.fit(Xs, ys_mapped)
    imp = pd.DataFrame({"feature": cols, "gain": full.booster_.feature_importance("gain")})
    imp = imp.sort_values("gain", ascending=False)

    return oof_rem, y_rem, oof_proba, ys_mapped, imp


def threshold_sweep(oof_proba, ys_mapped):
    """2D sweep over (light_bias, rem_bias) maximizing REM recall s.t.
    light&deep recall >= 0.70. Columns: 0=light,1=deep,2=rem."""
    from sklearn.metrics import recall_score
    best = None
    pred_argmax = oof_proba.argmax(1)
    rec_def = recall_score(ys_mapped, pred_argmax, average=None, labels=[0, 1, 2])
    for lbias in np.linspace(0.0, 0.5, 26):
        for rbias in np.linspace(-0.3, 0.5, 41):
            scores = oof_proba.copy()
            scores[:, 0] += lbias
            scores[:, 2] += rbias
            pred = scores.argmax(1)
            rec = recall_score(ys_mapped, pred, average=None, labels=[0, 1, 2])
            if rec[0] >= 0.70 and rec[1] >= 0.70:
                if best is None or rec[2] > best[2][2]:
                    best = (lbias, rbias, rec)
    return rec_def, best


# --------------------------------------------------------------------------- #
def main():
    feat_df, y, nid = build_dataset()
    counts = {LABEL_NAMES[k]: int((y == k).sum()) for k in sorted(set(y))}
    print("class counts:", counts, flush=True)

    print("\n=== Separation analysis (Cohen's d + ROC-AUC) ===", flush=True)
    sep = separation_report(feat_df, y)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_rows", 200)
    top = sep.head(25)
    print(top.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n=== Training LightGBM (GroupKFold by night) ===", flush=True)
    oof_rem, y_rem, oof_proba, ys_mapped, imp = train_models(feat_df, y, nid)

    from sklearn.metrics import roc_auc_score, recall_score, confusion_matrix
    rem_auc = roc_auc_score(y_rem, oof_rem)
    print(f"REM-vs-rest OOF AUC: {rem_auc:.3f}")

    rec_def, best = threshold_sweep(oof_proba, ys_mapped)
    print(f"3-class argmax recalls [light,deep,rem]: "
          f"{rec_def[0]:.3f} {rec_def[1]:.3f} {rec_def[2]:.3f}")
    if best:
        lbias, rbias, rec = best
        print(f"Best light_bias={lbias:+.3f} rem_bias={rbias:+.3f}  "
              f"recalls [light,deep,rem]: {rec[0]:.3f} {rec[1]:.3f} {rec[2]:.3f}")
    else:
        print("No bias kept light&deep>=0.70 (constraint too tight).")

    print("\n=== Top 25 LightGBM feature importances (3-class, gain) ===")
    print(imp.head(25).to_string(index=False, float_format=lambda v: f"{v:.0f}"))

    # persist artifacts for the report writer
    sep.to_csv(Path(__file__).parent / "rem_separation.csv", index=False)
    imp.to_csv(Path(__file__).parent / "rem_importance.csv", index=False)
    np.savez(Path(__file__).parent / "rem_oof.npz",
             oof_rem=oof_rem, y_rem=y_rem, oof_proba=oof_proba, ys_mapped=ys_mapped)
    print("\nSaved rem_separation.csv, rem_importance.csv, rem_oof.npz")
    return sep, imp, rem_auc, rec_def, best


if __name__ == "__main__":
    main()
