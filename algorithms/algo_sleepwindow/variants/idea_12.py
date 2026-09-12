"""IDEA #12: Quality-weighted sleep-window detector.

Hypothesis: epochs vary a lot in signal quality/coverage. Whoop's own window is
computed from confident data; noisy/sparse epochs mislead the classifier. Two levers:

  (A) FEATURES — add signal-quality / coverage descriptors to the base 19:
      - cnt (raw samples in the epoch; already cached, not in BASE_KEYS)
      - cnt z-scored within the night (relative coverage)
      - cnt rolling mean (+-5 epochs) — local coverage stability
      - fraction of VALID neighbors in a +-5 epoch window (invalid = feats is None)
      - is_valid_run_len : length of the contiguous valid stretch this epoch sits in
      - gate features: cheap thresholded "asleep-ish" flags that a boosting model
        can lean on for a crisp boundary —
          gate_hrlow  = hr_z < -0.3      (HR below personal baseline)
          gate_still  = mov_roll below night 40th pct  (little movement)
          gate_hrv    = rmssd above night median        (parasympathetic)
          gate_sleep  = gate_hrlow & gate_still         (combined)
        plus rolling mean of gate_sleep over +-5 epochs (fraction asleep-ish nearby)

  (B) SAMPLE WEIGHT — a model_fn wrapper that passes sample_weight = sqrt(coverage)
      (normalized cnt, clipped) so the model trusts well-sampled epochs more and
      down-weights sparse/noisy ones. Uses HistGBT which supports sample_weight.

Everything is built from the cached per-epoch scalars + their timeline. Base 19
features are always kept.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L


def _nan_rolling_mean(x, half):
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        seg = x[a:b]
        out[i] = np.nanmean(seg) if np.any(~np.isnan(seg)) else np.nan
    return out


def _valid_run_len(valid):
    """For each position, length of the contiguous valid==True run it belongs to."""
    n = len(valid)
    out = np.zeros(n)
    i = 0
    while i < n:
        if valid[i]:
            j = i
            while j < n and valid[j]:
                j += 1
            out[i:j] = j - i
            i = j
        else:
            i += 1
    return out


# module-level store so model_fn wrapper can find the coverage column.
_COV_COL = None


def build_features(night):
    keys = list(L.BASE_KEYS)
    n = len(night["feats"])
    valid = np.array([f is not None for f in night["feats"]])

    cnt = L.epoch_series(night, "cnt")
    mov_roll = L.epoch_series(night, "mov_roll")
    hr_z = L.epoch_series(night, "hr_z")
    rmssd = L.epoch_series(night, "rmssd")

    # coverage / quality
    cnt_valid = cnt[valid]
    cnt_mean = np.nanmean(cnt_valid) if cnt_valid.size else 0.0
    cnt_std = np.nanstd(cnt_valid) if cnt_valid.size else 1.0
    cnt_std = cnt_std if cnt_std > 1e-6 else 1.0
    cnt_z = (cnt - cnt_mean) / cnt_std
    cnt_roll = _nan_rolling_mean(cnt, 5)

    # fraction of valid neighbors in +-5 window
    valid_frac = np.zeros(n)
    for i in range(n):
        a = max(0, i - 5)
        b = min(n, i + 6)
        valid_frac[i] = valid[a:b].mean()
    run_len = _valid_run_len(valid)

    # gate features (night-relative thresholds)
    mov_thr = np.nanpercentile(mov_roll[valid], 40) if valid.any() else np.nan
    rmssd_med = np.nanmedian(rmssd[valid]) if valid.any() else np.nan
    gate_hrlow = (hr_z < -0.3).astype(float)
    gate_still = (mov_roll < mov_thr).astype(float)
    gate_hrv = (rmssd > rmssd_med).astype(float)
    gate_sleep = ((hr_z < -0.3) & (mov_roll < mov_thr)).astype(float)
    gate_sleep_roll = _nan_rolling_mean(gate_sleep, 5)

    extra_names = ["cnt", "cnt_z", "cnt_roll", "valid_frac", "run_len",
                   "gate_hrlow", "gate_still", "gate_hrv", "gate_sleep",
                   "gate_sleep_roll"]
    extras = [cnt, cnt_z, cnt_roll, valid_frac, run_len,
              gate_hrlow, gate_still, gate_hrv, gate_sleep, gate_sleep_roll]

    # remember which output column is coverage (normalized cnt) for sample_weight
    global _COV_COL
    _COV_COL = len(keys) + extra_names.index("cnt")

    rows, idxs = [], []
    for e, f in enumerate(night["feats"]):
        if f is None:
            continue
        row = [f.get(k, 0.0) for k in keys]
        for arr in extras:
            v = arr[e]
            row.append(0.0 if (v is None or np.isnan(v)) else float(v))
        rows.append(row)
        idxs.append(e)
    return np.array(rows, dtype=float), np.array(idxs), keys + extra_names


# ---- sample-weighted model wrapper ----
class WeightedHistGBT:
    """HistGBT that weights training samples by sqrt(normalized coverage)."""

    def __init__(self, cov_col):
        self.cov_col = cov_col
        self.clf = L.default_model()

    def fit(self, X, y):
        cov = X[:, self.cov_col].astype(float)
        # normalize to [0,1] robustly, floor so nothing gets zero weight
        lo, hi = np.percentile(cov, 5), np.percentile(cov, 95)
        if hi <= lo:
            w = np.ones(len(cov))
        else:
            w = np.clip((cov - lo) / (hi - lo), 0.0, 1.0)
        w = np.sqrt(np.clip(w, 0.05, 1.0))  # floor 0.05, sqrt to soften
        self.clf.fit(X, y, sample_weight=w)
        return self

    def predict_proba(self, X):
        return self.clf.predict_proba(X)

    def predict(self, X):
        return self.clf.predict(X)


def make_weighted_model():
    return WeightedHistGBT(_COV_COL if _COV_COL is not None else 19)


if __name__ == "__main__":
    print("=== Variant A: quality/coverage FEATURES only (default HistGBT) ===")
    mA = L.evaluate(build_features=build_features, tol=30, sweep=True,
                    label="idea12_qual_feats")

    print("\n=== Variant B: features + sample_weight by coverage ===")
    mB = L.evaluate(build_features=build_features, model_fn=make_weighted_model,
                    tol=30, sweep=True, label="idea12_qual_weighted")

    best = mA if mA["correct"] >= mB["correct"] else mB
    which = "A(feats)" if best is mA else "B(feats+weight)"
    print(f"\nRESULT idea12_quality_weighted  [best={which}]:")
    print(f"  correct@30 = {best['correct']}/{best['n']}")
    print(f"  correct@60 = {best['correct60']}/{best['n']}")
    print(f"  median onset err = {best['median_onset_err']:.1f} min")
    print(f"  median wake err  = {best['median_wake_err']:.1f} min")
    print(f"  n_features = {best['n_features']}")
    print(f"  best params thr/bridge/min_run = {best['thr']}/{best['bridge']}/{best['min_run']}")
