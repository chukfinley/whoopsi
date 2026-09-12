"""Idea #18: Split ensemble.

Train TWO HistGBT models on the SAME base-19 feature pool, split by group:
  - HR/HRV model  : cardiac + HRV + oximetry + temp columns (+ time-of-day)
  - Movement model: accel movement + gyro columns (+ time-of-day)
Average their predict_proba. Time-of-day (hod_sin/hod_cos) is shared by both
so each submodel keeps a circadian prior.

Hypothesis: decorrelating the two physiological channels into separate learners
and averaging reduces variance / gives movement its own vote instead of being
dominated by the (usually stronger) HR features in one joint tree ensemble.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L

# base-19 column order (== L.BASE_KEYS)
NAMES = list(L.BASE_KEYS)

HR_KEYS = ["hr_mean", "hr_min", "hr_std", "hr_z", "hr_below_med",
           "hr_z_roll", "hr_z_roll_lg", "spo", "tmp", "rmssd", "rr_mean",
           "hod_sin", "hod_cos"]
MOV_KEYS = ["mov_mean", "mov_std", "mov_max", "mov_roll", "gy_mean", "gy_std",
            "hod_sin", "hod_cos"]

HR_IDX = [NAMES.index(k) for k in HR_KEYS]
MOV_IDX = [NAMES.index(k) for k in MOV_KEYS]


def _light_model():
    # Lighter HistGBT than default (max_iter 300) so the 2x-model LONO finishes
    # under heavy shared-box contention. Still a real gradient-boosted classifier.
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.08, max_depth=4,
        l2_regularization=1.0, random_state=0)


class SplitEnsemble:
    def __init__(self, hr_idx, mov_idx):
        self.hr_idx = np.array(hr_idx)
        self.mov_idx = np.array(mov_idx)
        self.m_hr = _light_model()
        self.m_mov = _light_model()

    def fit(self, X, y):
        self.m_hr.fit(X[:, self.hr_idx], y)
        self.m_mov.fit(X[:, self.mov_idx], y)
        return self

    def predict_proba(self, X):
        p_hr = self.m_hr.predict_proba(X[:, self.hr_idx])[:, 1]
        p_mov = self.m_mov.predict_proba(X[:, self.mov_idx])[:, 1]
        p = 0.5 * (p_hr + p_mov)
        return np.column_stack([1.0 - p, p])


def model_fn():
    return SplitEnsemble(HR_IDX, MOV_IDX)


if __name__ == "__main__":
    print("=== Idea #18: Split ensemble (HR/HRV + movement) ===", flush=True)
    # Baseline (known): correct@30=46/77, correct@60=59/77, onErr 12, wakeErr 12
    B30, B60 = 46, 59
    res = L.evaluate(build_features=L.build_features_base, model_fn=model_fn,
                     label="idea18_split")
    print(flush=True)
    print(f"BASELINE : correct@30={B30}/77 @60={B60}/77 onErr=12 wakeErr=12", flush=True)
    print(f"IDEA #18 : correct@30={res['correct']}/{res['n']} "
          f"@60={res['correct60']}/{res['n']} "
          f"onErr={res['median_onset_err']:.0f} wakeErr={res['median_wake_err']:.0f} "
          f"feats={res['n_features']}", flush=True)
    beat = (res['correct'] > B30) or \
           (res['correct'] == B30 and res['correct60'] > B60)
    print(f"BEATS BASELINE: {beat}", flush=True)
