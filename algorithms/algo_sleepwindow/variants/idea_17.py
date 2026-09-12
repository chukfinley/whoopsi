"""Idea #17: Calibrated probabilities.

Wrap the baseline HistGBT in CalibratedClassifierCV (isotonic, cv=3) so the
probability timeline is better calibrated before thresholding. Same base
features as the baseline.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from algo_sleepwindow import lib as L


def model_fn():
    from sklearn.calibration import CalibratedClassifierCV
    base = L.default_model()
    return CalibratedClassifierCV(base, method="isotonic", cv=3)


if __name__ == "__main__":
    res = L.evaluate(
        build_features=L.build_features_base,
        model_fn=model_fn,
        tol=30,
        sweep=True,
        label="idea17_calibrated",
    )
    print()
    print("=== FINAL METRICS (idea 17: calibrated isotonic cv=3) ===")
    print(f"correct@30      : {res['correct']}/{res['n']}")
    print(f"correct@60      : {res['correct60']}/{res['n']}")
    print(f"median onset err: {res['median_onset_err']:.1f} min")
    print(f"median wake err : {res['median_wake_err']:.1f} min")
    print(f"n_features      : {res['n_features']}")
    print(f"best thr/bridge/min_run: {res['thr']}/{res['bridge']}/{res['min_run']}")
