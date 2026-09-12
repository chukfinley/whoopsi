"""IDEA #13: LogReg

Plain LogisticRegression on the SAME base features, but standardized first
via a Pipeline(StandardScaler -> LogisticRegression, max_iter=1000).
Tests whether a simple linear model generalizes better on 77 nights than HistGBT.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L


def model_fn():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=1)),
    ])


if __name__ == "__main__":
    m = L.evaluate(build_features=L.build_features_base, model_fn=model_fn,
                   tol=30, sweep=True, label="idea13_logreg")
    print(f"\nRESULT idea13_logreg:")
    print(f"  correct@30 = {m['correct']}/{m['n']}")
    print(f"  correct@60 = {m['correct60']}/{m['n']}")
    print(f"  median onset err = {m['median_onset_err']:.1f} min")
    print(f"  median wake err  = {m['median_wake_err']:.1f} min")
    print(f"  n_features = {m['n_features']}")
    print(f"  best params thr/bridge/min_run = {m['thr']}/{m['bridge']}/{m['min_run']}")
