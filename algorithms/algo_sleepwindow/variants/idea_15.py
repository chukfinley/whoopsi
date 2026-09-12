"""Idea #15: GBT deep tune.

Tune HistGradientBoosting hyperparameters over a small grid (max_depth 3 vs 8,
max_iter 500, learning_rate 0.03, min_samples_leaf 30, l2 2.0). Same base
features (19). Pick the config with best correct@30. Baseline uses
max_iter=300, lr=0.05, max_depth=5, l2=1.0.
"""
import functools
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
print = functools.partial(print, flush=True)  # noqa: A001

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.ensemble import HistGradientBoostingClassifier

from algo_sleepwindow import lib as L


def make_model_fn(**kw):
    def _fn():
        return HistGradientBoostingClassifier(random_state=0, **kw)
    return _fn


# Grid of configs. Baseline first for reference, then the tuning candidates.
CONFIGS = {
    "baseline(d5,it300,lr05,l2_1)": dict(
        max_iter=300, learning_rate=0.05, max_depth=5, l2_regularization=1.0),
    "d3,it500,lr03,leaf30,l2_2": dict(
        max_iter=500, learning_rate=0.03, max_depth=3,
        min_samples_leaf=30, l2_regularization=2.0),
    "d8,it500,lr03,leaf30,l2_2": dict(
        max_iter=500, learning_rate=0.03, max_depth=8,
        min_samples_leaf=30, l2_regularization=2.0),
    "d3,it300,lr05,leaf30,l2_2": dict(
        max_iter=300, learning_rate=0.05, max_depth=3,
        min_samples_leaf=30, l2_regularization=2.0),
}


def main():
    results = {}
    for name, kw in CONFIGS.items():
        res = L.evaluate(
            build_features=L.build_features_base,
            model_fn=make_model_fn(**kw),
            tol=30, sweep=True, label=name)
        results[name] = res

    # pick best by correct@30, tie-break correct@60
    best_name = max(
        results, key=lambda k: (results[k]["correct"], results[k]["correct60"]))
    b = results[best_name]
    print("\n==== BEST CONFIG ====")
    print(f"config = {best_name}  params={CONFIGS[best_name]}")
    print(f"correct@30 = {b['correct']}/{b['n']} ({100*b['correct']/b['n']:.0f}%)")
    print(f"correct@60 = {b['correct60']}/{b['n']} ({100*b['correct60']/b['n']:.0f}%)")
    print(f"median onset err = {b['median_onset_err']:.1f} min")
    print(f"median wake  err = {b['median_wake_err']:.1f} min")
    print(f"n_features = {b['n_features']}")
    print(f"postproc thr={b['thr']} bridge={b['bridge']} min_run={b['min_run']}")
    return best_name, b


if __name__ == "__main__":
    main()
