"""IDEA #21: Many-leaf GBT

Same base features (19). Replace the default depth-5 HistGBT with a wider
tree config: max_leaf_nodes=63, max_iter=400, learning_rate=0.04,
early_stopping=True. More leaves per tree + more iterations + slower LR to
see if a higher-capacity but regularized-by-early-stopping model captures the
onset/offset transition better than the baseline depth-5 model.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L


def model_fn():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_leaf_nodes=63,
        max_depth=None,
        max_iter=400,
        learning_rate=0.04,
        early_stopping=True,
        l2_regularization=1.0,
        random_state=0,
    )


if __name__ == "__main__":
    m = L.evaluate(build_features=L.build_features_base, model_fn=model_fn,
                   tol=30, sweep=True, label="idea21_manyleaf")
    print(f"\nRESULT idea21_manyleaf:")
    print(f"  correct@30 = {m['correct']}/{m['n']}")
    print(f"  correct@60 = {m['correct60']}/{m['n']}")
    print(f"  median onset err = {m['median_onset_err']:.1f} min")
    print(f"  median wake err  = {m['median_wake_err']:.1f} min")
    print(f"  n_features = {m['n_features']}")
    print(f"  best params thr/bridge/min_run = {m['thr']}/{m['bridge']}/{m['min_run']}")
