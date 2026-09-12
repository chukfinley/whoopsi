"""IDEA #20: Shallow MLP

Same base features (19). Replace the default HistGBT with an MLPClassifier
(hidden_layer_sizes=(64,32), alpha=1e-3, max_iter=400, early_stopping=True)
wrapped in a StandardScaler pipeline (NN needs scaled inputs; base features
include raw HR values that would otherwise dominate).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L


def model_fn():
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=1e-3,
            max_iter=400,
            early_stopping=True,
            random_state=0,
        ),
    )


if __name__ == "__main__":
    m = L.evaluate(build_features=L.build_features_base, model_fn=model_fn,
                   tol=30, sweep=True, label="idea20_mlp")
    print(f"\nRESULT idea20_mlp:")
    print(f"  correct@30 = {m['correct']}/{m['n']}")
    print(f"  correct@60 = {m['correct60']}/{m['n']}")
    print(f"  median onset err = {m['median_onset_err']:.1f} min")
    print(f"  median wake err  = {m['median_wake_err']:.1f} min")
    print(f"  n_features = {m['n_features']}")
    print(f"  best params thr/bridge/min_run = {m['thr']}/{m['bridge']}/{m['min_run']}")
