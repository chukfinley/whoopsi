"""IDEA #14: RandomForest

RandomForestClassifier (n_estimators=300, max_depth=8, n_jobs=1,
class_weight="balanced") on the SAME base features. Tests whether a bagged
tree ensemble with balanced class weights beats HistGBT for sleep-window onset/offset.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L


def model_fn():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(
        n_estimators=300, max_depth=8, n_jobs=1,
        class_weight="balanced", random_state=0)


if __name__ == "__main__":
    m = L.evaluate(build_features=L.build_features_base, model_fn=model_fn,
                   tol=30, sweep=True, label="idea14_randomforest")
    print(f"\nRESULT idea14_randomforest:")
    print(f"  correct@30 = {m['correct']}/{m['n']}")
    print(f"  correct@60 = {m['correct60']}/{m['n']}")
    print(f"  median onset err = {m['median_onset_err']:.1f} min")
    print(f"  median wake err  = {m['median_wake_err']:.1f} min")
    print(f"  n_features = {m['n_features']}")
    print(f"  best params thr/bridge/min_run = {m['thr']}/{m['bridge']}/{m['min_run']}")
