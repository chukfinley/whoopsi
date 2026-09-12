"""Idea #19: ExtraTreesClassifier.

Swap the default HistGBT for an ExtraTreesClassifier on the same base-19
feature pool. Extremely randomized trees decorrelate more aggressively than a
gradient booster, and class_weight="balanced" compensates for the sleep/awake
imbalance so awake epochs get more say at the edges.

  ExtraTrees(n_estimators=400, max_depth=None, min_samples_leaf=20,
             n_jobs=1, class_weight="balanced")
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L


def model_fn():
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(
        n_estimators=400, max_depth=None, min_samples_leaf=20,
        n_jobs=1, class_weight="balanced", random_state=0)


if __name__ == "__main__":
    print("=== Idea #19: ExtraTrees ===")
    base = L.evaluate(label="base19")
    res = L.evaluate(build_features=L.build_features_base, model_fn=model_fn,
                     label="idea19_extratrees")
    print()
    print(f"BASELINE : correct@30={base['correct']}/{base['n']} "
          f"@60={base['correct60']}/{base['n']} "
          f"onErr={base['median_onset_err']:.0f} wakeErr={base['median_wake_err']:.0f}")
    print(f"IDEA #19 : correct@30={res['correct']}/{res['n']} "
          f"@60={res['correct60']}/{res['n']} "
          f"onErr={res['median_onset_err']:.0f} wakeErr={res['median_wake_err']:.0f} "
          f"feats={res['n_features']}")
    beat = (res['correct'] > base['correct']) or \
           (res['correct'] == base['correct'] and res['correct60'] > base['correct60'])
    print(f"BEATS BASELINE: {beat}")
