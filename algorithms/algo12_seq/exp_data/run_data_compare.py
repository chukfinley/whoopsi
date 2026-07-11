"""Part 2: reproduce baseline per-class recall on OLD dataset.npz, then re-run
the SAME recipe on the NEW larger dataset_full.npz. Isolates the delta
attributable to DATA ALONE (identical model config).

Baseline model = bakeoff.py make_histgbt (the published cascade-era base4 config
family): HistGBT max_iter=300 max_depth=4 lr=0.05 min_samples_leaf=20 l2=0.1,
weights {0:5,1:1,2:3,3:1.8}.
"""
import sys, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_harness import run, DEFAULT_WEIGHTS

OLD = HERE.parent / "dataset.npz"
NEW = HERE / "dataset_full.npz"

BASELINE = {
    "name": "baseline_histgbt",
    "kind": "hist",
    "params": dict(max_iter=300, max_depth=4, learning_rate=0.05,
                   min_samples_leaf=20, l2_regularization=0.1, max_bins=255),
    "weights": dict(DEFAULT_WEIGHTS),
}

if __name__ == "__main__":
    res = {}
    print("=== OLD data (cached dataset.npz) ===")
    res["old"] = run(BASELINE, OLD, n_splits=5)
    print("\n=== NEW data (dataset_full.npz) ===")
    res["new"] = run(BASELINE, NEW, n_splits=5)

    print("\n=== DELTA from DATA ALONE (new - old) ===")
    for k in ["awake", "light", "deep", "rem"]:
        d = (res["new"]["recalls"][k] - res["old"]["recalls"][k]) * 100
        print(f"  {k:6s} {res['old']['recalls'][k]*100:5.1f} -> "
              f"{res['new']['recalls'][k]*100:5.1f}  ({d:+.1f}pp)")
    dacc = (res["new"]["acc"] - res["old"]["acc"]) * 100
    dmin = (res["new"]["min_rec"] - res["old"]["min_rec"]) * 100
    print(f"  acc    {res['old']['acc']*100:5.2f} -> {res['new']['acc']*100:5.2f}  ({dacc:+.2f}pp)")
    print(f"  minrec {res['old']['min_rec']*100:5.1f} -> {res['new']['min_rec']*100:5.1f}  ({dmin:+.1f}pp)")

    (HERE / "data_compare.json").write_text(json.dumps(res, indent=2))
    print("\nsaved data_compare.json")
