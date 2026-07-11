"""Train final on-device models on ALL 78 nights and export a compact JSON the
Dart engine loads as an asset. Mirrors train_ondevice.py's feature set + decode.

Output: apps/app/assets/sleep_model.json
  {
    "features": [...portable feature names in order...],
    "znight_cols": [...],            # appended as <name>_zn after base features
    "decode": {gate_w, temp, aw_boost, rem_boost, rem_alpha,
               log_trans (4x4), log_init (4)},
    "base4":  {"n_class":4, "trees":[{f,t,l,r,v,leaf}...]},  # 600*4 trees
    "gate_awake": {"trees":[...]},   # binary, sigmoid
    "gate_rem":   {"trees":[...]}
  }
Each tree node: flat arrays for compactness:
  feature[], threshold[], left[], right[], value[]  (value only at leaves)
We emit nested dicts -> Dart parses recursively. To keep size sane we use short keys.
"""
import sys, json
from pathlib import Path
import numpy as np
import lightgbm as lgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

# reuse the exact training setup
import train_ondevice as T

OUT = HERE.parent.parent / "apps" / "app" / "assets" / "sleep_model.json"


def tree_to_node(ts):
    """Convert a LightGBM tree_structure dict to compact nested node.
    leaf: {"v": value}; split: {"f":feat, "t":thr, "dl":default_left(0/1),
           "l":left, "r":right}"""
    if "leaf_value" in ts:
        return {"v": float(ts["leaf_value"])}
    return {
        "f": int(ts["split_feature"]),
        "t": float(ts["threshold"]),
        "dl": 1 if ts.get("default_left", True) else 0,
        "l": tree_to_node(ts["left_child"]),
        "r": tree_to_node(ts["right_child"]),
    }


def dump_trees(model):
    dj = model.booster_.dump_model()
    return [tree_to_node(ti["tree_structure"]) for ti in dj["tree_info"]]


def main():
    Xz = T.Xz_all
    y = T.y
    print(f"training final models on {len(np.unique(T.nid))} nights, "
          f"{Xz.shape[0]} windows, {Xz.shape[1]} features", flush=True)
    base = lgb.LGBMClassifier(**T.LGB_BASE).fit(Xz, y)
    ga = lgb.LGBMClassifier(**T.LGB_GATE).fit(Xz, (y == 0).astype(int))
    gr = lgb.LGBMClassifier(**T.LGB_GATE).fit(Xz, (y == 3).astype(int))
    print("models fit, dumping trees...", flush=True)

    log_T, log_init = T.TRANS

    out = {
        "features": T.keep_names,
        "znight_cols": T.ZCOLS,
        "decode": {
            "gate_w": T.GATE_W, "temp": T.TEMP,
            "aw_boost": T.AW_BOOST, "rem_boost": T.REM_BOOST,
            "rem_alpha": T.REM_ALPHA,
            "log_trans": log_T.tolist(),
            "log_init": log_init.tolist(),
        },
        "base4": {"n_class": 4, "trees": dump_trees(base)},
        "gate_awake": {"trees": dump_trees(ga)},
        "gate_rem": {"trees": dump_trees(gr)},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    sz = OUT.stat().st_size / 1e6
    print(f"wrote {OUT}  ({sz:.1f} MB)")
    print(f"  base4 trees: {len(out['base4']['trees'])}  "
          f"gate_a: {len(out['gate_awake']['trees'])}  "
          f"gate_r: {len(out['gate_rem']['trees'])}")
    print(f"  features: {len(out['features'])} + znight {len(out['znight_cols'])} "
          f"= {Xz.shape[1]} total inputs")


if __name__ == "__main__":
    main()
