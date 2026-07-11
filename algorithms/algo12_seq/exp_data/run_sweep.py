"""Part 3: model + weight-scheme sweep on the larger dataset_full.npz.

Same GroupKFold-by-night scoring (eval_harness). Objective: maximize overall
accuracy subject to min-per-class recall >= 0.70 (prefer raising the minimum
first). Awake & REM are the floors, so weight schemes target those.

Run subsets via --group {hist,lgbm,weights,ensemble,all}.
"""
import sys, json, argparse, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_harness import run, DEFAULT_WEIGHTS

NEW = HERE / "dataset_full.npz"

W_BASE = dict(DEFAULT_WEIGHTS)                 # {0:5,1:1,2:3,3:1.8}
W_AW   = {0: 6.5, 1: 1.0, 2: 3.0, 3: 2.2}     # push awake+rem
W_AW2  = {0: 8.0, 1: 1.0, 2: 2.5, 3: 2.6}     # harder awake/rem, ease deep
W_REM  = {0: 5.5, 1: 1.0, 2: 2.5, 3: 3.0}     # rem-heavy
W_FLAT = {0: 7.0, 1: 1.0, 2: 2.0, 3: 2.5}


def hist(name, weights=W_BASE, **p):
    base = dict(max_iter=300, max_depth=4, learning_rate=0.05,
                min_samples_leaf=20, l2_regularization=0.1, max_bins=255)
    base.update(p)
    return {"name": name, "kind": "hist", "params": base, "weights": dict(weights)}


def lgbm(name, weights=W_BASE, class_weight=None, **p):
    base = dict(n_estimators=400, num_leaves=31, max_depth=5, learning_rate=0.04,
                min_child_samples=20, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=0.1)
    base.update(p)
    c = {"name": name, "kind": "lgbm", "params": base, "weights": dict(weights)}
    if class_weight is not None:
        c["class_weight"] = class_weight
        c["weights"] = None
    return c


GROUPS = {
    # HistGBT hyperparameter sweep (weights fixed at base)
    "hist": [
        hist("H_base"),
        hist("H_deep5_iter400", max_iter=400, max_depth=5),
        hist("H_deep6_iter500", max_iter=500, max_depth=6, min_samples_leaf=30),
        hist("H_leaf31_lr04", max_leaf_nodes=31, learning_rate=0.04, max_iter=500),
        hist("H_leaf63_lr03", max_leaf_nodes=63, learning_rate=0.03, max_iter=600,
             min_samples_leaf=40, l2_regularization=0.5),
        hist("H_lr08_iter250", learning_rate=0.08, max_iter=250, max_depth=5),
        hist("H_l2_1_leaf50", l2_regularization=1.0, min_samples_leaf=50,
             max_depth=5, max_iter=400),
    ],
    # LightGBM hyperparameter sweep (weights fixed at base)
    "lgbm": [
        lgbm("L_base"),
        lgbm("L_leaf63", num_leaves=63, max_depth=6, n_estimators=500),
        lgbm("L_leaf15_deep4", num_leaves=15, max_depth=4, n_estimators=600,
             learning_rate=0.03),
        lgbm("L_reg_strong", num_leaves=31, reg_lambda=1.0, reg_alpha=0.5,
             min_child_samples=40, n_estimators=500),
        lgbm("L_balanced", class_weight="balanced", num_leaves=31, n_estimators=400),
    ],
    # weight-scheme sweep on the two strongest base learners
    "weights": [
        hist("H_wAW", weights=W_AW, max_depth=5, max_iter=400),
        hist("H_wAW2", weights=W_AW2, max_depth=5, max_iter=400),
        hist("H_wREM", weights=W_REM, max_depth=5, max_iter=400),
        hist("H_wFLAT", weights=W_FLAT, max_depth=5, max_iter=400),
        lgbm("L_wAW", weights=W_AW, num_leaves=63, max_depth=6, n_estimators=500),
        lgbm("L_wAW2", weights=W_AW2, num_leaves=63, max_depth=6, n_estimators=500),
        lgbm("L_wREM", weights=W_REM, num_leaves=63, max_depth=6, n_estimators=500),
    ],
}


def ensemble_cfgs():
    # soft-vote: strongest hist + strongest lgbm (filled after their runs, but
    # here we hardcode a reasonable trio matching bakeoff make_ensemble spirit)
    members = [
        hist("e_h", max_depth=5, max_iter=400),
        lgbm("e_l", num_leaves=63, max_depth=6, n_estimators=500),
    ]
    return [{"name": "Ens(H+L)_wBase", "kind": "ensemble", "members": members,
             "weights": None},
            {"name": "Ens(H+L)_wAW", "kind": "ensemble",
             "members": [hist("e_h", weights=W_AW, max_depth=5, max_iter=400),
                         lgbm("e_l", weights=W_AW, num_leaves=63, max_depth=6,
                              n_estimators=500)], "weights": None}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="all")
    args = ap.parse_args()

    if args.group == "all":
        cfgs = GROUPS["hist"] + GROUPS["lgbm"] + GROUPS["weights"] + ensemble_cfgs()
    elif args.group == "ensemble":
        cfgs = ensemble_cfgs()
    else:
        cfgs = GROUPS[args.group]

    results = []
    for cfg in cfgs:
        try:
            r = run(cfg, NEW, n_splits=5)
            results.append(r)
        except Exception as e:
            print(f"[{cfg['name']}] FAILED: {e}")

    # rank: feasible (min_rec>=0.70) first by acc desc; else by min_rec desc
    def key(r):
        feasible = r["min_rec"] >= 0.70
        return (feasible, r["acc"] if feasible else r["min_rec"])
    results.sort(key=key, reverse=True)

    print("\n========== SWEEP RANKING (group=%s) ==========" % args.group)
    print(f"{'name':22s} {'acc':>6s} {'min':>6s} {'aw':>5s} {'li':>5s} {'de':>5s} {'rem':>5s} feasible")
    for r in results:
        rc = r["recalls"]
        print(f"{r['name']:22s} {r['acc']*100:6.2f} {r['min_rec']*100:6.1f} "
              f"{rc['awake']*100:5.1f} {rc['light']*100:5.1f} {rc['deep']*100:5.1f} "
              f"{rc['rem']*100:5.1f} {'YES' if r['min_rec']>=0.70 else 'no'}")

    out = HERE / f"sweep_{args.group}.json"
    out.write_text(json.dumps(results, indent=2))
    print("saved", out.name)


if __name__ == "__main__":
    main()
