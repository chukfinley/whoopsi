"""Grid-search over Viterbi emission boost factors for algo5_ml.

Uses cached algo5 features. 4-fold GroupKFold. Reports per-class + overall.
Updates eval_lono.py boost values inline when done.
"""
from __future__ import annotations
import pickle, json, time, sys
import numpy as np
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from eval_lono import (
    learn_transition_matrix, learn_initial_probs,
    learn_time_varying_transitions, viterbi_decode_tv, context_blend_proba,
)

CACHE = Path("algo5_crf/features_cache.pkl")
print(f"Loading {CACHE}...")
d = pickle.load(open(CACHE, "rb"))
X, y, night_ids = d["X"], d["y"], np.asarray(d["night_ids"])
print(f"  {X.shape[0]} windows, {X.shape[1]} features, {len(set(night_ids))} nights")

WEIGHT_MAP = {0: 5.0, 1: 1.0, 2: 3.0, 3: 1.8}
sw = np.array([WEIGHT_MAP[l] for l in y])

# Grid: awake_boost, light_boost, deep_boost, rem_boost
GRID = list(product(
    [1.3, 1.5, 1.7, 1.9],      # awake
    [1.0],                      # light fixed
    [0.9, 1.0, 1.1, 1.2],      # deep (currently 1.2, observed over-predicted)
    [1.0, 1.1, 1.2, 1.3],      # rem  (currently 1.0, observed under-predicted)
))
print(f"Grid size: {len(GRID)} configs × 4 folds = {len(GRID)*4} model fits")

K = 4
gkf = GroupKFold(n_splits=K)
folds = list(gkf.split(X, y, groups=night_ids))

# Pre-train one model per fold (re-use across configs — model independent of boost)
print("Pre-training fold models...")
t0 = time.time()
fold_data = []
for fi, (tr_idx, te_idx) in enumerate(folds):
    Xtr, ytr, nids_tr = X[tr_idx], y[tr_idx], night_ids[tr_idx]
    Xte, yte = X[te_idx], y[te_idx]
    m = HistGradientBoostingClassifier(
        max_iter=200, max_depth=3, learning_rate=0.05, min_samples_leaf=15,
        l2_regularization=0.1, max_bins=128, max_features=0.8, random_state=42)
    m.fit(Xtr, ytr, sample_weight=sw[tr_idx])
    proba = m.predict_proba(Xte)
    proba = context_blend_proba(proba, alpha=0.2, lookback=3)
    init_probs = learn_initial_probs(ytr, nids_tr)
    log_init = np.log(np.clip(init_probs, 1e-10, 1.0))
    tr_e, tr_m, tr_l = learn_time_varying_transitions(ytr, nids_tr)
    fold_data.append((proba, yte, log_init, tr_e, tr_m, tr_l))
    print(f"  fold {fi+1}/{K}: {time.time()-t0:.0f}s")

print(f"Pre-training done ({time.time()-t0:.0f}s). Running grid...")


def eval_config(aw, lt, dp, rm):
    all_y, all_p = [], []
    for proba_raw, yte, log_init, tr_e, tr_m, tr_l in fold_data:
        proba = proba_raw.copy()
        proba[:, 0] *= aw; proba[:, 1] *= lt; proba[:, 2] *= dp; proba[:, 3] *= rm
        proba /= proba.sum(axis=1, keepdims=True)
        log_probs = np.log(np.clip(proba, 1e-10, 1.0))
        pred = viterbi_decode_tv(log_probs, tr_e, tr_m, tr_l, log_init)
        all_y.extend(yte); all_p.extend(pred)
    all_y, all_p = np.asarray(all_y), np.asarray(all_p)
    acc = 100 * np.mean(all_p == all_y)
    per_class = {}
    for i, n in enumerate(["awake", "light", "deep", "rem"]):
        t = int(np.sum(all_y == i)); c = int(np.sum((all_y == i) & (all_p == i)))
        per_class[n] = 100*c/t if t else 0
    return acc, per_class


# Baseline (current values)
acc_b, pc_b = eval_config(1.5, 1.0, 1.2, 1.0)
print(f"\nBaseline (aw=1.5 lt=1.0 dp=1.2 rm=1.0):")
print(f"  Overall: {acc_b:.2f}%  Awake: {pc_b['awake']:.0f}%  Light: {pc_b['light']:.0f}%  Deep: {pc_b['deep']:.0f}%  REM: {pc_b['rem']:.0f}%")

results = []
for aw, lt, dp, rm in GRID:
    acc, pc = eval_config(aw, lt, dp, rm)
    results.append((acc, pc, (aw, lt, dp, rm)))

results.sort(key=lambda r: -r[0])
print(f"\nTop 10 by overall acc:")
for acc, pc, p in results[:10]:
    aw, lt, dp, rm = p
    print(f"  acc={acc:.2f}%  aw={aw:.1f} dp={dp:.1f} rm={rm:.1f}  | Aw={pc['awake']:.0f}% Li={pc['light']:.0f}% De={pc['deep']:.0f}% R={pc['rem']:.0f}%")

# Best by balanced score = overall - 0.5*max(50 - awake_recall, 0) — penalize awake collapse
best = max(results, key=lambda r: r[0] - 0.3*max(50 - r[1]["awake"], 0))
acc, pc, (aw, lt, dp, rm) = best
print(f"\nBest balanced (penalize awake<50%):")
print(f"  aw={aw:.1f} lt={lt:.1f} dp={dp:.1f} rm={rm:.1f}")
print(f"  Overall: {acc:.2f}%  Awake: {pc['awake']:.0f}%  Light: {pc['light']:.0f}%  Deep: {pc['deep']:.0f}%  REM: {pc['rem']:.0f}%")
print(f"  vs baseline: {acc-acc_b:+.2f}pp overall, Awake {pc['awake']-pc_b['awake']:+.0f}pp")

# Save
out = {
    "baseline": {"params": [1.5, 1.0, 1.2, 1.0], "acc": acc_b, "per_class": pc_b},
    "best_balanced": {"params": [aw, lt, dp, rm], "acc": acc, "per_class": pc},
    "best_overall": {"params": list(results[0][2]), "acc": results[0][0], "per_class": results[0][1]},
    "top_10": [{"acc": a, "per_class": p, "params": list(prm)} for a, p, prm in results[:10]],
}
Path("algo5_boost_tune.json").write_text(json.dumps(out, indent=2))
print("\nSaved: algo5_boost_tune.json")
