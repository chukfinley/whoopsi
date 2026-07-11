#!/usr/bin/env python3
"""algo5_crf — CRF + SHAP analysis on top of algo5_ml features.

Two tracks:
  Track A: train sklearn-crfsuite CRF over the existing algo5 features per
           2-min sleep window (115 features in the current build), 5-fold
           cross-validation grouped by night. Compare overall accuracy and
           per-class precision/recall to the algo5_ml HistGBT+Viterbi
           baseline (75.6% LONO per memory; 74.7% in CLAUDE.md).
  Track B: Train HistGBT on ALL data (re-using the algo5/eval_lono config)
           and use SHAP TreeExplainer to identify which features drive
           true Awake windows into Light / REM predictions.

Outputs (in this dir):
  - run.log                 (full stdout via tee)
  - shap_awake_errors.png   (top features driving Awake errors)
  - results.json            (CRF & HistGBT metrics)
  - REPORT.md               (written separately by us after the run)
  - features_cache.pkl      (X, y, night_ids, night_dates) — speeds re-runs
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ALGO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ALGO_DIR))

from data.db_loader import load_from_db
from algo5_ml.features import (
    build_training_data,
    FEATURE_NAMES,
    INT_TO_PHASE,
    PHASE_TO_INT,
)

import sklearn_crfsuite
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold

OUT_DIR = Path(__file__).resolve().parent
SHAP_PNG = OUT_DIR / "shap_awake_errors.png"
RESULTS_JSON = OUT_DIR / "results.json"
CACHE_PKL = OUT_DIR / "features_cache.pkl"
CRF_CACHE_JSON = OUT_DIR / "crf_results_cache.json"

LABELS = ["awake", "light", "deep", "rem"]


# ─────────────────────────────────────────────────────────────────────────────
# Data loading (with disk cache)
# ─────────────────────────────────────────────────────────────────────────────


def load_features(force: bool = False):
    """Load (X, y, night_ids, night_dates) — cached to disk."""
    if CACHE_PKL.exists() and not force:
        print(f"Loading cached features from {CACHE_PKL} ...", flush=True)
        with open(CACHE_PKL, "rb") as f:
            obj = pickle.load(f)
        return obj["X"], obj["y"], obj["night_ids"], obj["night_dates"]

    print("Loading sensor data from DB ...", flush=True)
    df = load_from_db()
    if df is None or df.empty:
        raise SystemExit("No sensor data — aborting.")
    print(f"  loaded {len(df)} rows", flush=True)

    print("Building training data (algo5_ml.features.build_training_data) ...", flush=True)
    t0 = time.time()
    X, y, night_ids, night_dates, _ts = build_training_data(df, overlap=True)
    print(f"  built in {time.time() - t0:.1f}s", flush=True)
    if len(X) == 0:
        raise SystemExit("No training data — aborting.")

    print(f"Saving features cache → {CACHE_PKL} ...", flush=True)
    with open(CACHE_PKL, "wb") as f:
        pickle.dump(
            {"X": X, "y": y, "night_ids": night_ids, "night_dates": night_dates},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    return X, y, night_ids, night_dates


# ─────────────────────────────────────────────────────────────────────────────
# Track A: CRF
# ─────────────────────────────────────────────────────────────────────────────


def _build_sequences_subset(X, y, night_ids, indices, feature_names):
    """Build per-night feature-dict sequences and string labels for the
    given (sorted) night index list."""
    sequences_X = []
    sequences_y = []
    seq_nids = []
    for nid in indices:
        mask = night_ids == nid
        Xn = X[mask]
        yn = y[mask]
        if len(yn) == 0:
            continue
        seq = []
        for row in Xn:
            d = {}
            for j, name in enumerate(feature_names):
                v = float(row[j])
                if not np.isfinite(v):
                    v = 0.0
                d[name] = v
            seq.append(d)
        labels_str = [INT_TO_PHASE[int(c)] for c in yn]
        sequences_X.append(seq)
        sequences_y.append(labels_str)
        seq_nids.append(nid)
    return sequences_X, sequences_y, seq_nids


def run_crf_kfold(X, y, night_ids, night_dates, k=5):
    """k-fold CV grouped by night for CRF.

    Per the task spec: full LONO is too slow given ~250 nights and large
    per-fold training cost; 5-fold gives a meaningful comparison vs the
    HistGBT+Viterbi baseline (75.6% LONO).
    """
    unique_nights = sorted(set(int(n) for n in night_ids.tolist()))
    n_nights = len(unique_nights)
    print(
        f"\n[CRF] {k}-fold grouped CV over {n_nights} nights, "
        f"{len(FEATURE_NAMES)} features",
        flush=True,
    )

    # Use GroupKFold over windows, grouped by night
    gkf = GroupKFold(n_splits=k)
    # Dummy X for splitter; it only uses groups + n_samples
    X_idx = np.arange(len(y))
    folds = list(gkf.split(X_idx, y, groups=night_ids))

    all_pred = []
    all_true = []
    per_night_acc = {}
    fold_accs = []
    t0 = time.time()

    for fold_i, (train_window_idx, test_window_idx) in enumerate(folds):
        train_nights = sorted(set(int(n) for n in night_ids[train_window_idx]))
        test_nights = sorted(set(int(n) for n in night_ids[test_window_idx]))

        train_X_seq, train_y_seq, _ = _build_sequences_subset(
            X, y, night_ids, train_nights, FEATURE_NAMES
        )
        test_X_seq, test_y_seq, test_nids = _build_sequences_subset(
            X, y, night_ids, test_nights, FEATURE_NAMES
        )

        crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs",
            c1=0.1,
            c2=0.1,
            max_iterations=80,
            all_possible_transitions=True,
        )
        try:
            crf.fit(train_X_seq, train_y_seq)
        except Exception as e:
            print(f"  fold {fold_i}: fit failed — {e}", flush=True)
            continue

        # Per-night accuracy & accumulate
        fold_pred = []
        fold_true = []
        for nid, Xs, ys in zip(test_nids, test_X_seq, test_y_seq):
            ps = crf.predict_single(Xs)
            acc_n = float(np.mean(np.array(ps) == np.array(ys)) * 100)
            date = (
                night_dates[nid]
                if 0 <= nid < len(night_dates)
                else f"night_{nid}"
            )
            per_night_acc[date] = acc_n
            fold_pred.extend(ps)
            fold_true.extend(ys)

        fold_acc = float(np.mean(np.array(fold_pred) == np.array(fold_true)) * 100)
        fold_accs.append(fold_acc)
        all_pred.extend(fold_pred)
        all_true.extend(fold_true)
        elapsed = time.time() - t0
        print(
            f"  fold {fold_i + 1}/{k}: acc={fold_acc:5.2f}%  "
            f"({len(fold_pred)} windows, {len(test_nights)} nights) "
            f"[elapsed {elapsed:.1f}s]",
            flush=True,
        )

    overall = float(np.mean(np.array(all_pred) == np.array(all_true)) * 100)
    mean_fold = float(np.mean(fold_accs)) if fold_accs else 0.0
    print(
        f"\n[CRF] Overall accuracy (pooled windows): {overall:.2f}%  "
        f"(mean of folds: {mean_fold:.2f}%)",
        flush=True,
    )

    label_to_int = {n: i for i, n in enumerate(LABELS)}
    y_true_int = np.array([label_to_int[n] for n in all_true])
    y_pred_int = np.array([label_to_int[n] for n in all_pred])
    p, r, f1, support = precision_recall_fscore_support(
        y_true_int,
        y_pred_int,
        labels=list(range(4)),
        zero_division=0,
    )

    per_class = {}
    for idx, name in enumerate(LABELS):
        per_class[name] = {
            "precision": float(p[idx]),
            "recall": float(r[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }
    print("\n[CRF] Per-class:", flush=True)
    for name in LABELS:
        c = per_class[name]
        print(
            f"  {name:>5}: P={c['precision']:.3f} R={c['recall']:.3f} "
            f"F1={c['f1']:.3f} (support={c['support']})",
            flush=True,
        )

    cm = confusion_matrix(y_true_int, y_pred_int, labels=list(range(4)))
    print("\n[CRF] Confusion (rows=true, cols=pred):", flush=True)
    header = "          " + "  ".join(f"{n:>6}" for n in LABELS)
    print(header, flush=True)
    for i, row in enumerate(cm):
        print(
            f"  {LABELS[i]:>6}: " + "  ".join(f"{v:>6}" for v in row),
            flush=True,
        )

    return {
        "method": f"{k}-fold GroupKFold CV",
        "overall_accuracy": overall,
        "mean_fold_accuracy": mean_fold,
        "fold_accuracies": fold_accs,
        "per_class": per_class,
        "per_night": per_night_acc,
        "confusion": cm.tolist(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Track B: SHAP on HistGBT for Awake errors
# ─────────────────────────────────────────────────────────────────────────────


def _make_histgbt():
    """Match eval_lono.py default (run_lono_cv). class_weight via sample_weight."""
    return HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=3,
        learning_rate=0.05,
        min_samples_leaf=15,
        l2_regularization=0.1,
        max_bins=128,
        max_features=0.8,
        random_state=42,
    )


WEIGHT_MAP = {0: 5.0, 1: 1.0, 2: 3.0, 3: 1.8}


def run_shap_awake(X, y, night_ids):
    """Train HistGBT (algo5 config) on all data and explain Awake errors.

    To stay within wallclock budget on heavily contended CPU, we use a
    SINGLE 3-fold grouped CV pass (not 5) to identify Awake-misclassified
    windows, then explain the errors with SHAP on the full-data model.
    Reduced max_iter (100) keeps each fit short.
    """
    import shap
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sample_weights = np.array([WEIGHT_MAP[int(lbl)] for lbl in y])

    # First identify Awake errors via 3-fold grouped CV with a smaller model
    # (max_iter=100) so we get OOF predictions quickly.
    print("[SHAP] 3-fold grouped CV to find Awake misclassifications ...", flush=True)
    preds_cv = np.full(len(y), -1, dtype=int)
    gkf = GroupKFold(n_splits=3)
    fold_iter = list(gkf.split(np.arange(len(y)), y, groups=night_ids))
    cv_t0 = time.time()
    for fold_i, (tr, te) in enumerate(fold_iter):
        m = HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=15,
            l2_regularization=0.1,
            max_bins=128,
            random_state=42,
        )
        sw_t = np.array([WEIGHT_MAP[int(lbl)] for lbl in y[tr]])
        m.fit(X[tr], y[tr], sample_weight=sw_t)
        preds_cv[te] = m.predict(X[te])
        elapsed = time.time() - cv_t0
        print(
            f"  fold {fold_i + 1}/3 done [{elapsed:.1f}s elapsed]",
            flush=True,
        )

    print("\n[SHAP] Training final HistGBT on all data ...", flush=True)
    model = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=3,
        learning_rate=0.05,
        min_samples_leaf=15,
        l2_regularization=0.1,
        max_bins=128,
        random_state=42,
    )
    t0 = time.time()
    model.fit(X, y, sample_weight=sample_weights)
    print(f"  fit done in {time.time() - t0:.1f}s", flush=True)

    awake_idx = np.where(y == PHASE_TO_INT["awake"])[0]
    awake_errors = awake_idx[preds_cv[awake_idx] != PHASE_TO_INT["awake"]]
    awake_to_light = awake_errors[
        preds_cv[awake_errors] == PHASE_TO_INT["light"]
    ]
    awake_to_rem = awake_errors[preds_cv[awake_errors] == PHASE_TO_INT["rem"]]
    awake_to_deep = awake_errors[
        preds_cv[awake_errors] == PHASE_TO_INT["deep"]
    ]

    n_awake = len(awake_idx)
    awake_recall = float(
        (n_awake - len(awake_errors)) / max(1, n_awake) * 100
    )
    print(
        f"[SHAP] Awake total={n_awake}, errors={len(awake_errors)} "
        f"(→light={len(awake_to_light)}, →rem={len(awake_to_rem)}, "
        f"→deep={len(awake_to_deep)})  CV awake_recall={awake_recall:.1f}%",
        flush=True,
    )
    if n_awake == 0:
        print("[SHAP] No awake samples; skipping SHAP.", flush=True)
        return {"awake_total": 0}

    print("[SHAP] Building TreeExplainer on full-data HistGBT ...", flush=True)
    explainer = shap.TreeExplainer(model)

    def top_features_for(indices, target_class, sample_cap=300):
        if len(indices) == 0:
            return []
        if len(indices) > sample_cap:
            rng = np.random.default_rng(0)
            indices = rng.choice(indices, size=sample_cap, replace=False)
        Xs = X[indices]
        sv = explainer.shap_values(Xs)
        if isinstance(sv, list):
            class_sv = sv[target_class]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            class_sv = sv[:, :, target_class]
        else:
            class_sv = sv
        mean_shap = np.mean(class_sv, axis=0)
        mean_abs = np.mean(np.abs(class_sv), axis=0)
        order = np.argsort(-mean_abs)[:10]
        return [
            (FEATURE_NAMES[j], float(mean_shap[j]), float(mean_abs[j]))
            for j in order
        ]

    top_light = top_features_for(awake_to_light, PHASE_TO_INT["light"])
    top_rem = top_features_for(awake_to_rem, PHASE_TO_INT["rem"])
    top_deep = top_features_for(awake_to_deep, PHASE_TO_INT["deep"])

    print(
        "\n[SHAP] Top 10 features driving Awake → Light errors:", flush=True
    )
    for name, mshap, mabs in top_light:
        print(
            f"  {name:>30}: mean_abs={mabs:.4f}  signed={mshap:+.4f}",
            flush=True,
        )
    print("\n[SHAP] Top 10 features driving Awake → REM errors:", flush=True)
    for name, mshap, mabs in top_rem:
        print(
            f"  {name:>30}: mean_abs={mabs:.4f}  signed={mshap:+.4f}",
            flush=True,
        )
    if top_deep:
        print(
            "\n[SHAP] Top 10 features driving Awake → Deep errors (rare):",
            flush=True,
        )
        for name, mshap, mabs in top_deep:
            print(
                f"  {name:>30}: mean_abs={mabs:.4f}  signed={mshap:+.4f}",
                flush=True,
            )

    # Bar chart: union of top features across {Light, REM} side-by-side
    union_names = []
    for L in (top_light, top_rem):
        for name, _, _ in L:
            if name not in union_names:
                union_names.append(name)
    union_names = union_names[:15]

    light_map = {n: a for (n, _, a) in top_light}
    rem_map = {n: a for (n, _, a) in top_rem}
    light_vals = [light_map.get(n, 0.0) for n in union_names]
    rem_vals = [rem_map.get(n, 0.0) for n in union_names]

    y_pos = np.arange(len(union_names))
    bar_h = 0.42
    fig, ax = plt.subplots(figsize=(10, max(4, 0.40 * len(union_names))))
    ax.barh(y_pos - bar_h / 2, light_vals, bar_h, label="Awake → Light")
    ax.barh(y_pos + bar_h / 2, rem_vals, bar_h, label="Awake → REM")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(union_names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP value| on misclassified Awake windows")
    ax.set_title(
        "SHAP feature impact on misclassified Awake windows\n"
        f"(n_light={len(awake_to_light)}, n_rem={len(awake_to_rem)} "
        f"of {n_awake} awake)"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(SHAP_PNG, dpi=120)
    plt.close(fig)
    print(f"\n[SHAP] Saved bar chart → {SHAP_PNG}", flush=True)

    return {
        "awake_total": int(n_awake),
        "awake_errors": int(len(awake_errors)),
        "awake_to_light": int(len(awake_to_light)),
        "awake_to_rem": int(len(awake_to_rem)),
        "awake_to_deep": int(len(awake_to_deep)),
        "awake_recall_cv": awake_recall,
        "top_features_awake_to_light": [
            {"feature": n, "mean_shap": s, "mean_abs_shap": a}
            for (n, s, a) in top_light
        ],
        "top_features_awake_to_rem": [
            {"feature": n, "mean_shap": s, "mean_abs_shap": a}
            for (n, s, a) in top_rem
        ],
        "top_features_awake_to_deep": [
            {"feature": n, "mean_shap": s, "mean_abs_shap": a}
            for (n, s, a) in top_deep
        ],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def main():
    print("=" * 70, flush=True)
    print("  algo5_crf — CRF + SHAP analysis (Tracks A & B)", flush=True)
    print("=" * 70, flush=True)

    force_rebuild = os.environ.get("FORCE_REBUILD") == "1"
    X, y, night_ids, night_dates = load_features(force=force_rebuild)

    print(
        f"\nDataset: {len(X)} windows, {len(night_dates)} nights, "
        f"{X.shape[1]} features",
        flush=True,
    )
    cls_counts = Counter(y.tolist())
    for c in sorted(cls_counts):
        print(
            f"  {INT_TO_PHASE[int(c)]:>5}: {cls_counts[c]:>5} "
            f"({100 * cls_counts[c] / len(y):.1f}%)",
            flush=True,
        )

    if CRF_CACHE_JSON.exists() and os.environ.get("FORCE_CRF") != "1":
        print(f"\n[CRF] Loading cached results from {CRF_CACHE_JSON}", flush=True)
        with open(CRF_CACHE_JSON) as f:
            crf_result = json.load(f)
    else:
        crf_result = run_crf_kfold(X, y, night_ids, night_dates, k=5)
        with open(CRF_CACHE_JSON, "w") as f:
            json.dump(crf_result, f, indent=2)
    shap_result = run_shap_awake(X, y, night_ids)

    out = {
        "n_windows": int(len(X)),
        "n_nights": int(len(night_dates)),
        "n_features": int(X.shape[1]),
        "feature_names": FEATURE_NAMES,
        "class_counts": {
            INT_TO_PHASE[int(c)]: int(v) for c, v in cls_counts.items()
        },
        "crf": crf_result,
        "shap": shap_result,
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {RESULTS_JSON}", flush=True)


if __name__ == "__main__":
    main()
