"""algo_ebm — Explainable Boosting Machine: glassbox model for Whoop daily scores.

Trains InterpretML's ExplainableBoostingRegressor per target:
  - recovery_score  (0..100)
  - sleep_score     (0..100)
  - day_strain      (0..21)

EBM is a Generalized Additive Model (GA²M) with shape functions per feature.
Unlike XGBoost, every feature's contribution is a transparent 1-D curve we
can read directly. This is the bridge between black-box ML and a
publishable, human-readable formula.

Pipeline:
  1) Reuse algo_xgb's feature dataset (built from raw sensor DB + deep_dive)
     if available; otherwise build from scratch.
  2) Train EBM with 5-fold CV per target. Print MAE + R².
  3) For each target+top-feature, dump per-feature partial dependence as a PNG
     under curves/{target}_{feature}.png — the actual learned shape of e.g.
     HRV → Recovery, RHR → Recovery.
  4) Save global feature importance ranking (CSV + PNG bar plot).
  5) Save the trained EBMs as joblib for downstream inspection.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from interpret.glassbox import ExplainableBoostingRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
ALGO_DIR = Path(__file__).resolve().parent
CURVES_DIR = ALGO_DIR / "curves"
CURVES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = ALGO_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

XGB_DATASET = ROOT / "algorithms" / "algo_xgb" / "dataset.csv"

TARGETS = ["recovery_score", "sleep_score", "day_strain"]


# =============================================================================
# Dataset
# =============================================================================

def load_dataset() -> pd.DataFrame:
    """Reuse algo_xgb's pre-built dataset.csv. If not present, build it."""
    if XGB_DATASET.exists():
        print(f"[*] Reusing dataset {XGB_DATASET}")
        df = pd.read_csv(XGB_DATASET, index_col="date")
        return df

    print("[*] algo_xgb dataset.csv not found — building from scratch …")
    sys.path.insert(0, str(ROOT / "algorithms" / "algo_xgb"))
    import run as algo_xgb_run  # noqa: E402

    df = algo_xgb_run.build_dataset()
    df.to_csv(XGB_DATASET)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    drop = set(TARGETS)
    return [c for c in df.columns if c not in drop]


# =============================================================================
# EBM training & CV
# =============================================================================

def cv_train_ebm(X: np.ndarray, y: np.ndarray, feat_names: list[str], n_splits: int = 5):
    """5-fold CV. Returns per-fold MAE/R², baseline MAE, mean importances, final model."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_mae, fold_r2, fold_baseline = [], [], []

    # Importances accumulator (size = number of post-fit terms; depends on interactions).
    # We aggregate by feature name across folds (pairs become "f1 & f2").
    importance_acc: dict[str, float] = {}
    importance_count: dict[str, int] = {}

    n_done = 0
    for fi, (tr, te) in enumerate(kf.split(X)):
        if len(tr) < 5 or len(te) < 1:
            continue
        ebm = ExplainableBoostingRegressor(
            feature_names=feat_names,
            interactions=3,           # let it discover up to 3 pairwise terms
            max_bins=128,
            outer_bags=8,
            inner_bags=0,
            learning_rate=0.02,
            min_samples_leaf=2,
            random_state=42,
        )
        ebm.fit(X[tr], y[tr])
        pred = ebm.predict(X[te])
        mae = mean_absolute_error(y[te], pred)
        try:
            r2 = r2_score(y[te], pred) if np.std(y[te]) > 1e-6 else float("nan")
        except Exception:
            r2 = float("nan")
        base_pred = np.full_like(y[te], np.mean(y[tr]), dtype=float)
        base_mae = mean_absolute_error(y[te], base_pred)

        fold_mae.append(mae)
        fold_r2.append(r2)
        fold_baseline.append(base_mae)

        # Term importances
        try:
            term_imp = ebm.term_importances()
            term_names = ebm.term_names_
            for name, imp in zip(term_names, term_imp):
                importance_acc[name] = importance_acc.get(name, 0.0) + float(imp)
                importance_count[name] = importance_count.get(name, 0) + 1
        except Exception as e:
            print(f"    [warn] couldn't get importances on fold {fi}: {e}")

        n_done += 1

    # Average importances across folds
    avg_importance = {
        name: importance_acc[name] / max(1, importance_count[name])
        for name in importance_acc
    }

    # Final model on all data
    final_ebm = ExplainableBoostingRegressor(
        feature_names=feat_names,
        interactions=3,
        max_bins=128,
        outer_bags=8,
        inner_bags=0,
        learning_rate=0.02,
        min_samples_leaf=2,
        random_state=42,
    )
    final_ebm.fit(X, y)

    return {
        "fold_mae": fold_mae,
        "fold_r2": fold_r2,
        "fold_baseline": fold_baseline,
        "avg_importance": avg_importance,
        "model": final_ebm,
    }


# =============================================================================
# Partial dependence plotting
# =============================================================================

def plot_partial_dependence(ebm: ExplainableBoostingRegressor, target: str,
                            feat_names: list[str], top_n: int = 12) -> list[dict]:
    """Plot partial dependence for top-N univariate features. Returns shape descriptors."""
    descriptors: list[dict] = []
    term_names = list(ebm.term_names_)
    term_imp = list(ebm.term_importances())

    # Univariate terms only (no "f1 & f2"), sorted by importance
    uni = [(n, i) for n, i in zip(term_names, term_imp) if " & " not in n]
    uni.sort(key=lambda x: -x[1])
    uni = uni[:top_n]

    intercept = float(ebm.intercept_) if hasattr(ebm, "intercept_") else 0.0

    for name, importance in uni:
        try:
            term_idx = term_names.index(name)
            # ebm.bins_[term_idx] is a list of bin-edge arrays (one per "level")
            bins = ebm.bins_[term_idx][0]
            scores = ebm.term_scores_[term_idx]
            # Drop the leading "missing" bin (index 0) and trailing OOB bin
            # term_scores has length len(bins)+1 typically, with [0]=missing
            # We'll pair x = bin-midpoints with y = scores[1:-1].
            if len(bins) >= 2:
                # bins is array of edges (continuous feature)
                edges = np.asarray(bins, dtype=float)
                mids = 0.5 * (edges[:-1] + edges[1:])
                y_curve = np.asarray(scores[1:1 + len(mids)], dtype=float)
            else:
                # categorical-ish — fall back to indices
                mids = np.arange(len(scores) - 2)
                y_curve = np.asarray(scores[1:-1], dtype=float)
        except Exception as e:
            print(f"    [warn] PD plot failed for {name}: {e}")
            continue

        # Describe shape
        shape = describe_shape(mids, y_curve)
        descriptors.append({
            "feature": name,
            "importance": float(importance),
            "shape": shape,
            "x_min": float(np.min(mids)),
            "x_max": float(np.max(mids)),
            "y_min": float(np.min(y_curve)),
            "y_max": float(np.max(y_curve)),
            "y_at_low": float(y_curve[0]),
            "y_at_high": float(y_curve[-1]),
            "intercept": intercept,
        })

        # Save plot
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(mids, y_curve, lw=2, color="tab:blue")
        ax.axhline(0, color="gray", lw=0.6, linestyle="--", alpha=0.7)
        ax.set_xlabel(name)
        ax.set_ylabel(f"contribution to {target}")
        ax.set_title(f"{target} ← {name}  (importance={importance:.2f}, shape={shape})")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        # Sanitize feature name for filename
        safe = name.replace("/", "_").replace(" ", "_")
        fig.savefig(CURVES_DIR / f"{target}_{safe}.png", dpi=110)
        plt.close(fig)

    return descriptors


def describe_shape(x: np.ndarray, y: np.ndarray) -> str:
    """Heuristic curve shape classification: linear / sigmoid / threshold / U-shape / monotone."""
    if len(y) < 4:
        return "flat"

    y = np.asarray(y, dtype=float)
    spread = float(np.max(y) - np.min(y))
    if spread < 0.5:
        return "flat"

    # Pearson correlation with x → linearity
    try:
        r = float(np.corrcoef(x, y)[0, 1])
    except Exception:
        r = 0.0

    diffs = np.diff(y)
    n_sign_changes = int(np.sum(np.sign(diffs[:-1]) != np.sign(diffs[1:])))

    # Endpoints relative to middle
    mid = y[len(y) // 2]
    lo = y[0]
    hi = y[-1]

    # U-shape: ends both higher than middle (or both lower) — invert U detected the same way
    if lo > mid and hi > mid and (lo - mid) > 0.3 * spread and (hi - mid) > 0.3 * spread:
        return "U-shape"
    if lo < mid and hi < mid and (mid - lo) > 0.3 * spread and (mid - hi) > 0.3 * spread:
        return "inverted-U"

    # Monotone increasing/decreasing
    if abs(r) > 0.92 and n_sign_changes <= 1:
        return "linear"
    if abs(r) > 0.7 and n_sign_changes <= 2:
        return "sigmoid" if abs(r) > 0.85 else "monotone"

    # Threshold: very flat then jump (or vice versa)
    sorted_diffs = np.sort(np.abs(diffs))[::-1]
    if len(sorted_diffs) >= 3 and sorted_diffs[0] > 3 * sorted_diffs[2]:
        return "threshold"

    if n_sign_changes >= 3:
        return "noisy/non-monotone"

    return "monotone" if r > 0 else "decreasing" if r < 0 else "non-linear"


# =============================================================================
# Main
# =============================================================================

def main():
    t0 = time.time()
    df = load_dataset()
    if df.empty:
        print("[!] Empty dataset — aborting.")
        return

    feat_names = feature_columns(df)
    print(f"\n[*] Dataset: n={len(df)} days, p={len(feat_names)} features")
    print(f"    target counts: " + ", ".join(
        f"{t}={int(df[t].notna().sum())}" for t in TARGETS
    ))

    summary: dict = {"features": feat_names, "results": {}}

    for target in TARGETS:
        sub = df.dropna(subset=[target])
        if len(sub) < 10:
            print(f"\n[skip] {target}: only {len(sub)} rows")
            continue

        X = sub[feat_names].values.astype(float)
        X[~np.isfinite(X)] = np.nan
        X = np.where(np.abs(X) > 1e9, np.nan, X)
        # EBM accepts NaN but works better with finite values; fill with column median.
        col_medians = np.nanmedian(X, axis=0)
        for j in range(X.shape[1]):
            mask = ~np.isfinite(X[:, j])
            X[mask, j] = col_medians[j] if np.isfinite(col_medians[j]) else 0.0
        y = sub[target].values.astype(float)

        print(f"\n========== {target}  (n={len(sub)}) ==========")
        print(f"  y: mean={np.mean(y):.2f}, std={np.std(y):.2f}, "
              f"min={np.min(y):.1f}, max={np.max(y):.1f}")

        res = cv_train_ebm(X, y, feat_names)
        mae_mean = float(np.mean(res["fold_mae"]))
        mae_std = float(np.std(res["fold_mae"]))
        r2_mean = float(np.nanmean(res["fold_r2"]))
        baseline = float(np.mean(res["fold_baseline"]))
        print(f"  EBM  fold MAE: " + ", ".join(f"{m:.2f}" for m in res["fold_mae"]))
        print(f"  EBM  fold R²:  " + ", ".join(f"{r:.2f}" for r in res["fold_r2"]))
        print(f"  EBM  overall MAE: {mae_mean:.2f} ± {mae_std:.2f}, "
              f"R²={r2_mean:.2f}  (baseline_mean_MAE={baseline:.2f})")

        # Save final model
        joblib.dump(res["model"], MODELS_DIR / f"ebm_{target}.joblib")

        # Top features (univariate only for the report)
        ranking = sorted(res["avg_importance"].items(), key=lambda kv: -kv[1])
        ranking_uni = [(n, v) for (n, v) in ranking if " & " not in n]
        print(f"  Top 15 univariate features:")
        for rank, (n, v) in enumerate(ranking_uni[:15], 1):
            print(f"    {rank:2d}. {n:<28s}  {v:.3f}")

        # Save importance bar plot (top 20 univariate)
        save_importance_plot(ranking_uni[:20], target)

        # Save importance CSV (all terms)
        imp_df = pd.DataFrame(ranking, columns=["term", "importance"])
        imp_df.to_csv(ALGO_DIR / f"importance_{target}.csv", index=False)

        # Partial dependence curves
        descriptors = plot_partial_dependence(res["model"], target, feat_names, top_n=12)

        summary["results"][target] = {
            "n": int(len(sub)),
            "y_mean": float(np.mean(y)),
            "y_std": float(np.std(y)),
            "ebm_mae_mean": mae_mean,
            "ebm_mae_std": mae_std,
            "ebm_r2_mean": r2_mean,
            "baseline_mae": baseline,
            "fold_mae": res["fold_mae"],
            "fold_r2": res["fold_r2"],
            "intercept": float(res["model"].intercept_) if hasattr(res["model"], "intercept_") else None,
            "top_terms": [{"term": n, "importance": float(v)} for (n, v) in ranking[:20]],
            "top_uni": [{"term": n, "importance": float(v)} for (n, v) in ranking_uni[:15]],
            "shape_descriptors": descriptors,
        }

    with open(ALGO_DIR / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2,
                  default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

    print(f"\n[done] in {time.time() - t0:.1f}s")
    print(f"  models    -> {MODELS_DIR}")
    print(f"  curves    -> {CURVES_DIR}")
    print(f"  summary   -> {ALGO_DIR}/summary.json")


def save_importance_plot(ranking_uni: list[tuple[str, float]], target: str) -> None:
    if not ranking_uni:
        return
    names = [n for (n, _) in ranking_uni][::-1]
    vals = [v for (_, v) in ranking_uni][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(names) + 1))
    ax.barh(np.arange(len(names)), vals, color="tab:purple")
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("EBM term importance (avg across folds)")
    ax.set_title(f"Top features for {target} (univariate)")
    fig.tight_layout()
    fig.savefig(ALGO_DIR / f"importance_{target}.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
