"""TabPFN regressor on Whoop daily scores.

Loads the prepared dataset from algo_xgb/dataset.csv and runs leave-one-out
cross-validation with TabPFNRegressor for each of the three targets:
recovery_score, sleep_score, day_strain.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

# Limit BLAS / torch thread fan-out before importing torch / TabPFN.
for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(var, "4")

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut

from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion


HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "algo_xgb" / "dataset.csv"
TARGETS = ["recovery_score", "sleep_score", "day_strain"]
DROP_COLS = TARGETS + ["date"]


def evaluate_target(df: pd.DataFrame, target: str) -> dict:
    """Run LOO-CV with TabPFNRegressor for a single target column."""
    sub = df.dropna(subset=[target]).reset_index(drop=True)
    feature_cols = [c for c in sub.columns if c not in DROP_COLS]
    X = sub[feature_cols].astype(float).values
    y = sub[target].astype(float).values
    dates = sub["date"].astype(str).tolist()

    print(f"\n=== Target: {target} ===")
    print(f"Rows after NaN drop: {len(sub)}  Features: {len(feature_cols)}")

    loo = LeaveOneOut()
    preds = np.zeros_like(y, dtype=float)
    truths = np.zeros_like(y, dtype=float)

    t_train = 0.0
    t_pred = 0.0
    for i, (train_idx, test_idx) in enumerate(loo.split(X)):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr = y[train_idx]
        # NaN features: TabPFN tolerates NaN, but be safe with median imputation
        # using only the training fold to avoid leakage.
        col_med = np.nanmedian(X_tr, axis=0)
        # Where the entire training column is NaN, fill with 0
        col_med = np.where(np.isnan(col_med), 0.0, col_med)
        nan_mask_tr = np.isnan(X_tr)
        nan_mask_te = np.isnan(X_te)
        if nan_mask_tr.any():
            X_tr = np.where(nan_mask_tr, col_med, X_tr)
        if nan_mask_te.any():
            X_te = np.where(nan_mask_te, col_med, X_te)

        reg = TabPFNRegressor.create_default_for_version(
            ModelVersion.V2,
            device="cpu",
            ignore_pretraining_limits=True,
            n_estimators=4,
            n_jobs=1,
        )
        t0 = time.perf_counter()
        reg.fit(X_tr, y_tr)
        t1 = time.perf_counter()
        yhat = reg.predict(X_te)
        t2 = time.perf_counter()

        t_train += (t1 - t0)
        t_pred += (t2 - t1)
        preds[test_idx] = yhat
        truths[test_idx] = y[test_idx]
        if (i + 1) % 5 == 0 or (i + 1) == len(sub) or i == 0:
            print(
                f"  fold {i+1}/{len(sub)} done  "
                f"fit={t1-t0:.2f}s pred={t2-t1:.2f}s",
                flush=True,
            )

    mae = float(mean_absolute_error(truths, preds))
    rmse = float(np.sqrt(mean_squared_error(truths, preds)))
    try:
        r2 = float(r2_score(truths, preds))
    except Exception:
        r2 = float("nan")

    print(f"MAE  = {mae:.3f}")
    print(f"RMSE = {rmse:.3f}")
    print(f"R²   = {r2:.3f}")
    print(f"Train time total: {t_train:.1f}s   Predict time total: {t_pred:.1f}s")

    return {
        "target": target,
        "n": int(len(sub)),
        "n_features": int(len(feature_cols)),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "train_time_s": t_train,
        "predict_time_s": t_pred,
        "predictions": [
            {"date": dates[i], "y_true": float(truths[i]), "y_pred": float(preds[i])}
            for i in range(len(sub))
        ],
    }


def main():
    print(f"Loading dataset: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"Total rows: {len(df)}  Total cols: {len(df.columns)}")

    results = {}
    overall_start = time.perf_counter()
    for target in TARGETS:
        results[target] = evaluate_target(df, target)
    overall_elapsed = time.perf_counter() - overall_start

    out_json = HERE / "predictions.json"
    summary = {
        "dataset": str(DATA_PATH),
        "total_elapsed_s": overall_elapsed,
        "targets": {
            t: {k: v for k, v in r.items() if k != "predictions"}
            for t, r in results.items()
        },
        "predictions": {t: r["predictions"] for t, r in results.items()},
    }
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_json}")

    # Comparison table
    cmp_lines = []
    cmp_lines.append("# algo_tabpfn — TabPFN Regressor on Whoop Daily Scores\n")
    cmp_lines.append(f"Dataset: `{DATA_PATH}`  ")
    cmp_lines.append(f"Validation: Leave-One-Out CV  ")
    cmp_lines.append(f"Total elapsed: {overall_elapsed:.1f}s\n")
    cmp_lines.append("## Results (LOO-CV)\n")
    cmp_lines.append("| Target | N | MAE | RMSE | R² | Train s | Predict s |")
    cmp_lines.append("|---|---|---|---|---|---|---|")
    for t in TARGETS:
        r = results[t]
        cmp_lines.append(
            f"| {t} | {r['n']} | {r['mae']:.3f} | {r['rmse']:.3f} | {r['r2']:.3f} | "
            f"{r['train_time_s']:.1f} | {r['predict_time_s']:.1f} |"
        )
    cmp_lines.append("\n## Comparison vs other algorithms (MAE)\n")
    cmp_lines.append("| Algo | recovery_score | sleep_score | day_strain |")
    cmp_lines.append("|---|---|---|---|")
    cmp_lines.append("| algo4_calibrated | 2.76 | 1.99 | — |")
    cmp_lines.append("| PySR | 6.20 | 3.33 | 1.04 |")
    cmp_lines.append("| EBM | 13.95 | 9.39 | 3.53 |")
    cmp_lines.append(
        f"| **algo_tabpfn** | **{results['recovery_score']['mae']:.2f}** "
        f"| **{results['sleep_score']['mae']:.2f}** "
        f"| **{results['day_strain']['mae']:.2f}** |"
    )
    report_path = HERE / "REPORT.md"
    report_path.write_text("\n".join(cmp_lines) + "\n")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
