"""Awake-vs-Light discrimination analysis.

Loads raw per-second sensor data + deep-dive GT for all nights, builds 2-min
window features (see awake_features.py), then:
  1. ranks features by awake-vs-light ROC-AUC and Cohen's d
  2. tests positional clustering of awake
  3. trains a LightGBM awake-vs-light classifier (GroupKFold by night) and
     reports awake recall at the operating point where light recall >= 0.70

Run: OMP_NUM_THREADS=4 .venv/bin/python3 algo12_seq/analysis/run_awake_analysis.py
"""
import os
import sys
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]   # algorithms/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.db_loader import load_from_db
from algo5_ml.features import _parse_deep_dive_sleep_bounds
from awake_features import build_windows, WINDOW_FEATURE_NAMES, PHASE_TO_INT


def cohens_d(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if pooled < 1e-12:
        return 0.0
    return (np.mean(a) - np.mean(b)) / pooled


def auc(pos, neg):
    """ROC-AUC of a single feature separating pos (awake) from neg (light).
    Returns AUC oriented so >0.5 means higher value => awake."""
    from sklearn.metrics import roc_auc_score
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    x = np.concatenate([pos, neg])
    ok = np.isfinite(x)
    if ok.sum() < 4 or len(np.unique(y[ok])) < 2:
        return 0.5
    a = roc_auc_score(y[ok], x[ok])
    return a


def main():
    print("Loading raw sensor DB...")
    df = load_from_db()
    print(f"  {len(df)} sensor rows, {df['timestamp'].min()}..{df['timestamp'].max()}")

    dd_dir = ROOT / "whoop_backup" / "deep_dive"
    date_strs = sorted({Path(p).stem for p in glob.glob(str(dd_dir / "*.json"))})
    print(f"  {len(date_strs)} deep-dive nights")

    ts_all = df["timestamp"].to_numpy()

    allX, ally, allg = [], [], []
    night_used = 0
    for date_str in date_strs:
        second_gt, start_ts, end_ts = _parse_deep_dive_sleep_bounds(date_str)
        if second_gt is None:
            continue
        # slice sensor rows for this night (with a small margin)
        m = (ts_all >= start_ts - 60) & (ts_all <= end_ts + 60)
        if m.sum() < 60:
            continue
        nd = df.iloc[np.where(m)[0]]
        X, y, meta, _ = build_windows(nd, second_gt, start_ts, end_ts)
        if len(y) == 0:
            continue
        # keep only labelled windows
        keep = y >= 0
        if keep.sum() == 0:
            continue
        allX.append(X[keep])
        ally.append(y[keep])
        allg.append(np.full(keep.sum(), night_used))
        night_used += 1

    X = np.vstack(allX)
    y = np.concatenate(ally)
    g = np.concatenate(allg)
    print(f"\nUsed {night_used} nights, {len(y)} labelled windows")
    names = WINDOW_FEATURE_NAMES

    # label distribution
    for ph, i in PHASE_TO_INT.items():
        print(f"  {ph:6s}: {(y == i).sum():5d} ({(y == i).mean()*100:.1f}%)")

    awake_mask = y == 0
    light_mask = y == 1
    print(f"\nAWAKE windows: {awake_mask.sum()},  LIGHT windows: {light_mask.sum()}")

    # ---- per-feature ranking ----
    print("\n=== Per-feature AWAKE vs LIGHT separation (ranked by |AUC-0.5|) ===")
    rows = []
    for j, nm in enumerate(names):
        pos = X[awake_mask, j]
        neg = X[light_mask, j]
        a = auc(pos, neg)
        d = cohens_d(pos, neg)
        rows.append((nm, a, d, np.nanmean(pos), np.nanmean(neg)))
    rows.sort(key=lambda r: abs(r[1] - 0.5), reverse=True)
    print(f"{'feature':28s} {'AUC':>6s} {'|AUC-.5|':>8s} {'CohenD':>7s} "
          f"{'awake_mu':>10s} {'light_mu':>10s}")
    for nm, a, d, mp, mn in rows:
        print(f"{nm:28s} {a:6.3f} {abs(a-0.5):8.3f} {d:7.3f} {mp:10.4f} {mn:10.4f}")

    # ---- positional clustering test ----
    print("\n=== Positional clustering of AWAKE ===")
    pf_idx = names.index("pos_frac")
    pos_frac_vals = X[:, pf_idx]
    for lab, nm in [(0, "awake"), (1, "light"), (2, "deep"), (3, "rem")]:
        mk = y == lab
        if mk.sum():
            pv = pos_frac_vals[mk]
            print(f"  {nm:6s}: mean pos_frac={pv.mean():.3f}  "
                  f"frac in first20%={np.mean(pv < 0.2):.3f}  last20%={np.mean(pv > 0.8):.3f}")
    # awake rate by night-position bin
    print("  awake rate by position decile:")
    for b in range(10):
        lo, hi = b / 10, (b + 1) / 10
        mk = (pos_frac_vals >= lo) & (pos_frac_vals < hi)
        if mk.sum():
            print(f"    [{lo:.1f},{hi:.1f}): awake={np.mean(y[mk] == 0)*100:5.1f}%  (n={mk.sum()})")

    # ---- LightGBM awake vs light ----
    print("\n=== LightGBM AWAKE vs LIGHT (GroupKFold by night) ===")
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score

    bm = awake_mask | light_mask
    Xb, yb, gb = X[bm], (y[bm] == 0).astype(int), g[bm]   # 1=awake, 0=light
    n_splits = min(5, len(np.unique(gb)))
    gkf = GroupKFold(n_splits=n_splits)

    oof = np.zeros(len(yb))
    oof_fold = np.full(len(yb), -1)
    feat_imp = np.zeros(len(names))
    for fold, (tr, te) in enumerate(gkf.split(Xb, yb, gb)):
        pos_w = (yb[tr] == 0).sum() / max((yb[tr] == 1).sum(), 1)
        clf = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=31,
            min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, scale_pos_weight=pos_w, n_jobs=4, verbose=-1,
        )
        clf.fit(Xb[tr], yb[tr])
        oof[te] = clf.predict_proba(Xb[te])[:, 1]
        oof_fold[te] = fold
        feat_imp += clf.feature_importances_

    overall_auc = roc_auc_score(yb, oof)
    print(f"  OOF awake-vs-light AUC = {overall_auc:.3f}")

    # find threshold where LIGHT recall >= 0.70, maximize awake recall
    # light recall = TN/(TN+FP) among light (yb==0); predict awake if oof>=thr
    best = None
    for thr in np.linspace(0.01, 0.99, 197):
        pred = (oof >= thr).astype(int)
        light_recall = np.mean(pred[yb == 0] == 0)  # light correctly kept light
        awake_recall = np.mean(pred[yb == 1] == 1)
        if light_recall >= 0.70:
            if best is None or awake_recall > best[1]:
                best = (thr, awake_recall, light_recall)
    if best:
        thr, ar, lr = best
        pred = (oof >= thr).astype(int)
        awake_prec = (pred[yb == 1] == 1).sum() / max((pred == 1).sum(), 1)
        print(f"  Operating point thr={thr:.3f}: "
              f"AWAKE recall={ar*100:.1f}%  LIGHT recall={lr*100:.1f}%  "
              f"AWAKE precision={awake_prec*100:.1f}%")
    else:
        print("  No threshold achieved light recall >= 0.70")

    # also report at light recall >= 0.75 and >=0.80
    for target in (0.75, 0.80, 0.85):
        b2 = None
        for thr in np.linspace(0.01, 0.99, 197):
            pred = (oof >= thr).astype(int)
            lr = np.mean(pred[yb == 0] == 0)
            ar = np.mean(pred[yb == 1] == 1)
            if lr >= target and (b2 is None or ar > b2[1]):
                b2 = (thr, ar, lr)
        if b2:
            print(f"  light_recall>={target:.2f}: awake_recall={b2[1]*100:.1f}% (thr={b2[0]:.3f}, light={b2[2]*100:.1f}%)")

    # feature importance
    order = np.argsort(feat_imp)[::-1]
    print("\n  Top 15 LightGBM feature importances:")
    for j in order[:15]:
        print(f"    {names[j]:28s} {feat_imp[j]:.0f}")

    # save machine-readable summary
    out = {
        "n_nights": night_used,
        "n_windows": int(len(y)),
        "label_counts": {ph: int((y == i).sum()) for ph, i in PHASE_TO_INT.items()},
        "awake_vs_light_auc": float(overall_auc),
        "feature_ranking": [
            {"feature": nm, "auc": float(a), "abs_auc": float(abs(a - 0.5)),
             "cohen_d": float(d), "awake_mean": float(mp), "light_mean": float(mn)}
            for nm, a, d, mp, mn in rows
        ],
        "operating_points": {},
    }
    if best:
        out["operating_points"]["light_recall_0.70"] = {
            "thr": float(best[0]), "awake_recall": float(best[1]), "light_recall": float(best[2])}
    with open(Path(__file__).resolve().parent / "awake_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved awake_results.json")


if __name__ == "__main__":
    main()
