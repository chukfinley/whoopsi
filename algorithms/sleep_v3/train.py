#!/usr/bin/env python3
"""Train the clean sleep-staging model (context GBDT).

Input: clean features npz from build_dataset.py (or --features).
The model consumes the 385 base features + 417 context features (lags +/-, rolling
moments, cumulative mean).  Validation is always grouped by night; use --holdout
for a chronological forward test (the last N nights never train the model).

Example:
    python3 algorithms/sleep_v3/train.py --features features_clean.npz \
        --out models --cv 5 --holdout 15
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, joblib
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from context import build_ctx, KEYS
from features import STAGES


def metrics(y, p):
    rec = {s: float((p[y == i] == i).mean()) for i, s in enumerate(STAGES)}
    return {'acc': float((p == y).mean()), 'kappa': float(cohen_kappa_score(y, p)),
            'min_recall': float(min(rec.values())), 'recall': rec}


def make_design(feat_path, with_context=True):
    d = np.load(feat_path, allow_pickle=True)
    X = d['X'].astype(np.float32); y = d['y'].astype(int); nid = d['night_ids'].astype(int)
    names = [str(x) for x in d['feature_names']]
    if with_context:
        Xc, cn = build_ctx(X, names, nid, keys=[k for k in KEYS if k in names], lags=(1,2,3,-1,-2), rolls=(3,5,10,15,30,45))
        X = np.hstack([X, Xc]).astype(np.float32); names = names + cn
    keep = [i for i in range(X.shape[1]) if np.nanstd(X[:, i]) > 1e-9]
    return X[:, keep], y, nid, [names[i] for i in keep], [str(x) for x in d['dates']]


def fit_lgbm(X, y, seed=42, n_jobs=8):
    import lightgbm as lgb
    p = dict(n_estimators=600, num_leaves=48, max_depth=6, learning_rate=0.03,
             min_child_samples=15, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, reg_lambda=0.2, n_jobs=n_jobs, verbose=-1, random_state=seed)
    return lgb.LGBMClassifier(**p).fit(X, y, sample_weight=np.array([6., 1., 3., 2.])[y])


def fit_hgb(X, y, seed=42):
    h = HistGradientBoostingClassifier(max_iter=400, max_leaf_nodes=48, learning_rate=0.04,
                                        l2_regularization=1.0, early_stopping=False, random_state=seed)
    return h.fit(X, y, sample_weight=np.array([6., 1., 3., 2.])[y])


def evaluate(proba, y, label):
    for nm, p in [('argmax', proba.argmax(1))]:
        mt = metrics(y, p)
        print(f'{label} {nm}: acc {mt["acc"]*100:.2f}% kappa {mt["kappa"]:.4f} '
              f'min_recall {mt["min_recall"]*100:.1f}% '
              + ' '.join(f'{k}={v*100:.1f}' for k, v in mt['recall'].items()), flush=True)
        return mt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default=str(HERE / 'features_clean.npz'))
    ap.add_argument('--out', default=str(HERE / 'models'))
    ap.add_argument('--cv', type=int, default=0)
    ap.add_argument('--holdout', type=int, default=0)
    ap.add_argument('--no-context', action='store_true')
    ap.add_argument('--model', choices=['lgbm', 'hgb', 'both'], default='both')
    args = ap.parse_args()
    X, y, nid, names, dates = make_design(args.features, with_context=not args.no_context)
    print('design', X.shape, 'nights', len(set(nid.tolist())), flush=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    meta = {'features': names, 'stages': STAGES, 'context_keys': [k for k in KEYS if k in names],
            'train_rows': int(len(y)), 'nights': len(set(nid.tolist()))}
    if args.cv:
        proba = {m: np.zeros((len(y), 4)) for m in (['lgbm','hgb'] if args.model == 'both' else [args.model])}
        t0 = time.time()
        for fi, (tr, te) in enumerate(GroupKFold(args.cv).split(X, y, nid)):
            if 'lgbm' in proba:
                proba['lgbm'][te] = fit_lgbm(X[tr], y[tr]).predict_proba(X[te])
            if 'hgb' in proba:
                proba['hgb'][te] = fit_hgb(X[tr], y[tr]).predict_proba(X[te])
            print('fold', fi, round(time.time()-t0, 1), flush=True)
        for m, p in proba.items():
            evaluate(p, y, f'OOF {m}')
            np.savez_compressed(out / f'oof_{m}.npz', proba=p, y=y, nid=nid)
        if len(proba) == 2:
            evaluate((proba['lgbm'] + proba['hgb']) / 2, y, 'OOF lgbm+hgb')
    if args.holdout:
        test_idx = [dates.index(d) for d in dates[-args.holdout:]]
        te = np.isin(nid, test_idx); tr = ~te
        probs = {}
        for m in (['lgbm','hgb'] if args.model == 'both' else [args.model]):
            model = fit_lgbm(X[tr], y[tr]) if m == 'lgbm' else fit_hgb(X[tr], y[tr])
            probs[m] = model.predict_proba(X[te])
            evaluate(probs[m], y[te], f'HOLDOUT {m}')
            np.savez_compressed(out / f'holdout_{m}.npz', proba=probs[m], y=y[te], nid=nid[te])
        if len(probs) == 2:
            evaluate((probs['lgbm'] + probs['hgb']) / 2, y[te], 'HOLDOUT lgbm+hgb')
    # Final refit on all nights
    if args.model in ('lgbm','both'):
        m = fit_lgbm(X, y); joblib.dump(m, out / 'lgbm.joblib'); print('saved lgbm')
    if args.model in ('hgb','both'):
        m = fit_hgb(X, y); joblib.dump(m, out / 'hgb.joblib'); print('saved hgb')
    json.dump(meta, open(out / 'meta.json', 'w'), indent=1)
    print('saved', out)

if __name__ == '__main__':
    main()
