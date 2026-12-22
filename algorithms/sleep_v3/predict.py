#!/usr/bin/env python3
"""Predict a sleep hypnogram for one night from raw WHOOP sensor rows.

    python3 algorithms/sleep_v3/predict.py --start 1779232226 --end 1779265926

Prints 60-second stage labels (wake/light/deep/rem) as JSON by default.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from features import load_night_raw, extract_night_features, WINDOW_SEC, STRIDE_SEC, STAGES
from context import build_ctx, KEYS


def load_models(model_dir):
    model_dir = Path(model_dir)
    models = []
    for n in ('lgbm.joblib', 'hgb.joblib'):
        p = model_dir / n
        if p.exists(): models.append(joblib.load(p))
    return models


def predict(start_ts, end_ts, model_dir=None, db_path=None):
    model_dir = Path(model_dir or HERE / 'models')
    meta = json.load(open(model_dir / 'meta.json'))
    apps = load_models(model_dir)
    seq_bundle = None
    seq_path = model_dir / 'seq.pt'
    if seq_path.exists():
        import torch
        sys.path.insert(0, str(HERE))
        from sequence import predict_proba as seq_proba
        seq_bundle = torch.load(seq_path, map_location='cpu', weights_only=False)
    if not apps and seq_bundle is None:
        raise FileNotFoundError(f'no model in {model_dir}')
    df = load_night_raw(int(start_ts), int(end_ts), db_path=db_path)
    grid = np.arange(int(start_ts), int(end_ts) - WINDOW_SEC + 1, STRIDE_SEC, dtype=np.int64)
    if len(grid) == 0: return [], []
    X, names = extract_night_features(df, grid, int(start_ts), int(end_ts))
    Xc, cnames = build_ctx(X, names, np.zeros(len(X), dtype=int), keys=[k for k in KEYS if k in names])
    Xd = np.hstack([X, Xc]).astype(np.float32)
    namesd = names + cnames
    want = meta['features']
    Xi = np.zeros((len(Xd), len(want)), dtype=np.float32)
    idx = {n: i for i, n in enumerate(namesd)}
    for j, w in enumerate(want):
        if w in idx: Xi[:, j] = Xd[:, idx[w]]
    p_gb = np.mean([m.predict_proba(Xi) for m in apps], axis=0) if apps else None
    p_sq = None
    if seq_bundle is not None:
        from sequence import predict_proba as seq_proba
        p_sq = seq_proba(seq_bundle, X)
    ens = meta.get('ensemble', {'hgb_weight': 0.6, 'seq_weight': 0.4})
    if p_gb is not None and p_sq is not None:
        p = ens.get('hgb_weight', 0.6) * p_gb + ens.get('seq_weight', 0.4) * p_sq
    elif p_gb is not None: p = p_gb
    else: p = p_sq
    labels = p.argmax(1)
    return [int(t) for t in grid], [STAGES[int(l)] for l in labels]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', type=int, required=True)
    ap.add_argument('--end', type=int, required=True)
    ap.add_argument('--model-dir', default=str(HERE / 'models'))
    a = ap.parse_args()
    ts, labs = predict(a.start, a.end, a.model_dir)
    print(json.dumps({'start': ts[0] if ts else None, 'epoch_s': 60,
                      'stages': labs}, indent=1))
