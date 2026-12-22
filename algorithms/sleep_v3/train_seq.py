#!/usr/bin/env python3
"""Train the small bidirectional GRU sequence model on clean base features."""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sequence import train
from features import STAGES

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default=str(HERE / 'features_clean.npz'))
    ap.add_argument('--out', default=str(HERE / 'models' / 'seq.pt'))
    ap.add_argument('--epochs', type=int, default=22)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    a = ap.parse_args()
    d = np.load(a.features, allow_pickle=True)
    X = d['X'].astype(np.float32); y = d['y'].astype(int); nid = d['night_ids'].astype(int)
    names = [str(x) for x in d['feature_names']]
    print('training seq on', X.shape, 'nights', len(set(nid.tolist())), flush=True)
    t0 = time.time(); bundle = train(X, y, nid, seeds=tuple(a.seeds), epochs=a.epochs)
    bundle['feature_names'] = names
    bundle['cols_names'] = [names[i] for i in bundle['cols']]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, a.out)
    print('trained in', round(time.time()-t0, 1), 's ->', a.out)
