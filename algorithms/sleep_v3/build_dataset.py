#!/usr/bin/env python3
"""Build the clean sleep-staging feature dataset from raw WHOOP sensor rows.

Uses the night timestamps and WHOOP-derived labels in
`algorithms/algo12_seq/dataset_aug.npz` as the evaluation grid (78 nights), and
recomputes every feature from `sensor_records` with features.py.  No WHOOP
deep-dive stress curve, no downsampling, all RR intervals and rawHex channels.

Usage:
    python3 algorithms/sleep_v3/build_dataset.py [--out features_v3_clean.npz]
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from features import load_night_raw, extract_night_features, WINDOW_SEC
from context import build_ctx, KEYS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', default=str(ROOT / 'algorithms/algo12_seq/dataset_aug.npz'))
    ap.add_argument('--out', default=str(HERE / 'features_clean.npz'))
    ap.add_argument('--with-context', action='store_true')
    args = ap.parse_args()
    lab = np.load(args.labels, allow_pickle=True)
    dts = lab['timestamps'].astype(np.int64); d_y = lab['y'].astype(int); d_nid = lab['night_ids'].astype(int)
    dates = [str(x) for x in lab['dates']]
    Xs, ys, nids, tss = [], [], [], []
    names = None
    t0 = time.time()
    for k, ds in enumerate(dates):
        idx = np.where(d_nid == k)[0]
        idx = idx[np.argsort(dts[idx])]
        ts = dts[idx]
        # load buffer around observation grid; labels come from deep-dive bounds only for context
        if len(ts) == 0: continue
        df = load_night_raw(int(ts[0]) - 600, int(ts[-1]) + 600)
        if len(df) == 0: continue
        # night boundaries for cycle features: derive from deep-dive start/end via old parser
        try:
            sys.path.insert(0, str(ROOT / 'algorithms'))
            from algo5_ml.features import _parse_deep_dive_sleep_bounds
            _sec, ns, ne = _parse_deep_dive_sleep_bounds(ds)
        except Exception:
            ns, ne = int(ts[0]), int(ts[-1]) + WINDOW_SEC
        if ns is None:
            ns, ne = int(ts[0]), int(ts[-1]) + WINDOW_SEC
        X, fn = extract_night_features(df, ts, ns, ne)
        if names is None: names = fn
        Xs.append(X.astype(np.float32)); ys.append(d_y[idx]); nids.append(np.full(len(ts), k, dtype=int)); tss.append(ts)
        print(ds, len(ts), f'{time.time()-t0:.0f}s', flush=True)
    X = np.vstack(Xs); y = np.concatenate(ys); nid = np.concatenate(nids); ts = np.concatenate(tss)
    if args.with_context:
        Xc, cnames = build_ctx(X, names, nid, keys=[k for k in KEYS if k in names])
        X = np.hstack([X, Xc]).astype(np.float32); names = names + cnames
    print('saving', X.shape, 'nights', len(set(nid.tolist())), flush=True)
    np.savez_compressed(args.out, X=X, y=y, night_ids=nid, timestamps=ts, dates=np.array(dates), feature_names=np.array(names))
    print('wrote', args.out)

if __name__ == '__main__':
    main()
