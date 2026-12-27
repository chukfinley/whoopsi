#!/usr/bin/env python3
"""Score one WHOOP night with the final sleep_psg models (seed ensemble).

  python3 algorithms/sleep_psg/predict.py --start <unix> --end <unix> [--tag final] [--json out.json]

The window [start, end) is the in-bed / sleep window (e.g. from algo_sleepwindow or the WHOOP
cycle). Output: total sleep time, minutes per stage, and the 30 s hypnogram.
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'prep')); sys.path.insert(0, str(ROOT))
from featurize import featurize_cov, GROUPS, NAMES
from train import Net, make_input
from prep_whoop import whoop_signals, grid30

STAGE = ['awake', 'light', 'deep', 'rem']


def whoop_record(start, end):
    """Same timeline as training (prep_whoop): 30 s grid from start, PAD s of signal around it."""
    lab_t = grid30(start, end)
    return dict(lab_t=lab_t, lab=np.full(len(lab_t), -1), **whoop_signals(start, end))


def load_models(tag):
    nets = []
    for f in sorted(glob.glob(str(HERE / f'models/{tag}_s*.pt'))):
        ck = torch.load(f, map_location='cpu', weights_only=False)
        a = ck['args']
        net = Net(len(ck['names']) + 2 + 3, a['hidden'], a['layers'], a['dropout'])
        net.load_state_dict(ck['state']); net.eval(); nets.append(net); names = ck['names']
    if not nets:
        raise SystemExit(f'no models/{tag}_s*.pt — run train.py --save-final --tag {tag}')
    return nets, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', type=int, required=True)
    ap.add_argument('--end', type=int, required=True)
    ap.add_argument('--tag', default='final')
    ap.add_argument('--json')
    a = ap.parse_args()
    if a.end - a.start < 30 * 20:
        raise SystemExit('window shorter than 10 min')
    rec = whoop_record(a.start, a.end)
    X, M, _, t, names, cov = featurize_cov(rec)
    nets, ck_names = load_models(a.tag)
    if ck_names != NAMES:
        raise SystemExit('feature names/order differ from the trained model: retrain')
    out = dict(start=a.start, end=a.end, in_window_min=len(t) * 0.5,
               measured_min=float(cov.sum() * 0.5), no_data_min=float((~cov).sum() * 0.5),
               sensor_coverage=dict(zip(GROUPS, M.mean(0).round(3).tolist())))
    if cov.mean() < 0.5:
        out.update(total_sleep_min=None, minutes=None, note='unknown: sensor data for less than half the window')
        print(json.dumps(out, indent=1)); return
    x = torch.from_numpy(make_input(dict(X=X, M=M))[None])
    with torch.no_grad():
        P = np.mean([torch.softmax(n(x)[0], -1).numpy() for n in nets], 0)
    y = P.argmax(1)
    hyp = [STAGE[i] if c else 'unknown' for i, c in zip(y, cov)]
    mins = {s_: float(((y == i) & cov).sum() * 0.5) for i, s_ in enumerate(STAGE)}
    out.update(total_sleep_min=mins['light'] + mins['deep'] + mins['rem'], minutes=mins,
               note='total_sleep_min counts measured epochs only; no_data_min is not counted as sleep')
    print(json.dumps(out, indent=1))
    if a.json:
        out['hypnogram'] = hyp; out['epoch_start'] = t.astype(int).tolist()
        json.dump(out, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
