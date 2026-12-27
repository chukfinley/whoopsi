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
from featurize import featurize, GROUPS
from train import Net, make_input
from common import vec_act
from algorithms.sleep_v4.signals import read_rows

STAGE = ['awake', 'light', 'deep', 'rem']


def whoop_record(start, end):
    t, xyz, hr, rr, _ = read_rows(int(start) - 600, int(end) + 600)
    t = t.astype(float)
    bt, bi = [], []
    for tr, row in zip(t, rr):
        v = [x for x in row if np.isfinite(x)]
        off = 0.0
        for x in reversed(v):
            bt.append(tr - off / 1000.0); bi.append(x); off += x
    bt = np.array(bt); bi = np.array(bi); o = np.argsort(bt, kind='stable')
    hk = np.isfinite(hr); mag = np.linalg.norm(xyz, axis=1); mk = np.isfinite(mag)
    at, av = vec_act(t, xyz)
    lab_t = np.arange(int(start), int(end) - 29, 30, dtype=float)
    e = np.zeros(0)
    return dict(lab_t=lab_t, lab=np.full(len(lab_t), -1), ibi_t=bt[o], ibi=bi[o], hr_t=t[hk], hr=hr[hk],
                mag_t=t[mk], mag=mag[mk], act_t=at if at is not None else e, act=av if av is not None else e)


def load_models(tag):
    nets = []
    for f in sorted(glob.glob(str(HERE / f'models/{tag}_s*.pt'))):
        ck = torch.load(f, map_location='cpu', weights_only=False)
        a = ck['args']
        net = Net(len(ck['names']) + 2 + 3, a['hidden'], a['layers'], a['dropout'])
        net.load_state_dict(ck['state']); net.eval(); nets.append(net)
    if not nets:
        raise SystemExit(f'no models/{tag}_s*.pt — run train.py --save-final --tag {tag}')
    return nets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', type=int, required=True)
    ap.add_argument('--end', type=int, required=True)
    ap.add_argument('--tag', default='final')
    ap.add_argument('--json')
    a = ap.parse_args()
    rec = whoop_record(a.start, a.end)
    X, M, _, t, _ = featurize(rec)
    x = torch.from_numpy(make_input(dict(X=X, M=M))[None])
    with torch.no_grad():
        P = np.mean([torch.softmax(n(x)[0], -1).numpy() for n in load_models(a.tag)], 0)
    y = P.argmax(1)
    mins = {s: float((y == i).sum() * 0.5) for i, s in enumerate(STAGE)}
    out = dict(start=a.start, end=a.end, total_sleep_min=mins['light'] + mins['deep'] + mins['rem'],
               in_bed_min=len(y) * 0.5, minutes=mins, sensor_coverage=dict(zip(GROUPS, M.mean(0).round(3).tolist())),
               hypnogram=[STAGE[i] for i in y])
    print(json.dumps({k: v for k, v in out.items() if k != 'hypnogram'}, indent=1))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
