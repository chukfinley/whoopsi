"""Own WHOOP strap nights -> compact format. Labels = WHOOP hypnogram (not PSG).

Night bounds and per-second stages come from the WHOOP deep-dive (algo5_ml
_parse_deep_dive_sleep_bounds). Epochs: a gap-free 30 s grid from the night start to the
night end; label = majority stage of the reference seconds inside [t, t+30) (-1 if none).
The 78 nights are the dates of algorithms/algo12_seq/dataset_aug.npz.
Signals come from algorithms/sleep_v4/signals.read_rows: XYZ little-endian from inner[37]
(the old importer columns accelX/Y/Z/gyro are mis-decoded big-endian), up to 4 RR per row."""
import sys, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'algorithms'))
from psgfmt import save, vec_act
from algorithms.sleep_v4.signals import read_rows
from algo5_ml.features import _parse_deep_dive_sleep_bounds

STAGES = ('awake', 'light', 'deep', 'rem')
PAD = 600   # seconds of signal before/after the night, same in training and predict.py


def whoop_signals(start, end):
    t, xyz, hr, rr, _ = read_rows(int(start) - PAD, int(end) + PAD)
    t = t.astype(float)
    bt, bi = [], []
    for tr, row in zip(t, rr):
        v = [x for x in row if np.isfinite(x)]
        off = 0.0
        for x in reversed(v):          # last beat of a row stamped at the row time
            bt.append(tr - off / 1000.0); bi.append(x); off += x
    bt = np.array(bt); bi = np.array(bi); o = np.argsort(bt, kind='stable')
    hk = np.isfinite(hr); mag = np.linalg.norm(xyz, axis=1); mk = np.isfinite(mag)
    at, av = vec_act(t, xyz)
    if at is None:
        at, av = np.zeros(0), np.zeros(0)
    return dict(ibi_t=bt[o], ibi=bi[o], hr_t=t[hk], hr=hr[hk], mag_t=t[mk], mag=mag[mk], act_t=at, act=av)


def grid30(start, end):
    return np.arange(int(start), int(end) - 29, 30, dtype=float)


def majority30(seconds, lab_t):
    lab = np.full(len(lab_t), -1)
    for i, t0 in enumerate(lab_t.astype(int)):
        c = np.zeros(4, int)
        for s in range(t0, t0 + 30):
            p = seconds.get(s)
            if p in STAGES: c[STAGES.index(p)] += 1
        if c.sum(): lab[i] = int(c.argmax())
    return lab


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / 'data/compact')
    os.makedirs(out, exist_ok=True)
    d = np.load(ROOT / 'algorithms/algo12_seq/dataset_aug.npz', allow_pickle=True)
    for ds in [str(x) for x in d['dates']]:
        seconds, start, end = _parse_deep_dive_sleep_bounds(ds)
        if not seconds: print(ds, 'no reference'); continue
        lab_t = grid30(start, end); lab = majority30(seconds, lab_t)
        sig = whoop_signals(start, end)
        save(f'{out}/whoop_{ds}.npz', 'whoop', ds, lab_t, lab, **sig)
        print(ds, len(lab), int((lab >= 0).sum()), len(sig['ibi']), flush=True)
