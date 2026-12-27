"""Own WHOOP strap nights -> compact format. Labels = WHOOP hypnogram (not PSG).
Grid and labels come from algorithms/algo12_seq/dataset_aug.npz (78 nights, 60 s steps);
each 60 s label is split into two 30 s epochs.
Signals come from algorithms/sleep_v4/signals.read_rows: XYZ little-endian from inner[37]
(the old importer columns accelX/Y/Z/gyro are mis-decoded big-endian), up to 4 RR per row."""
import sys, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from common import save, vec_act
from algorithms.sleep_v4.signals import read_rows

out = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / 'data/compact')
os.makedirs(out, exist_ok=True)
d = np.load(ROOT / 'algorithms/algo12_seq/dataset_aug.npz', allow_pickle=True)
ts_all = d['timestamps'].astype(np.int64); y_all = d['y'].astype(int); nid = d['night_ids'].astype(int)
for k, ds in enumerate(d['dates']):
    i = np.where(nid == k)[0]; i = i[np.argsort(ts_all[i])]
    ts, y = ts_all[i], y_all[i]
    if len(ts) == 0: continue
    t, xyz, hr, rr, extra = read_rows(int(ts[0]) - 600, int(ts[-1]) + 720)
    if len(t) == 0: continue
    t = t.astype(float)
    bt, bi = [], []
    for tr, row in zip(t, rr):
        v = [x for x in row if np.isfinite(x)]
        off = 0.0
        for x in reversed(v):          # last beat of a row stamped at the row time
            bt.append(tr - off / 1000.0); bi.append(x); off += x
    bt = np.array(bt); bi = np.array(bi); o = np.argsort(bt, kind='stable'); bt, bi = bt[o], bi[o]
    hk = np.isfinite(hr)
    mag = np.linalg.norm(xyz, axis=1); mk = np.isfinite(mag)
    at, av = vec_act(t, xyz)
    lab_t = np.repeat(ts, 2) + np.tile([0, 30], len(ts)); lab = np.repeat(y, 2)
    save(f'{out}/whoop_{ds}.npz', 'whoop', str(ds), lab_t, lab, ibi_t=bt, ibi=bi,
         hr_t=t[hk], hr=hr[hk], mag_t=t[mk], mag=mag[mk], act_t=at, act=av)
    print(ds, len(lab), len(bi), int(hk.sum()), int(mk.sum()), 0 if at is None else len(at), flush=True)
