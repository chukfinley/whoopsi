"""Own WHOOP strap nights -> compact format. Labels = WHOOP hypnogram (not PSG).
Grid and labels come from algorithms/algo12_seq/dataset_aug.npz (78 nights, 60 s steps);
each 60 s label is split into two 30 s epochs."""
import sys, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'algorithms/sleep_v3'))
from common import save
from features import load_night_raw

out = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / 'data/compact')
os.makedirs(out, exist_ok=True)
d = np.load(ROOT / 'algorithms/algo12_seq/dataset_aug.npz', allow_pickle=True)
ts_all = d['timestamps'].astype(np.int64); y_all = d['y'].astype(int); nid = d['night_ids'].astype(int)
for k, ds in enumerate(d['dates']):
    i = np.where(nid == k)[0]; i = i[np.argsort(ts_all[i])]
    ts, y = ts_all[i], y_all[i]
    if len(ts) == 0: continue
    df = load_night_raw(int(ts[0]) - 600, int(ts[-1]) + 720)
    if len(df) == 0: continue
    t = df.timestamp.to_numpy(float)
    # beats: rr1..rr3 in row order; the last beat of a row is stamped at the row time
    bt, bi = [], []
    R = df[['rr1Ms', 'rr2Ms', 'rr3Ms']].to_numpy(float)
    for tr, row in zip(t, R):
        v = [x for x in row if np.isfinite(x) and 250 < x < 2200]
        off = 0.0
        for x in reversed(v):
            bt.append(tr - off / 1000.0); bi.append(x); off += x
    bt = np.array(bt); bi = np.array(bi); o = np.argsort(bt, kind='stable'); bt, bi = bt[o], bi[o]
    hr = df.hr_clean.to_numpy(float); hk = np.isfinite(hr)
    # Motion channel: the WHOOP 0.5 Hz accel sample is mostly noise for sleep (wake AUC 0.57
    # on 12 nights), the gyro channel carries the movement (AUC 0.71). The featurizer only
    # uses |diff| of this stream, normalised per night, so a gyro stream fits the slot.
    mag = df.gy.to_numpy(float); mk = np.isfinite(mag)
    lab_t = np.repeat(ts, 2) + np.tile([0, 30], len(ts)); lab = np.repeat(y, 2)
    save(f'{out}/whoop_{ds}.npz', 'whoop', str(ds), lab_t, lab, ibi_t=bt, ibi=bi,
         hr_t=t[hk], hr=hr[hk], mag_t=t[mk], mag=mag[mk])
    print(ds, len(lab), len(bi), int(hk.sum()), int(mk.sum()), flush=True)
