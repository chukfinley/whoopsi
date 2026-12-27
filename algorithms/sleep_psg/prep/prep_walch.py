"""Walch et al. 2019 (PhysioNet sleep-accel): Apple Watch accel + HR, PSG labels."""
import sys, glob, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import save, to_1hz_instant, vec_act

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
MAP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3}
for lf in sorted(glob.glob(f'{src}/labels/*_labeled_sleep.txt')):
    sid = os.path.basename(lf).split('_')[0]
    L = np.loadtxt(lf)
    lab_t = L[:, 0]; lab = np.array([MAP.get(int(s), -1) for s in L[:, 1]])
    t0, t1 = lab_t[0] - 600, lab_t[-1] + 630
    H = np.loadtxt(f'{src}/heart_rate/{sid}_heartrate.txt', delimiter=',')
    H = H[(H[:, 0] >= t0) & (H[:, 0] <= t1)]
    M = np.loadtxt(f'{src}/motion/{sid}_acceleration.txt')
    M = M[(M[:, 0] >= t0) & (M[:, 0] <= t1)]
    mag = np.sqrt((M[:, 1:4] ** 2).sum(1))
    mt, mm = to_1hz_instant(M[:, 0], mag) if len(M) > 10 else (None, None)
    at, av = vec_act(M[:, 0], M[:, 1:4]) if len(M) > 10 else (None, None)
    save(f'{out}/walch_{sid}.npz', 'walch', sid, lab_t, lab, hr_t=H[:, 0], hr=H[:, 1], mag_t=mt, mag=mm, act_t=at, act=av)
    print(sid, len(lab), len(H), 0 if mt is None else len(mt), flush=True)
