"""AAUWSS (Aalborg, Zenodo 16919071, CC BY 4.0): Empatica E4 wrist BVP (64 Hz) + ACC (32 Hz) + PSG
AASM manual scoring. Closest public match to a WHOOP strap (wrist PPG + accel).
Clock: annotation times are naive wall clock. The offset to the E4 unix clock is found by locating
the first aligned-PPG epoch (aligned_sleep_data_set/ppg) inside the raw BVP.csv stream."""
import sys, os, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import save, vec_act, to_1hz_instant
import neurokit2 as nk

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
MAP = {'Wake': 0, 'W': 0, 'N1': 1, 'N2': 1, 'N3': 2, 'REM': 3, 'R': 3}


def read_e4(path):
    with open(path) as f:
        t0 = float(f.readline().split(',')[0]); fs = float(f.readline().split(',')[0])
    x = np.loadtxt(path, delimiter=',', skiprows=2)
    return t0, fs, x


for d in sorted(glob.glob(f'{src}/empatica/subject_*')):
    sid = os.path.basename(d)
    n = int(sid.split('_')[1])
    ann = f'{src}/annotations/subject_{n:02d}_manual_annotation.xlsx'
    pk = f'{src}/aligned_sleep_data_set/ppg/{sid}_ppg.pkl'
    if not (os.path.exists(ann) and os.path.exists(pk)):
        print(sid, 'missing files'); continue
    a = pd.read_excel(ann)
    tn = pd.to_datetime(a['Event Start Time']).to_numpy().astype('datetime64[ns]').astype(np.int64) / 1e9   # naive as if UTC
    lab = np.array([MAP.get(str(s).strip(), -1) for s in a['Sleep Stage']])
    bt0, bfs, bvp = read_e4(f'{d}/BVP.csv')
    P = pd.read_pickle(pk)
    first = P.iloc[0, :64 * 30].to_numpy(float)
    p_t0 = np.datetime64(P['time'].iloc[0][0], 'ns').astype(np.int64) / 1e9
    # locate the epoch in the raw stream: exact match of a 64-sample run
    probe = first[:64]
    cand = np.where(np.isclose(bvp, probe[0], atol=1e-6))[0]
    hit = None
    for c in cand:
        if c + 64 <= len(bvp) and np.allclose(bvp[c:c + 64], probe, atol=1e-3):
            hit = c; break
    if hit is None:
        print(sid, 'no BVP alignment'); continue
    off = (bt0 + hit / bfs) - p_t0
    lab_t = tn + off
    print(sid, 'clock offset (s):', round(off, 3), flush=True)
    # beats from raw PPG
    t_b = bt0 + np.arange(len(bvp)) / bfs
    k = (t_b >= lab_t[0] - 600) & (t_b <= lab_t[-1] + 630)
    sig = nk.ppg_clean(bvp[k], sampling_rate=bfs)
    pk_i = nk.ppg_findpeaks(sig, sampling_rate=bfs)['PPG_Peaks']
    r = t_b[k][pk_i]
    ibi = np.diff(r) * 1000
    at0, afs, acc = read_e4(f'{d}/ACC.csv')
    t_a = at0 + np.arange(len(acc)) / afs
    ka = (t_a >= lab_t[0] - 600) & (t_a <= lab_t[-1] + 630)
    xyz = acc[ka] / 64.0
    at, av = vec_act(t_a[ka], xyz)
    mt, mm = to_1hz_instant(t_a[ka], np.linalg.norm(xyz, axis=1))
    save(f'{out}/aauwss_{sid}.npz', 'aauwss', sid, lab_t, lab, ibi_t=r[1:], ibi=ibi, hr_t=r[1:], hr=60000 / ibi,
         mag_t=mt, mag=mm, act_t=at, act=av)
    print(sid, len(lab), (lab >= 0).sum(), len(r), len(at), flush=True)
