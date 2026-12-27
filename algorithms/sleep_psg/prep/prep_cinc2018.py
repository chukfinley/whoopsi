"""PhysioNet/CinC Challenge 2018 (training set, 994 PSG nights): ECG -> IBI, AASM stages.
Streams one record at a time from s3://physionet-open (download -> convert -> delete).
Usage: prep_cinc2018.py <workdir> <outdir>"""
import sys, os, subprocess, shutil
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import save
import wfdb, h5py
import neurokit2 as nk

work, out = sys.argv[1], sys.argv[2]
os.makedirs(work, exist_ok=True); os.makedirs(out, exist_ok=True)
S3 = 'https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0/training'
recs = [l.strip().strip('/') for l in open(os.path.join(work, 'RECORDS')) if l.startswith('training/')]
recs = [r.split('/')[1] for r in recs]
for rid in recs:
    dst = f'{out}/cinc18_{rid}.npz'
    if os.path.exists(dst) or os.path.exists(dst + '.fail'):
        continue
    d = os.path.join(work, rid); os.makedirs(d, exist_ok=True)
    try:
        for ext in ('.hea', '.mat', '-arousal.mat'):
            subprocess.run(['curl', '-s', '-f', '-o', f'{d}/{rid}{ext}', f'{S3}/{rid}/{rid}{ext}'], check=True)
        rec = wfdb.rdrecord(f'{d}/{rid}', channel_names=['ECG'])
        fs = rec.fs; ecg = rec.p_signal[:, 0]
        with h5py.File(f'{d}/{rid}-arousal.mat', 'r') as f:
            g = f['data']['sleep_stages']
            st = {k: np.asarray(g[k]).ravel() for k in ('wake', 'nonrem1', 'nonrem2', 'nonrem3', 'rem', 'undefined')}
        n = len(st['wake']); step = int(30 * fs)
        idx = np.arange(0, n - step + 1, step)
        lab = np.full(len(idx), -1)
        for k, v in (('wake', 0), ('nonrem1', 1), ('nonrem2', 1), ('nonrem3', 2), ('rem', 3)):
            lab[st[k][idx + step // 2] > 0] = v
        lab_t = idx / fs
        # trim leading/trailing unscored
        sc = np.where(lab >= 0)[0]
        if len(sc) < 60:
            raise ValueError('too few scored epochs')
        lab_t, lab = lab_t[sc[0]:sc[-1] + 1], lab[sc[0]:sc[-1] + 1]
        clean = nk.ecg_clean(ecg, sampling_rate=fs)
        _, info = nk.ecg_peaks(clean, sampling_rate=fs, correct_artifacts=True)
        r = np.asarray(info['ECG_R_Peaks']) / fs
        save(dst, 'cinc18', rid, lab_t, lab, ibi_t=r[1:], ibi=np.diff(r) * 1000, hr_t=r[1:], hr=60 / np.diff(r))
        print(rid, len(lab), len(r), flush=True)
    except Exception as e:
        open(dst + '.fail', 'w').write(str(e)); print(rid, 'FAIL', e, flush=True)
    finally:
        shutil.rmtree(d, ignore_errors=True)
