"""MIT-BIH Polysomnographic Database (slpdb, 18 records): ECG -> IBI, R&K stages per 30 s."""
import sys, os, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from psgfmt import save
import wfdb
import neurokit2 as nk

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
MAP = {'W': 0, '1': 1, '2': 1, '3': 2, '4': 2, 'R': 3}
for hea in sorted(glob.glob(f'{src}/*.hea')):
    rid = os.path.basename(hea)[:-4]
    try:
        rec = wfdb.rdrecord(f'{src}/{rid}')
        ci = next(i for i, n in enumerate(rec.sig_name) if n.upper().startswith('ECG'))
        fs = rec.fs; ecg = rec.p_signal[:, ci]
        ann = wfdb.rdann(f'{src}/{rid}', 'st')
        lab_t, lab = [], []
        for s, note in zip(ann.sample, ann.aux_note):
            note = note.replace('\x00', '').strip()   # some .st notes end with NUL (slp41/45)
            tok = note.split(' ')[0] if note else ''
            lab_t.append(s / fs); lab.append(MAP.get(tok, -1))
        clean = nk.ecg_clean(ecg, sampling_rate=fs)
        _, info = nk.ecg_peaks(clean, sampling_rate=fs, correct_artifacts=True)
        r = np.asarray(info['ECG_R_Peaks']) / fs
        save(f'{out}/slpdb_{rid}.npz', 'slpdb', rid, lab_t, lab, ibi_t=r[1:], ibi=np.diff(r) * 1000, hr_t=r[1:], hr=60 / np.diff(r))
        print(rid, len(lab), len(r), flush=True)
    except Exception as e:
        print(rid, 'FAIL', e, flush=True)
