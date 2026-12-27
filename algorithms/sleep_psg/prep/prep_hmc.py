"""HMC sleep staging (PhysioNet hmc-sleep-staging 1.1): PSG ECG -> R-peaks -> IBI, AASM labels.
No wrist accelerometer in this set; it trains the cardiac branch only."""
import sys, glob, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from psgfmt import save
import mne
mne.set_log_level('ERROR')
import neurokit2 as nk

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
MAP = {'Sleep stage W': 0, 'Sleep stage N1': 1, 'Sleep stage N2': 1, 'Sleep stage N3': 2, 'Sleep stage R': 3}
for edf in sorted(glob.glob(f'{src}/recordings/SN[0-9][0-9][0-9].edf')):
    sid = os.path.basename(edf)[:-4]
    dst = f'{out}/hmc_{sid}.npz'
    if os.path.exists(dst):
        continue
    sc = f'{src}/recordings/{sid}_sleepscoring.txt'
    if not os.path.exists(sc):
        continue
    lab_t, lab, lights = [], [], [None, None]
    for line in open(sc).read().splitlines()[1:]:
        p = [x.strip() for x in line.split(',')]
        if len(p) < 5: continue
        if p[4] in MAP and float(p[3]) == 30:
            lab_t.append(float(p[2])); lab.append(MAP[p[4]])
        elif p[4] == 'Lights off': lights[0] = float(p[2])
        elif p[4] == 'Lights on': lights[1] = float(p[2])
    lab_t = np.array(lab_t); lab = np.array(lab)
    # keep the lights-off .. lights-on period (in bed), like a wearable sleep window
    if lights[0] is not None:
        k = lab_t >= lights[0] - 30
        if lights[1] is not None: k &= lab_t < lights[1]
        lab_t, lab = lab_t[k], lab[k]
    try:
        ch = next(c for c in mne.io.read_raw_edf(edf, preload=False).ch_names if 'ECG' in c.upper())
        raw = mne.io.read_raw_edf(edf, include=[ch], preload=True)
        fs = raw.info['sfreq']; ecg = raw.get_data()[0]
        clean = nk.ecg_clean(ecg, sampling_rate=fs)
        _, info = nk.ecg_peaks(clean, sampling_rate=fs, correct_artifacts=True)
        r = np.asarray(info['ECG_R_Peaks']) / fs
        ibi_t = r[1:]; ibi = np.diff(r) * 1000
        hr_t = ibi_t; hr = 60000 / ibi
    except Exception as e:
        print(sid, 'ECG FAIL', e, flush=True); continue
    save(dst, 'hmc', sid, lab_t, lab, ibi_t=ibi_t, ibi=ibi, hr_t=hr_t, hr=hr)
    print(sid, len(lab), len(ibi), flush=True)
