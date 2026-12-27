"""PSGWatch (Univ. Warsaw, Dane Badawcze UW doi:10.58132/DCQYO1, CC BY 4.0): GENEActiv wrist accel
+ PSG hypnogram (.obci.tag, 20 s pages, AASM). PSG clock = obci.xml firstSampleTimestamp (unix UTC).
One wrist file per subject (left preferred) that covers the PSG night."""
import sys, os, glob, re
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from psgfmt import save, vec_act, to_1hz_instant
import geneactiv

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
MAP = {'wake': 0, 's1': 1, 's2': 1, 's3': 2, 'rem': 3}
for tag in sorted(glob.glob(f'{src}/PsgWatch-*.obci.tag')):
    sid = os.path.basename(tag).split('.')[0]
    xml = f'{src}/{sid}.obci.xml'
    if not os.path.exists(xml): continue
    t_psg = float(re.search(r'firstSampleTimestamp>([\d.]+)<', open(xml).read()).group(1))
    pages = re.findall(r'name="([^"]+)" channelNumber="-1" position="([\d.]+)" length="([\d.]+)"', open(tag).read())
    if not pages: continue
    pos = np.array([float(p[1]) for p in pages]); ln = np.array([float(p[2]) for p in pages])
    st = np.array([MAP.get(p[0], -1) for p in pages])
    end = (pos + ln).max()
    lab_rel = np.arange(0, end - 29, 30.0)
    lab = np.full(len(lab_rel), -1)
    for i, c in enumerate(lab_rel + 15):
        j = np.where((pos <= c) & (c < pos + ln))[0]
        if len(j): lab[i] = st[j[-1]]
    lab_t = t_psg + lab_rel
    cands = sorted(glob.glob(f'{src}/acti/{sid}_*.bin'), key=lambda f: ('right' in f, f))
    done = False
    for f in cands:
        t, xyz, fs = geneactiv.read(f, lab_t[0], lab_t[-1] + 30)
        if len(t) == 0 or t[0] > lab_t[0] + 600 or t[-1] < lab_t[-1] - 600: continue
        k = (t >= lab_t[0] - 600) & (t <= lab_t[-1] + 630); t, xyz = t[k], xyz[k]
        at, av = vec_act(t, xyz)
        mt, mm = to_1hz_instant(t, np.linalg.norm(xyz, axis=1))
        save(f'{out}/psgwatch_{sid}.npz', 'psgwatch', sid, lab_t, lab, mag_t=mt, mag=mm, act_t=at, act=av)
        print(sid, os.path.basename(f), len(lab), (lab >= 0).sum(), len(at), flush=True); done = True
        break
    if not done: print(sid, 'no covering actigraphy', flush=True)
