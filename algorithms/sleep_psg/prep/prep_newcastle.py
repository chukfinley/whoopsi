"""Newcastle PSG + accelerometer 2015 (Zenodo 1160410, CC BY 4.0): GENEActiv wrist (85.7 Hz) + PSG
RemLogic export (30 s, wall clock). Wall clock is read in the GENEActiv header time zone."""
import sys, os, glob, re
from datetime import datetime, timedelta, timezone
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from psgfmt import save, vec_act, to_1hz_instant
import geneactiv

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
MAP = {'W': 0, 'N1': 1, 'N2': 1, 'N3': 2, 'R': 3}
for txt in sorted(glob.glob(f'{src}/psg/mecsleep*_psg.txt')):
    sid = os.path.basename(txt).split('_')[0]
    lines = open(txt, errors='replace').read().replace('\r', '').split('\n')
    date = next(l.split('\t')[1].strip() for l in lines if l.startswith('Recording Date'))
    d0 = datetime.strptime(date, '%d/%m/%Y')
    hi = next(i for i, l in enumerate(lines) if l.startswith('Sleep Stage'))
    cols = [c.strip() for c in lines[hi].split('\t')]
    ci_st = cols.index('Sleep Stage'); ci_t = next(i for i, c in enumerate(cols) if c.startswith('Time'))
    rows = [l.split('\t') for l in lines[hi + 1:] if l.count('\t') >= 2]
    bins = sorted(glob.glob(f'{src}/acc/{sid.upper()}_*.bin'), key=lambda f: ('right' in f, f))
    if not bins:
        print(sid, 'no bin'); continue
    head = open(bins[0], errors='replace').read(4000)
    m = re.search(r'Time Zone:GMT ([+-])(\d+):(\d+)', head)
    tz_h = (1 if m.group(1) == '+' else -1) * (int(m.group(2)) + int(m.group(3)) / 60) if m else 0
    tz = timezone(timedelta(hours=tz_h))
    lab_t, lab = [], []
    prev = None; day = d0
    for r in rows:
        hh, mm_, ss = map(int, r[ci_t].strip().split(':')[:3])
        cur = day.replace(hour=hh, minute=mm_, second=ss)
        if prev is not None and cur < prev - timedelta(hours=1):
            day = day + timedelta(days=1); cur = cur + timedelta(days=1)
        prev = cur
        lab_t.append(cur.replace(tzinfo=tz).timestamp()); lab.append(MAP.get(r[ci_st].strip(), -1))
    lab_t = np.array(lab_t); lab = np.array(lab)
    for f in bins:
        t, xyz, fs = geneactiv.read(f, lab_t[0], lab_t[-1] + 30)
        if len(t) == 0: continue
        cov = (min(t[-1], lab_t[-1] + 30) - max(t[0], lab_t[0])) / (lab_t[-1] + 30 - lab_t[0])
        if cov < 0.6: continue
        kl = (lab_t >= t[0]) & (lab_t + 30 <= t[-1])     # keep only epochs the wrist device covers
        lab_t, lab = lab_t[kl], lab[kl]
        k = (t >= lab_t[0] - 600) & (t <= lab_t[-1] + 630); t, xyz = t[k], xyz[k]
        at, av = vec_act(t, xyz)
        mt, mm = to_1hz_instant(t, np.linalg.norm(xyz, axis=1))
        save(f'{out}/newcastle_{sid}.npz', 'newcastle', sid, lab_t, lab, mag_t=mt, mag=mm, act_t=at, act=av)
        print(sid, os.path.basename(f), 'tz', tz_h, len(lab), (lab >= 0).sum(), len(at), flush=True)
        break
    else:
        rng = []
        for f in bins:
            t, _, _ = geneactiv.read(f)
            rng.append((os.path.basename(f)[:30], datetime.fromtimestamp(t[0], tz).isoformat() if len(t) else None, datetime.fromtimestamp(t[-1], tz).isoformat() if len(t) else None))
        print(sid, 'no covering actigraphy; psg', datetime.fromtimestamp(lab_t[0], tz).isoformat(), datetime.fromtimestamp(lab_t[-1], tz).isoformat(), rng)
