"""Minimal GENEActiv .bin reader (text header + hex pages, 300 samples/page, 12 hex chars/sample).
read(path, t0=None, t1=None) -> (t_unix_utc, xyz_g, fs). Pages outside [t0, t1] are skipped."""
import re
from datetime import datetime, timezone, timedelta
import numpy as np


def _hdr(lines, key):
    for l in lines:
        if l.startswith(key):
            return l.split(':', 1)[1].strip()
    return None


def _ts(s, tz_h):
    d = datetime.strptime(s, '%Y-%m-%d %H:%M:%S:%f')
    return (d.replace(tzinfo=timezone(timedelta(hours=tz_h)))).timestamp()


def read(path, t0=None, t1=None):
    with open(path, 'r', errors='replace') as f:
        lines = f.read().splitlines()
    head = lines[:80]
    tzs = _hdr(head, 'Time Zone') or 'GMT +00:00'
    m = re.search(r'([+-])(\d+):(\d+)', tzs)
    tz_h = (1 if m.group(1) == '+' else -1) * (int(m.group(2)) + int(m.group(3)) / 60) if m else 0
    cal = {k: float(_hdr(head, k)) for k in ('x gain', 'x offset', 'y gain', 'y offset', 'z gain', 'z offset')}
    ts, hexes, fss = [], [], []
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].startswith('Recorded Data'):
            pt = None; fs = None; j = i + 1
            while j < n and not re.fullmatch(r'[0-9A-Fa-f]{60,}', lines[j].strip()):
                if lines[j].startswith('Page Time:'):
                    pt = _ts(lines[j].split(':', 1)[1].strip(), tz_h)
                elif lines[j].startswith('Measurement Frequency:'):
                    fs = float(lines[j].split(':', 1)[1].split()[0])
                j += 1
            if j < n and pt is not None and (t0 is None or (t0 - 600 <= pt <= t1 + 600)):
                ts.append(pt); hexes.append(lines[j].strip()); fss.append(fs)
            i = j + 1
        else:
            i += 1
    if not ts:
        return np.zeros(0), np.zeros((0, 3)), None
    fs = fss[0]
    T, XYZ = [], []
    for pt, hx in zip(ts, hexes):
        k = len(hx) // 12
        a = np.frombuffer(bytes.fromhex(hx[:k * 12]), dtype=np.uint8).reshape(k, 6).astype(np.int64)
        v = np.zeros(k, np.int64)
        for b in range(6):
            v = (v << 8) | a[:, b]
        out = []
        for sh in (36, 24, 12):
            r = (v >> sh) & 0xFFF
            r = np.where(r >= 2048, r - 4096, r)
            out.append(r)
        raw = np.column_stack(out).astype(float)
        g = np.column_stack([(raw[:, c] * 100 - cal[f'{ax} offset']) / cal[f'{ax} gain'] for c, ax in enumerate('xyz')])
        T.append(pt + np.arange(k) / fs); XYZ.append(g)
    return np.concatenate(T), np.vstack(XYZ), fs
