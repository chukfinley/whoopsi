"""Shared compact format for every source.

One .npz per recording (night):
  dataset, subject        str
  lab_t, lab              epoch start (s, recording clock) and stage 0..3, 30 s epochs
                          (0 awake, 1 light = N1+N2, 2 deep = N3, 3 REM; -1 = unscored)
  ibi_t, ibi              beat time (s) and inter-beat interval (ms)   [optional, may be empty]
  hr_t, hr                heart-rate sample time (s) and bpm           [optional]
  mag_t, mag              1 Hz acceleration magnitude (g), one instantaneous sample per second
                          (matches the WHOOP 1 Hz rows)                  [optional]
  act_t, act              motion intensity per sample: norm of the difference of consecutive
                          XYZ vectors (g) on a 2 s grid, gaps > 3 s dropped. Preferred over
                          mag when present (arm rotation keeps |a| ~ 1 g but turns the vector)
The featurizer only reads this format, so a new dataset needs only a converter.
"""
import numpy as np

EPOCH = 30
STAGES = ['awake', 'light', 'deep', 'rem']


def save(path, dataset, subject, lab_t, lab, ibi_t=None, ibi=None, hr_t=None, hr=None, mag_t=None, mag=None, act_t=None, act=None):
    e = np.zeros(0, dtype=np.float64)
    np.savez_compressed(
        path, dataset=dataset, subject=str(subject),
        lab_t=np.asarray(lab_t, np.float64), lab=np.asarray(lab, np.int8),
        ibi_t=e if ibi_t is None else np.asarray(ibi_t, np.float64),
        ibi=e if ibi is None else np.asarray(ibi, np.float32),
        hr_t=e if hr_t is None else np.asarray(hr_t, np.float64),
        hr=e if hr is None else np.asarray(hr, np.float32),
        mag_t=e if mag_t is None else np.asarray(mag_t, np.float64),
        mag=e if mag is None else np.asarray(mag, np.float32),
        act_t=e if act_t is None else np.asarray(act_t, np.float64),
        act=e if act is None else np.asarray(act, np.float32))


def vec_act(t, xyz, grid_s=2.0, max_gap=3.0):
    """Sample XYZ on a fixed grid (nearest sample) and return |xyz_i - xyz_{i-1}|."""
    t = np.asarray(t, float); xyz = np.asarray(xyz, float)
    k = np.isfinite(xyz).all(1); t, xyz = t[k], xyz[k]
    if len(t) < 10:
        return None, None
    o = np.argsort(t); t, xyz = t[o], xyz[o]
    if np.median(np.diff(t)) < grid_s * 0.75:     # dense stream (watch): resample to grid
        g = np.arange(np.ceil(t[0]), t[-1], grid_s)
        j = np.clip(np.searchsorted(t, g), 1, len(t) - 1)
        j = np.where(np.abs(t[j - 1] - g) < np.abs(t[j] - g), j - 1, j)
        ok = np.abs(t[j] - g) < 0.5
        t, xyz = g[ok], xyz[j][ok]
    d = np.linalg.norm(np.diff(xyz, axis=0), axis=1); dt = np.diff(t)
    ok = (dt > 0) & (dt <= max_gap)
    return t[1:][ok], d[ok]


def to_1hz_instant(t, x):
    """Pick the sample nearest each whole second (instantaneous, like a 1 Hz strap row)."""
    t = np.asarray(t, float); x = np.asarray(x, float)
    o = np.argsort(t); t = t[o]; x = x[o]
    grid = np.arange(np.ceil(t[0]), np.floor(t[-1]) + 1)
    j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    j = np.where(np.abs(t[j - 1] - grid) < np.abs(t[j] - grid), j - 1, j)
    ok = np.abs(t[j] - grid) < 0.5
    return grid[ok], x[j][ok]
