"""Shared compact format for every source.

One .npz per recording (night):
  dataset, subject        str
  lab_t, lab              epoch start (s, recording clock) and stage 0..3, 30 s epochs
                          (0 awake, 1 light = N1+N2, 2 deep = N3, 3 REM; -1 = unscored)
  ibi_t, ibi              beat time (s) and inter-beat interval (ms)   [optional, may be empty]
  hr_t, hr                heart-rate sample time (s) and bpm           [optional]
  mag_t, mag              1 Hz acceleration magnitude (g), one instantaneous sample per second
                          (matches the WHOOP 1 Hz rows)                  [optional]
The featurizer only reads this format, so a new dataset needs only a converter.
"""
import numpy as np

EPOCH = 30
STAGES = ['awake', 'light', 'deep', 'rem']


def save(path, dataset, subject, lab_t, lab, ibi_t=None, ibi=None, hr_t=None, hr=None, mag_t=None, mag=None):
    e = np.zeros(0, dtype=np.float64)
    np.savez_compressed(
        path, dataset=dataset, subject=str(subject),
        lab_t=np.asarray(lab_t, np.float64), lab=np.asarray(lab, np.int8),
        ibi_t=e if ibi_t is None else np.asarray(ibi_t, np.float64),
        ibi=e if ibi is None else np.asarray(ibi, np.float32),
        hr_t=e if hr_t is None else np.asarray(hr_t, np.float64),
        hr=e if hr is None else np.asarray(hr, np.float32),
        mag_t=e if mag_t is None else np.asarray(mag_t, np.float64),
        mag=e if mag is None else np.asarray(mag, np.float32))


def to_1hz_instant(t, x):
    """Pick the sample nearest each whole second (instantaneous, like a 1 Hz strap row)."""
    t = np.asarray(t, float); x = np.asarray(x, float)
    o = np.argsort(t); t = t[o]; x = x[o]
    grid = np.arange(np.ceil(t[0]), np.floor(t[-1]) + 1)
    j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    j = np.where(np.abs(t[j - 1] - grid) < np.abs(t[j] - grid), j - 1, j)
    ok = np.abs(t[j] - grid) < 0.5
    return grid[ok], x[j][ok]
