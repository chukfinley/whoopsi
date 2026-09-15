"""Workaround for a harness bug on the HSMM path (harness.py is read-only here).

`harness.decode_all` calls `decode_v3.fit_duration_logpmf(d.y, d.order, ...)`
and `decode_v3.fit_transition(d.y, d.order)`. Both expect `night_order` to be a
list of INDEX ARRAYS into y, but `Data.order` is a list of night IDs, so
`y[idx]` returns a scalar and `len()` raises TypeError.

Rather than edit harness.py, patch the two decode_v3 functions to accept night
IDs and convert them to boolean masks using the loaded Data.night_ids.
Import this module before calling research.evaluate with use_hsmm=True.
"""
from __future__ import annotations

import numpy as np

import harness
import research as R

_orig_dur = harness.H.fit_duration_logpmf
_orig_trans = harness.H.fit_transition


def _as_masks(night_order):
    if len(night_order) == 0:
        return night_order
    first = night_order[0]
    if isinstance(first, (int, np.integer)) or np.ndim(first) == 0:
        nid = R.data().night_ids
        return [nid == int(n) for n in night_order]
    return night_order


def _dur(y, night_order, Dmax, mode="nb", smooth=1.0):
    return _orig_dur(y, _as_masks(night_order), Dmax, mode=mode, smooth=smooth)


def _trans(y, night_order, eps=0.5):
    return _orig_trans(y, _as_masks(night_order), eps=eps)


def apply() -> None:
    harness.H.fit_duration_logpmf = _dur
    harness.H.fit_transition = _trans
