"""Batched Viterbi across nights.

The per-night loop in `decode_all` runs the same 4-state recursion 78 times in
Python. The recursion is sequential in *time* and cannot be parallelised, but
the nights are independent, so they can all advance one time step together.

Padding every night to the longest length and carrying a mask turns 78 Python
loop iterations into one vectorised recursion over a (nights, 4) state array.
Same arithmetic, same result — `verify()` asserts that against the reference
implementation rather than trusting it.

This is deliberately numpy and not a GPU port: the workload is 78 x ~500 x 4,
which is far too small to pay for kernel launches, and the binding constraint
on this search is overfitting to a fixed 78-night out-of-fold set, not compute.
"""
from __future__ import annotations

import numpy as np

NEG = -1e30


def pack(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pad a list of (T_i, 4) emission arrays into (N, Tmax, 4) plus a mask."""
    n = len(seqs)
    tmax = max(len(s) for s in seqs)
    out = np.full((n, tmax, 4), NEG, dtype=np.float64)
    mask = np.zeros((n, tmax), dtype=bool)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
        mask[i, :len(s)] = True
    return out, mask


def viterbi_batch(log_em: np.ndarray, mask: np.ndarray,
                  log_trans: np.ndarray, log_init: np.ndarray) -> list[np.ndarray]:
    """Vectorised 4-state Viterbi over a padded batch of sequences."""
    n, tmax, s = log_em.shape
    delta = log_init[None, :] + log_em[:, 0, :]          # (n, 4)
    psi = np.zeros((n, tmax, s), dtype=np.int8)

    for t in range(1, tmax):
        # (n, prev, cur) = delta[n, prev] + trans[prev, cur]
        cand = delta[:, :, None] + log_trans[None, :, :]
        best_prev = np.argmax(cand, axis=1)               # (n, cur)
        best_val = np.take_along_axis(cand, best_prev[:, None, :], axis=1)[:, 0, :]
        nxt = best_val + log_em[:, t, :]
        live = mask[:, t]
        # past the end of a night, carry the state forward untouched
        delta = np.where(live[:, None], nxt, delta)
        psi[:, t, :] = np.where(live[:, None], best_prev, np.arange(s)[None, :])

    out = []
    lengths = mask.sum(axis=1)
    for i in range(n):
        ti = int(lengths[i])
        path = np.empty(ti, dtype=np.int64)
        path[-1] = int(np.argmax(delta[i]))
        for t in range(ti - 1, 0, -1):
            path[t - 1] = psi[i, t, path[t]]
        out.append(path)
    return out


def verify(reference, log_ems: list[np.ndarray], log_trans, log_init) -> bool:
    """Assert the batched path equals the reference implementation's, per night."""
    packed, mask = pack(log_ems)
    fast = viterbi_batch(packed, mask, log_trans, log_init)
    for i, em in enumerate(log_ems):
        ref = reference(em, log_trans, log_init)
        if not np.array_equal(np.asarray(ref), fast[i]):
            return False
    return True
