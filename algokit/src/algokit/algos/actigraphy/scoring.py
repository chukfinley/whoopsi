"""The published sleep/wake scoring algorithms, verbatim.

Cole-Kripke (1992), Sleep 15(5):461-9 — 1-minute epochs:

    D = 0.00001 * (404*A-4 + 598*A-3 + 326*A-2 + 441*A-1
                   + 1408*A0 + 508*A+1 + 350*A+2)
    sleep if D < 1

Sadeh (1994), Sleep 17(3):201-7 — 1-minute epochs:

    PS = 7.601 - 0.065*MEAN5 - 1.08*NAT - 0.056*SD6 - 0.703*LOG_ACT
    MEAN5   = mean activity over the 11-epoch window centred on now
    NAT     = count of epochs in that window with 50 <= activity <= 100
    SD6     = stddev of the 6 epochs ending at now
    LOG_ACT = ln(activity_now + 1)
    sleep if PS >= 0

Webster rescoring rules (1982) — applied after either scorer above.
"""
from __future__ import annotations

import numpy as np

COLE_KRIPKE_WEIGHTS = np.array([404.0, 598.0, 326.0, 441.0, 1408.0, 508.0, 350.0])
COLE_KRIPKE_P = 0.00001
COLE_KRIPKE_OFFSETS = np.array([-4, -3, -2, -1, 0, 1, 2])


def cole_kripke(counts: np.ndarray, threshold: float = 1.0) -> np.ndarray:
    """True = asleep."""
    a = np.asarray(counts, dtype=float)
    n = len(a)
    d = np.zeros(n)
    for w, off in zip(COLE_KRIPKE_WEIGHTS, COLE_KRIPKE_OFFSETS):
        shifted = np.zeros(n)
        if off < 0:
            shifted[-off:] = a[:n + off]
        elif off > 0:
            shifted[:n - off] = a[off:]
        else:
            shifted = a
        d += w * shifted
    return (COLE_KRIPKE_P * d) < threshold


def sadeh(counts: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """True = asleep."""
    a = np.asarray(counts, dtype=float)
    n = len(a)
    ps = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - 5), min(n, i + 6)
        win = a[lo:hi]
        mean5 = float(np.mean(win))
        nat = float(np.sum((win >= 50) & (win <= 100)))
        last6 = a[max(0, i - 5):i + 1]
        sd6 = float(np.std(last6))
        log_act = float(np.log(a[i] + 1.0))
        ps[i] = 7.601 - 0.065 * mean5 - 1.08 * nat - 0.056 * sd6 - 0.703 * log_act
    return ps >= threshold


# Webster rescoring: (minutes of preceding wake, minutes of sleep to flip back)
WEBSTER_RULES = ((4, 1), (10, 3), (15, 4))
# (max sleep-bout length, required surrounding wake on both sides)
WEBSTER_BOUTS = ((6, 10), (10, 20))


def webster_rescore(asleep: np.ndarray) -> np.ndarray:
    """Actigraphy over-calls sleep at the edges. Webster's rules claw that
    back: sleep right after a long wake bout is not really sleep yet, and a
    short sleep island inside a wake sea is not sleep at all."""
    s = np.asarray(asleep, dtype=bool).copy()
    n = len(s)

    for wake_len, flip in WEBSTER_RULES:
        run = 0
        i = 0
        while i < n:
            if not s[i]:
                run += 1
                i += 1
                continue
            if run >= wake_len:
                for k in range(i, min(i + flip, n)):
                    s[k] = False
            run = 0
            # skip to the end of this sleep bout
            while i < n and s[i]:
                i += 1

    for max_bout, need_wake in WEBSTER_BOUTS:
        i = 0
        while i < n:
            if not s[i]:
                i += 1
                continue
            j = i
            while j < n and s[j]:
                j += 1
            bout = j - i
            if bout <= max_bout:
                before = 0
                k = i - 1
                while k >= 0 and not s[k]:
                    before += 1
                    k -= 1
                after = 0
                k = j
                while k < n and not s[k]:
                    after += 1
                    k += 1
                if before >= need_wake and after >= need_wake:
                    s[i:j] = False
            i = j
    return s
