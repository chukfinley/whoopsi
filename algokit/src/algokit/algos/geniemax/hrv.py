"""Heart-rate variability. GenieMax docs/HOW-IT-WORKS.md section 1.

    RMSSD = sqrt( 1/(N-1) * sum (RR_{i+1} - RR_i)^2 )
    SDNN  = sqrt( 1/N     * sum (RR_i - mean(RR))^2 )
    SD1   = RMSSD / sqrt(2)
    SD2   = sqrt( 2*SDNN^2 - SD1^2 )
    balance = SD1 / SD2
    Baevsky SI = AMo / (2 * VR * Mo)     Mo,VR in seconds, AMo in percent
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Physiologically plausible beat-to-beat window. Anything outside is an
# artefact of the optical sensor, not a heartbeat.
RR_MIN_MS, RR_MAX_MS = 300.0, 2000.0
# Successive-difference filter: a real RR series does not jump 30% beat to beat.
MAX_REL_JUMP = 0.30


def clean_rr(rr_ms: np.ndarray, max_rel_jump: float = MAX_REL_JUMP) -> np.ndarray:
    """Range filter + successive-difference filter. Returns the kept beats."""
    rr = np.asarray(rr_ms, dtype=float)
    rr = rr[(rr >= RR_MIN_MS) & (rr <= RR_MAX_MS)]
    if len(rr) < 3:
        return rr
    keep = [rr[0]]
    for x in rr[1:]:
        if abs(x - keep[-1]) / keep[-1] <= max_rel_jump:
            keep.append(x)
    return np.array(keep)


@dataclass
class HrvResult:
    rmssd: float
    sdnn: float
    sd1: float
    sd2: float
    balance: float
    stress_index: float
    n_beats: int


def rmssd(rr: np.ndarray) -> float:
    rr = np.asarray(rr, dtype=float)
    if len(rr) < 2:
        return float("nan")
    d = np.diff(rr)
    return float(math.sqrt(np.sum(d * d) / (len(rr) - 1)))


def sdnn(rr: np.ndarray) -> float:
    rr = np.asarray(rr, dtype=float)
    if len(rr) < 2:
        return float("nan")
    m = rr.mean()
    return float(math.sqrt(np.sum((rr - m) ** 2) / len(rr)))


def baevsky_stress_index(rr: np.ndarray, bin_ms: float = 50.0) -> float:
    """Mo = modal RR (s), AMo = % of beats in the modal bin, VR = range (s)."""
    rr = np.asarray(rr, dtype=float)
    if len(rr) < 5:
        return float("nan")
    bins = np.floor(rr / bin_ms).astype(int)
    vals, counts = np.unique(bins, return_counts=True)
    j = int(np.argmax(counts))
    mo_s = (vals[j] * bin_ms + bin_ms / 2.0) / 1000.0
    amo_pct = 100.0 * counts[j] / len(rr)
    vr_s = (rr.max() - rr.min()) / 1000.0
    if mo_s <= 0 or vr_s <= 0:
        return float("nan")
    return float(amo_pct / (2.0 * vr_s * mo_s))


def analyse(rr_ms: np.ndarray) -> HrvResult:
    rr = clean_rr(rr_ms)
    if len(rr) < 5:
        nan = float("nan")
        return HrvResult(nan, nan, nan, nan, nan, nan, len(rr))
    r, s = rmssd(rr), sdnn(rr)
    sd1 = r / math.sqrt(2.0)
    # 2*SDNN^2 - SD1^2 can go slightly negative on tiny/degenerate samples.
    sd2_sq = 2.0 * s * s - sd1 * sd1
    sd2 = math.sqrt(sd2_sq) if sd2_sq > 0 else float("nan")
    balance = sd1 / sd2 if sd2 and math.isfinite(sd2) and sd2 > 0 else float("nan")
    return HrvResult(r, s, sd1, sd2, balance, baevsky_stress_index(rr), len(rr))
