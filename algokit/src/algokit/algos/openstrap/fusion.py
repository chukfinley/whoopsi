"""Sleep/wake by fusing actigraphy with a heart-rate dip.

This is the part of OpenStrap that actually works on this band. Cole-Kripke
alone is unreliable here because the accelerometer is noisy, so heart rate
overrides it in both directions:

    asleep = cole_kripke(activity) < 1
    if HR < 0.95 * RHR:  asleep = True      # the dip is decisive
    if HR > 1.15 * RHR:  asleep = False     # so is being clearly elevated

The weights below are OpenStrap's own rescaled Cole-Kripke window, not the 1992
constants — upstream refit them for minute-averaged band data.
"""
from __future__ import annotations

from .epochs import Minute

CK_W = [1.06, 0.54, 0.58, 0.76, 2.3, 0.74, 0.67]   # offsets -4 .. +2
CK_SCALE = 0.001
CK_THRESHOLD = 1.0

HR_ASLEEP_MULT = 0.95
HR_AWAKE_MULT = 1.15

MAX_GAP_MIN = 20
MAX_SLEEP_MIN = 14 * 60


def asleep_mask(minutes: list[Minute], rhr: float) -> list[bool]:
    n = len(minutes)
    out = [False] * n
    for i, m in enumerate(minutes):
        if not m.wrist_on:
            out[i] = False
            continue
        score = 0.0
        for k, w in enumerate(CK_W):
            j = i + (k - 4)
            if 0 <= j < n:
                score += w * minutes[j].activity
        score *= CK_SCALE
        a = score < CK_THRESHOLD
        if m.hr_avg > 0:
            if m.hr_avg < HR_ASLEEP_MULT * rhr:
                a = True
            elif m.hr_avg > HR_AWAKE_MULT * rhr:
                a = False
        out[i] = a
    return out


def longest_segment(asleep: list[bool], max_gap: int = MAX_GAP_MIN) -> tuple[int, int, int]:
    """Longest consolidated period: grows over asleep epochs and short interior
    awake gaps; a longer awake run ends it. Returns (start, end, asleep_count)."""
    n = len(asleep)
    best = (-1, -1, 0)
    first = last = -1
    count = 0
    gap = 0
    for i in range(n):
        if asleep[i]:
            if first < 0:
                first = i
            last = i
            count += 1
            gap = 0
        elif first >= 0:
            gap += 1
            if gap > max_gap:
                if count > best[2]:
                    best = (first, last, count)
                first = last = -1
                count = gap = 0
    if first >= 0 and count > best[2]:
        best = (first, last, count)
    return best


def main_sleep_period(asleep: list[bool], max_gap: int = MAX_GAP_MIN,
                      max_len: int = MAX_SLEEP_MIN) -> tuple[int, int] | None:
    """Longest period, with a plausibility guard: a period longer than 14 h is
    almost always two nights glued together by a quiet afternoon, so retry with
    progressively tighter gap tolerance."""
    start, end, count = longest_segment(asleep, max_gap)
    if start < 0 or count == 0:
        return None
    if end - start + 1 > max_len:
        for tighter in (10, 5, 2):
            s, e, _ = longest_segment(asleep, tighter)
            if s >= 0:
                start, end = s, e
                if e - s + 1 <= max_len:
                    break
        if end - start + 1 > max_len:
            end = start + max_len - 1
    return start, end
