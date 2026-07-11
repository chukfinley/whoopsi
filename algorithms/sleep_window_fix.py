"""Prototype of the FIXED sleep-window detection, mirrored in Dart afterwards.

DIAGNOSIS (validate_sleep_window.py + diagnose_nights.py):
  Two independent failure modes in the legacy pipeline:
   A) `_mainBout` truncation — it re-derived onset/wake from the noisy heuristic
      stager's Awake labels and chopped a 10h sleep down to a 5h fragment
      whenever the stager over-emitted Awake mid-sleep. (e.g. 2026-01-30,
      2026-05-15 lost ~5h). This was the single biggest source of nonsense.
   B) Low-HR-only block boundaries bleed into calm PRE-BED / POST-WAKE wake
      (sitting still has the same low HR as sleep), so using the raw block edges
      makes onset too early / wake too late (e.g. 2026-04-03 onset -593).

FIX:
  1. Enumerate low-HR blocks exactly as legacy (p45+2, 30-min bridge) — accurate
     at finding the rough sleep REGION; pick by duration*circadian.
  2. WINDOW = that block. Then determine onset/wake by EDGE-TRIMMING the block
     using a combined "restless" signal (HR elevated vs the block's own resting
     HR, OR movement elevated). Trim only from the two ENDS; never fragment the
     interior. This removes calm-but-awake pre-bed/post-wake tails while keeping
     the whole sleep (incl. mid-sleep arousals) intact.
"""
import validate_sleep_window as V


def _restless(w, restHr, restMovM, restMovS):
    """A window looks awake/restless: HR clearly above block-resting OR motion
    clearly elevated."""
    hrElev = w.hrMean > 0 and w.hrMean > restHr + 5.0
    movElev = restMovS > 1e-9 and (w.movMean - restMovM) / restMovS > 1.2
    return hrElev or movElev


def _edge_trim(ws, s, e):
    block = ws[s:e + 1]
    hrs = [w.hrMean for w in block if w.hrMean > 0]
    if len(hrs) < 5:
        return s, e
    restHr = V.percentile(hrs, 25) or 0.0
    movs = [w.movMean for w in block]
    restMovM = V._mean(movs)
    restMovS = V._std(movs)
    lo, hi = s, e
    max_trim = int(len(block) * 0.25)
    cnt = 0
    while lo < hi and _restless(ws[lo], restHr, restMovM, restMovS) and cnt < max_trim:
        lo += 1
        cnt += 1
    cnt = 0
    while hi > lo and _restless(ws[hi], restHr, restMovM, restMovS) and cnt < max_trim:
        hi -= 1
        cnt += 1
    return lo, hi


def sleep_windows_new(ws):
    if len(ws) < 6:
        return ws
    hrs = [w.hrMean for w in ws if w.hrMean > 0]
    if len(hrs) < 6:
        return ws
    thr = (V.percentile(hrs, 45) or 0) + 2.0
    bridge = 30 * 60 * 1000
    min_block = 2 * 60 * 60 * 1000

    blocks = []
    curS = curE = lastCand = None
    for i, w in enumerate(ws):
        cand = w.hrMean > 0 and w.hrMean <= thr
        if cand:
            if curS is None:
                curS = i
            curE = i
            lastCand = i
        elif curS is not None and ws[i].start - ws[lastCand].end > bridge:
            blocks.append((curS, curE))
            curS = curE = None
    if curS is not None:
        blocks.append((curS, curE))

    bestS = bestE = -1
    bestScore = -1.0
    bestDurH = bestWeight = 0.0
    for (s, e) in blocks:
        durMs = ws[e].end - ws[s].start
        if durMs < min_block:
            continue
        durH = durMs / 3_600_000
        midMs = (ws[s].start + ws[e].end) // 2
        weight = V.circadian_weight(midMs)
        score = durH * weight
        if score > bestScore:
            bestScore, bestS, bestE, bestDurH, bestWeight = score, s, e, durH, weight

    accept = bestScore >= 2.2 or (bestDurH >= 6.0 and bestWeight >= 0.5)
    if bestS < 0 or not accept:
        return []

    # Return the raw block; onset/wake are refined by the large-bridge main bout
    # (boundary="bout_big") which trims leading/trailing Awake without ever
    # fragmenting the interior.
    return ws[bestS:bestE + 1]
