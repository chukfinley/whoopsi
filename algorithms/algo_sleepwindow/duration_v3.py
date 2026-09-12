"""Edge refinement for the sleep window — chase the DURATION error down.

Starts from the duration-tuned coarse bout (see duration_v2.py) and then moves each
edge to where a smoothed sleep probability actually crosses an edge threshold, within
a search radius. The coarse decoder has to be conservative to avoid merging the wrong
bouts; the edges can be treated separately and more loosely.

Uses the cached LONO probabilities (`oof_duration.npz`), so it is a pure decoder study
— no model is refit, nothing leaks.

    python3 algorithms/algo_sleepwindow/duration_v3.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from algo_sleepwindow import lib as L  # noqa: E402
from algo_sleepwindow.duration_v2 import coverage, oof_probs, window  # noqa: E402

COARSE = dict(thr=0.3, thr_lo=0.3, bridge=30, min_run=45)
COV_GATE = 0.7


def smooth(p: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return p
    ker = np.ones(k) / k
    return np.convolve(p, ker, mode="same")


def refine(night, idxs, prob, a_ts, b_ts, t_edge, radius_ep, sm):
    """Move both edges to the outermost epoch that still looks asleep."""
    n = len(night["feats"])
    p = np.full(n, 0.0)
    for k, e in enumerate(idxs):
        p[e] = prob[k]
    ps = smooth(p, sm)
    ts = night["ep_ts"]
    ia = int(np.argmin(np.abs(ts - a_ts)))
    ib = int(np.argmin(np.abs(ts - b_ts)))

    a = ia
    while a - 1 >= 0 and ia - (a - 1) <= radius_ep and ps[a - 1] >= t_edge:
        a -= 1
    while a < ib and ps[a] < t_edge:
        a += 1
    b = ib
    while b + 1 < n and (b + 1) - ib <= radius_ep and ps[b + 1] >= t_edge:
        b += 1
    while b > a and ps[b] < t_edge:
        b -= 1
    return ts[a], ts[b]


def main() -> None:
    cache = L.load_cache()
    dates = sorted(cache)
    oof = oof_probs(cache, dates)

    usable = [d for d in dates if coverage(cache[d], oof[d]["idxs"]) >= COV_GATE]
    print(f"nights {len(dates)}, usable after coverage gate {COV_GATE:.0%}: {len(usable)}\n")

    coarse = {}
    for d in usable:
        w = window(cache[d], oof[d]["idxs"], oof[d]["prob"], **COARSE)
        if w:
            coarse[d] = w
    print(f"coarse window found on {len(coarse)} nights")

    def score(fn):
        dur, on, off = [], [], []
        for d, w in coarse.items():
            gt = cache[d]["gt"]
            w2 = fn(d, w)
            dur.append(((w2[1] - w2[0]) - (gt[1] - gt[0])) / 60.0)
            on.append((w2[0] - gt[0]) / 60.0)
            off.append((w2[1] - gt[1]) / 60.0)
        return np.array(dur), np.array(on), np.array(off)

    def report(tag, dur, on, off):
        a = np.abs(dur)
        print(f"{tag:38} med {np.median(a):5.1f}  p90 {np.percentile(a, 90):6.1f}  "
              f"bias {dur.mean():+6.1f}  <=15min {100*(a<=15).mean():3.0f}%  "
              f"<=20min {100*(a<=20).mean():3.0f}%  <=30min {100*(a<=30).mean():3.0f}%"
              f"   | onset bias {on.mean():+5.1f}  wake bias {off.mean():+5.1f}")

    base = score(lambda d, w: w)
    report("coarse only", *base)

    best = None
    for t_edge in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5):
        for radius in (5, 10, 15, 20, 30, 45):        # epochs of 2 min
            for sm in (1, 3, 5, 7):
                r = score(lambda d, w, t=t_edge, rad=radius, s=sm:
                          refine(cache[d], oof[d]["idxs"], oof[d]["prob"], w[0], w[1], t, rad, s))
                a = np.abs(r[0])
                key = (float((a <= 20).mean()), -float(np.median(a)))
                if best is None or key > best[0]:
                    best = (key, (t_edge, radius, sm), r)
    (t_edge, radius, sm) = best[1]
    report(f"refined (t{t_edge} r{radius*2}min sm{sm})", *best[2])


if __name__ == "__main__":
    main()
