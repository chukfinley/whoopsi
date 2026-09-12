"""IDEA #27: Circadian search.

Keep the baseline HistGBT model + base features. Replace ONLY the decoder:
constrain the main-bout search to a circadian window --
  * a candidate sleep bout may only START between 19:00 and 04:00,
  * and the chosen bout must lie within the 19:00 -> 13:00(next day) span,
  * among the surviving candidates, pick the LONGEST run.
This should drop spurious daytime false bouts. Custom LONO + decoder.
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from algo_sleepwindow import lib as L


def _hours_array(night):
    out = np.empty(len(night["ep_ts"]))
    for i, ts in enumerate(night["ep_ts"]):
        dt = datetime.fromtimestamp(ts, L.TZ)
        out[i] = dt.hour + dt.minute / 60.0
    return out


def circadian_window(night, idxs, prob, thr, bridge, min_run, hrs):
    """Build bridged runs, keep only circadian-legal ones, pick the longest.

    `hrs` is a precomputed array of local hour-of-day per epoch.
    """
    n = len(night["feats"])
    p = np.full(n, -1.0)
    for k, e in enumerate(idxs):
        p[e] = prob[k]
    asleep = p >= thr

    runs = []
    e = 0
    while e < n:
        if asleep[e]:
            j = e
            while j < n:
                if asleep[j]:
                    j += 1
                else:
                    k = j
                    while k < n and not asleep[k]:
                        k += 1
                    if k - j <= bridge and k < n:
                        j = k
                    else:
                        break
            runs.append((e, j))
            e = j
        else:
            e += 1

    def in_span(h):
        # 19:00 .. 13:00 next day: legal hours are >=19 or <13
        return (h >= 19.0) or (h < 13.0)

    best, best_len = None, -1
    for (a, b) in runs:
        length = b - a
        if length < min_run:
            continue
        oh = hrs[a]
        # onset must be 19:00-24:00 or 00:00-04:00
        if not (oh >= 19.0 or oh < 4.0):
            continue
        # the run must lie within the 19:00->13:00 span at both ends
        if not in_span(hrs[a]) or not in_span(hrs[b - 1]):
            continue
        if length > best_len:
            best_len, best = length, (a, b)

    # fallback: if circadian filter kills everything, use the baseline picker
    if best is None:
        return L.extract_window(night, idxs, prob, thr, bridge, min_run)

    a, b = best
    return night["ep_ts"][a], night["ep_ts"][b - 1]


def run():
    cache = L.load_cache()
    dates = sorted(cache)

    # per-night matrices (base features)
    mats = {}
    for d in dates:
        X, idxs, names = L.build_features_base(cache[d])
        y = L.labels_for(cache[d], idxs)
        mats[d] = (X, idxs, y)

    # LONO out-of-fold probabilities
    oof = {}
    for td in dates:
        Xtr = np.vstack([mats[d][0] for d in dates if d != td])
        ytr = np.concatenate([mats[d][2] for d in dates if d != td])
        clf = L.default_model()
        clf.fit(Xtr, ytr)
        prob = clf.predict_proba(mats[td][0])[:, 1]
        oof[td] = {"idxs": mats[td][1], "prob": prob}

    hrs = {d: _hours_array(cache[d]) for d in dates}

    def score(thr, bridge, min_run, tol):
        ok = det = 0
        on_e, off_e, dur_e = [], [], []
        for d in dates:
            n = cache[d]
            win = circadian_window(n, oof[d]["idxs"], oof[d]["prob"],
                                   thr, bridge, min_run, hrs[d])
            if win is None:
                continue
            det += 1
            gt = n["gt"]
            oe = abs(win[0] - gt[0]) / 60.0
            fe = abs(win[1] - gt[1]) / 60.0
            on_e.append(oe); off_e.append(fe)
            dur_e.append(abs((win[1] - win[0]) - (gt[1] - gt[0])) / 60.0)
            if oe <= tol and fe <= tol:
                ok += 1
        return ok, det, on_e, off_e, dur_e

    grid = [(t, b, m) for t in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)
            for b in (10, 15, 20, 30, 45) for m in (30, 45, 60, 90)]
    best = None
    for (t, b, m) in grid:
        ok30, det, on_e, off_e, dur_e = score(t, b, m, 30)
        if best is None or ok30 > best["c30"]:
            ok60, _, _, _, _ = score(t, b, m, 60)
            best = {"t": t, "b": b, "m": m, "c30": ok30, "c60": ok60,
                    "det": det,
                    "on": float(np.median(on_e)), "off": float(np.median(off_e)),
                    "dur": float(np.median(dur_e))}

    n = len(dates)
    print("=" * 70)
    print(f"IDEA #27 circadian search | n={n}")
    print(f"  best params: thr={best['t']} bridge={best['b']} min_run={best['m']}")
    print(f"  correct@30 = {best['c30']}/{n} ({100*best['c30']/n:.0f}%)")
    print(f"  correct@60 = {best['c60']}/{n} ({100*best['c60']/n:.0f}%)")
    print(f"  median onset err = {best['on']:.1f} min")
    print(f"  median wake  err = {best['off']:.1f} min")
    print(f"  median dur   err = {best['dur']:.1f} min")
    print(f"  detected = {best['det']}/{n}")
    print("=" * 70)
    return best


if __name__ == "__main__":
    run()
