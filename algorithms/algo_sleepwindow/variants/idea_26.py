"""IDEA #26: Gap-merge naps.

Whoop sometimes reports ONE long window that merges an evening nap + main sleep
(e.g. 18:17 -> 09:28). The baseline decoder picks a SINGLE best bout, so on those
nights it captures either the nap OR the main sleep and blows the onset (or wake)
by hours. This variant keeps the BASELINE model (HistGBT) + BASELINE 19 features
and only changes the DECODER: after finding the single best bout, it MERGES in any
OTHER substantial, nocturnal bout separated by a long awake gap, taking the
earliest onset and latest offset of the merged set.

Merge is fully unsupervised (no GT peeking):
  - start from the baseline "best" bout (length*(0.5+night_frac) score)
  - a candidate other bout is merged iff:
      * it is substantial            : length >= merge_min_run epochs
      * it is nocturnal              : its night_frac >= merge_night_frac
      * separated by a LONG awake gap: gap >= merge_min_gap epochs
      * total span stays plausible   : (max_end - min_start) <= max_span epochs
  - window = (min onset, max offset) across best + all merged candidates.

We reuse the cached baseline OOF probabilities (oof_probs.npz, produced by the
same LONO HistGBT baseline) so no refit is needed, then sweep decoder params.
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L

OOF = Path(__file__).resolve().parent.parent / "oof_probs.npz"


def noct_cumsum(night):
    """Cumulative count of nocturnal (22:00-10:00) epochs, for O(1) night_frac."""
    ts = night["ep_ts"]
    noct = np.zeros(len(ts), dtype=float)
    for e in range(len(ts)):
        h = datetime.fromtimestamp(ts[e], L.TZ).hour
        noct[e] = 1.0 if (h >= 22 or h < 10) else 0.0
    return np.concatenate([[0.0], np.cumsum(noct)])


def _night_frac(csum, a, b):
    """Fraction of epochs [a,b) nocturnal, via precomputed cumulative sum."""
    return (csum[b] - csum[a]) / max(b - a, 1)


def _runs(night, idxs, prob, thr, bridge):
    """Same bridged-run extraction as baseline extract_window."""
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
    return runs


def extract_window_merge(night, idxs, prob, csum, thr, bridge, min_run,
                         merge_min_run, merge_night_frac, merge_min_gap,
                         max_span):
    """Baseline best-bout selection + gap-merge of substantial nocturnal bouts."""
    runs = _runs(night, idxs, prob, thr, bridge)
    # keep bouts >= min_run and score them (baseline scoring)
    scored = []
    for (a, b) in runs:
        length = b - a
        if length < min_run:
            continue
        nf = _night_frac(csum, a, b)
        scored.append((a, b, length, nf, length * (0.5 + nf)))
    if not scored:
        return None
    scored.sort(key=lambda r: r[4], reverse=True)
    ba, bb, blen, bnf, _ = scored[0]

    # merge candidates: substantial + nocturnal + long awake gap + plausible span
    lo_start, hi_end = ba, bb
    for (a, b, length, nf, _) in scored[1:]:
        if length < merge_min_run:
            continue
        if nf < merge_night_frac:
            continue
        # gap between this bout and the current merged interval
        if b <= lo_start:
            gap = lo_start - b
        elif a >= hi_end:
            gap = a - hi_end
        else:
            gap = 0  # overlaps current interval -> not a "separate" bout
        if gap < merge_min_gap:
            continue
        new_start = min(lo_start, a)
        new_end = max(hi_end, b)
        if (new_end - new_start) > max_span:
            continue
        lo_start, hi_end = new_start, new_end

    return night["ep_ts"][lo_start], night["ep_ts"][hi_end - 1]


def score(cache, dates, oof, csums, params, tol):
    ok = det = 0
    on_e, off_e, dur_e = [], [], []
    for d in dates:
        n = cache[d]
        win = extract_window_merge(n, oof[d]["idxs"], oof[d]["prob"], csums[d],
                                   **params)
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


def main():
    print("=== IDEA #26: Gap-merge naps ===", flush=True)
    cache = L.load_cache()
    dates = sorted(cache)

    npz = np.load(OOF, allow_pickle=True)
    oof = {}
    csums = {}
    for d in dates:
        X, idxs, names = L.build_features_base(cache[d])
        oof[d] = {"idxs": idxs, "prob": npz[d]}
        csums[d] = noct_cumsum(cache[d])

    # sanity: reproduce the plain baseline decoder from the cached probs
    b_best = None
    base_grid = [(t, br, m) for t in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)
                 for br in (10, 15, 20, 30, 45) for m in (30, 45, 60, 90)]
    for t, br, m in base_grid:
        ok, det, on, off, dur = L._metrics(cache, dates, oof, t, br, m, 30)
        if b_best is None or ok > b_best[0]:
            ok60, *_ = L._metrics(cache, dates, oof, t, br, m, 60)
            b_best = (ok, ok60, t, br, m)
    print(f"baseline-decoder repro: c30={b_best[0]} c60={b_best[1]} "
          f"(thr={b_best[2]} bridge={b_best[3]} min_run={b_best[4]})", flush=True)

    # merge-decoder sweep (trimmed; baseline params fixed near their optima)
    thr_grid = [0.3, 0.35, 0.4]
    bridge_grid = [15, 30]
    min_run_grid = [30, 45]
    mmr_grid = [15, 20, 30]             # merge_min_run (epochs; 20=40min)
    mnf_grid = [0.6, 0.8]              # merge_night_frac
    mgap_grid = [15, 30]               # merge_min_gap (long awake gap)
    span_grid = [450]                  # max_span epochs (15h)

    best = None
    n = len(dates)
    for thr in thr_grid:
        for bridge in bridge_grid:
            for min_run in min_run_grid:
                for mmr in mmr_grid:
                    for mnf in mnf_grid:
                        for mgap in mgap_grid:
                            for span in span_grid:
                                p = dict(thr=thr, bridge=bridge, min_run=min_run,
                                         merge_min_run=mmr, merge_night_frac=mnf,
                                         merge_min_gap=mgap, max_span=span)
                                ok, det, on, off, dur = score(cache, dates, oof, csums, p, 30)
                                if best is None or ok > best["c30"]:
                                    ok60, *_ = score(cache, dates, oof, csums, p, 60)
                                    best = {
                                        "c30": ok, "c60": ok60, "det": det,
                                        "on": float(np.median(on)) if on else None,
                                        "off": float(np.median(off)) if off else None,
                                        "dur": float(np.median(dur)) if dur else None,
                                        "p": p,
                                    }

    print(flush=True)
    print("BASELINE : correct@30=46/77 (60%) @60=59/77 (77%) onErr=12 wakeErr=12",
          flush=True)
    p = best["p"]
    print(f"IDEA #26 : correct@30={best['c30']}/{n} ({100*best['c30']/n:.0f}%) "
          f"@60={best['c60']}/{n} ({100*best['c60']/n:.0f}%) "
          f"onErr={best['on']:.0f} wakeErr={best['off']:.0f} durErr={best['dur']:.0f}",
          flush=True)
    print(f"  best params: thr={p['thr']} bridge={p['bridge']} min_run={p['min_run']} "
          f"| merge_min_run={p['merge_min_run']} merge_night_frac={p['merge_night_frac']} "
          f"merge_min_gap={p['merge_min_gap']} max_span={p['max_span']} feats=19",
          flush=True)
    beat = (best["c30"] > 46) or (best["c30"] == 46 and best["c60"] > 59)
    print(f"BEATS BASELINE(46/59): {beat}", flush=True)
    return best, n


if __name__ == "__main__":
    main()
