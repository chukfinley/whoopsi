"""IDEA #25: Edge refinement (sharpest transition search).

Keep the BASELINE model (HistGBT) + BASELINE 19 features + BASELINE decoder to
get a COARSE sleep bout (onset epoch a, offset epoch b). Then REFINE each edge:
search +/- 20 min (10 epochs) around the coarse edge for the epoch boundary
with the SHARPEST physiological transition.

Transition signal per night = z-normalized(hr_z) + z-normalized(mov_mean),
both nan-aware, averaged. At a boundary position i (sleep starts at i):
  drop(i) = mean(sig[i-w:i]) - mean(sig[i:i+w])   (big drop = good onset)
At a boundary e (wake starts at e):
  rise(e) = mean(sig[e:e+w]) - mean(sig[e-w:e])    (big rise = good offset)

Onset -> position maximizing drop() in the search window.
Offset -> position maximizing rise() in the search window.

We compare refined edges vs the raw baseline decoder edges.
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L

SEARCH = 10   # +/- epochs (~20 min) around each coarse edge
W = 3         # transition window (epochs each side, ~6 min)


def coarse_bout_idx(night, idxs, prob, thr, bridge, min_run):
    """Same logic as L.extract_window but return (a, b) EPOCH INDICES."""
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
    best, best_score = None, -1.0
    for (a, b) in runs:
        length = b - a
        if length < min_run:
            continue
        night_frac = 0.0
        for e in range(a, b):
            h = datetime.fromtimestamp(night["ep_ts"][e], L.TZ).hour
            if h >= 22 or h < 10:
                night_frac += 1
        night_frac /= max(length, 1)
        score = length * (0.5 + night_frac)
        if score > best_score:
            best_score, best = score, (a, b)
    return best  # (a, b) or None ; a=first sleep epoch, b=one past last


def night_sig(night):
    """Combined z-normalized transition signal over all epochs (nan where invalid)."""
    hz = L.epoch_series(night, "hr_z")
    mv = L.epoch_series(night, "mov_mean")

    def znorm(x):
        m = np.nanmean(x)
        s = np.nanstd(x)
        if not np.isfinite(s) or s < 1e-9:
            return x - m
        return (x - m) / s
    return np.nanmean(np.vstack([znorm(hz), znorm(mv)]), axis=0)


def _mean(sig, lo, hi):
    lo = max(lo, 0); hi = min(hi, len(sig))
    if hi <= lo:
        return np.nan
    seg = sig[lo:hi]
    if np.all(np.isnan(seg)):
        return np.nan
    return np.nanmean(seg)


def refine_onset(sig, a, n):
    """Search boundary i in [a-SEARCH, a+SEARCH] maximizing drop(i)."""
    best_i, best_v = a, -np.inf
    for i in range(max(a - SEARCH, W), min(a + SEARCH + 1, n - W)):
        pre = _mean(sig, i - W, i)
        post = _mean(sig, i, i + W)
        if np.isnan(pre) or np.isnan(post):
            continue
        v = pre - post
        if v > best_v:
            best_v, best_i = v, i
    return best_i


def refine_offset(sig, e, n):
    """Search boundary e in [e-SEARCH, e+SEARCH] maximizing rise(e) (wake starts at e)."""
    best_e, best_v = e, -np.inf
    for i in range(max(e - SEARCH, W), min(e + SEARCH + 1, n - W)):
        pre = _mean(sig, i - W, i)
        post = _mean(sig, i, i + W)
        if np.isnan(pre) or np.isnan(post):
            continue
        v = post - pre
        if v > best_v:
            best_v, best_e = v, i
    return best_e


def main():
    print("=== IDEA #25: Edge refinement (sharpest transition) ===", flush=True)
    cache = L.load_cache()
    dates = sorted(cache)

    mats = {}
    for d in dates:
        X, idxs, names = L.build_features_base(cache[d])
        y = L.labels_for(cache[d], idxs)
        mats[d] = (X, idxs, y)

    oof = {}
    cache_npz = Path(__file__).resolve().parent.parent / "oof_probs.npz"
    if cache_npz.exists():
        print(f"Loading cached baseline OOF probs from {cache_npz.name}...", flush=True)
        d_npz = np.load(cache_npz, allow_pickle=True)
        have = set(d_npz.files)
        if all(d in have for d in dates):
            for d in dates:
                prob = np.asarray(d_npz[d], dtype=float)
                assert len(prob) == len(mats[d][1]), (d, len(prob), len(mats[d][1]))
                oof[d] = prob
    if not oof:
        print(f"LONO fitting {len(dates)} nights (baseline HistGBT)...", flush=True)
        for td in dates:
            Xtr = np.vstack([mats[d][0] for d in dates if d != td])
            ytr = np.concatenate([mats[d][2] for d in dates if d != td])
            clf = L.default_model()
            clf.fit(Xtr, ytr)
            prob = clf.predict_proba(mats[td][0])[:, 1]
            oof[td] = prob

    # baseline decoder params (sweep to find best raw, then apply refinement on same)
    thr_grid = [0.35, 0.4, 0.45, 0.5]
    bridge_grid = [15, 20, 30]
    mr_grid = [30, 45, 60]

    sigs = {d: night_sig(cache[d]) for d in dates}

    def score(thr, bridge, mr, tol, refine):
        ok = det = 0
        on_e, off_e = [], []
        for d in dates:
            n = cache[d]
            nep = len(n["feats"])
            bout = coarse_bout_idx(n, mats[d][1], oof[d], thr, bridge, mr)
            if bout is None:
                continue
            a, b = bout
            e_last = b - 1
            if refine:
                sig = sigs[d]
                a = refine_onset(sig, a, nep)
                e_last = refine_offset(sig, e_last, nep)
                if e_last <= a:
                    e_last = b - 1  # guard against crossover
            det += 1
            on_ts = n["ep_ts"][a]
            off_ts = n["ep_ts"][e_last]
            gt = n["gt"]
            oe = abs(on_ts - gt[0]) / 60.0
            fe = abs(off_ts - gt[1]) / 60.0
            on_e.append(oe); off_e.append(fe)
            if oe <= tol and fe <= tol:
                ok += 1
        return ok, det, on_e, off_e

    def best_over_grid(refine, tol=30):
        best = None
        for thr in thr_grid:
            for bridge in bridge_grid:
                for mr in mr_grid:
                    ok, det, on_e, off_e = score(thr, bridge, mr, tol, refine)
                    if best is None or ok > best["c30"]:
                        ok60, _, _, _ = score(thr, bridge, mr, 60, refine)
                        best = {"thr": thr, "bridge": bridge, "mr": mr,
                                "c30": ok, "c60": ok60, "det": det,
                                "on": float(np.median(on_e)) if on_e else None,
                                "off": float(np.median(off_e)) if off_e else None}
        return best

    raw = best_over_grid(refine=False)
    ref = best_over_grid(refine=True)

    n = len(dates)
    print(flush=True)
    print("BASELINE (reported): correct@30=46/77 (60%) @60=59/77 (77%) onErr=12 wakeErr=12", flush=True)
    print(f"RAW decoder (my grid): @30={raw['c30']}/{n} ({100*raw['c30']/n:.0f}%) "
          f"@60={raw['c60']}/{n} ({100*raw['c60']/n:.0f}%) "
          f"onErr={raw['on']:.0f} wakeErr={raw['off']:.0f} "
          f"| thr={raw['thr']} bridge={raw['bridge']} min_run={raw['mr']}", flush=True)
    print(f"IDEA #25 refined     : @30={ref['c30']}/{n} ({100*ref['c30']/n:.0f}%) "
          f"@60={ref['c60']}/{n} ({100*ref['c60']/n:.0f}%) "
          f"onErr={ref['on']:.0f} wakeErr={ref['off']:.0f} "
          f"| thr={ref['thr']} bridge={ref['bridge']} min_run={ref['mr']} feats=19", flush=True)
    beat = (ref['c30'] > 46) or (ref['c30'] == 46 and ref['c60'] > 59)
    print(f"BEATS BASELINE: {beat}", flush=True)
    return ref, raw, n


if __name__ == "__main__":
    main()
