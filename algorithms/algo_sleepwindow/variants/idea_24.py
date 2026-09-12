"""IDEA #24: Otsu per-night threshold.

Keep the BASELINE model (HistGBT) + BASELINE 19 features. Only the DECODER
changes. Instead of ONE global probability threshold for every night, compute a
per-night threshold from that single night's probability distribution using
Otsu's method (the classic image-binarization valley-finder: pick the threshold
that maximizes between-class variance of the two resulting groups). The idea:
some nights the model is confident (probs bimodal near 0/1), others it's timid
(probs squashed toward 0.5) -> a fixed global thr clips onset/offset wrong. The
Otsu valley adapts to each night's own bimodal split.

Then the same main-bout extraction (gap-bridge + night-fraction scoring) as the
baseline decoder runs on the per-night-thresholded timeline.

We LONO-fit the baseline model ONCE, cache OOF probs, then per night derive the
Otsu threshold and sweep only (bridge, min_run) globally. A small clamp keeps the
Otsu thr inside [thr_lo, thr_hi] to avoid degenerate splits on flat nights; the
clamp bounds are swept too.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L


def otsu_threshold(vals, nbins=64):
    """Classic Otsu threshold over a 1D array of probabilities in [0,1]."""
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 4:
        return 0.5
    hist, edges = np.histogram(vals, bins=nbins, range=(0.0, 1.0))
    hist = hist.astype(float)
    total = hist.sum()
    if total <= 0:
        return 0.5
    centers = (edges[:-1] + edges[1:]) / 2.0
    w = np.cumsum(hist)                      # weight of class below thr
    wb = total - w                           # weight of class above thr
    cum_mean = np.cumsum(hist * centers)
    total_mean = cum_mean[-1]
    mu_below = np.where(w > 0, cum_mean / np.maximum(w, 1e-9), 0.0)
    mu_above = np.where(wb > 0, (total_mean - cum_mean) / np.maximum(wb, 1e-9), 0.0)
    # between-class variance for each candidate split point
    sigma_b = w * wb * (mu_below - mu_above) ** 2
    # ignore trivial all-in-one-class splits
    valid = (w > 0) & (wb > 0)
    if not valid.any():
        return 0.5
    sigma_b[~valid] = -1.0
    k = int(np.argmax(sigma_b))
    return float(centers[k])


def main():
    print("=== IDEA #24: Otsu per-night threshold ===", flush=True)
    cache = L.load_cache()
    dates = sorted(cache)

    # OOF probs: reuse cached baseline LONO probs if present (they align with
    # the valid-epoch idxs, same 19-feature HistGBT baseline). Fall back to a
    # fresh LONO fit only if the cache is missing.
    cache_npz = Path(__file__).resolve().parent.parent / "oof_probs.npz"
    idx_map = {}
    for d in dates:
        _, idxs, _ = L.build_features_base(cache[d])
        idx_map[d] = idxs

    oof = {}
    if cache_npz.exists():
        print(f"Using cached OOF probs from {cache_npz.name}", flush=True)
        npz = np.load(cache_npz, allow_pickle=True)
        assert sorted(npz.files) == sorted(dates), "cached OOF dates mismatch"
        for d in dates:
            prob = np.asarray(npz[d], dtype=float)
            assert len(prob) == len(idx_map[d]), f"len mismatch {d}"
            oof[d] = {"idxs": idx_map[d], "prob": prob}
    else:
        print(f"LONO fitting {len(dates)} nights (baseline HistGBT)...", flush=True)
        mats = {}
        for d in dates:
            X, idxs, names = L.build_features_base(cache[d])
            y = L.labels_for(cache[d], idxs)
            mats[d] = (X, idxs, y)
        for td in dates:
            Xtr = np.vstack([mats[d][0] for d in dates if d != td])
            ytr = np.concatenate([mats[d][2] for d in dates if d != td])
            clf = L.default_model()
            clf.fit(Xtr, ytr)
            prob = clf.predict_proba(mats[td][0])[:, 1]
            oof[td] = {"idxs": mats[td][1], "prob": prob}

    # precompute raw Otsu threshold per night
    raw_otsu = {d: otsu_threshold(oof[d]["prob"]) for d in dates}
    ov = np.array(list(raw_otsu.values()))
    print(f"Otsu thr distribution: min={ov.min():.2f} med={np.median(ov):.2f} "
          f"max={ov.max():.2f} mean={ov.mean():.2f}", flush=True)

    def score(lo, hi, bridge, min_run, tol):
        ok = det = 0
        on_e, off_e, dur_e = [], [], []
        for d in dates:
            n = cache[d]
            thr = float(np.clip(raw_otsu[d], lo, hi))
            win = L.extract_window(n, oof[d]["idxs"], oof[d]["prob"],
                                   thr=thr, bridge=bridge, min_run=min_run)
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

    lo_grid = [0.2, 0.25, 0.3, 0.35, 0.4]
    hi_grid = [0.5, 0.55, 0.6, 0.65, 0.7, 1.0]
    bridge_grid = [10, 15, 20, 30]
    mr_grid = [30, 45, 60]

    best = None
    for lo in lo_grid:
        for hi in hi_grid:
            if hi <= lo:
                continue
            for br in bridge_grid:
                for mr in mr_grid:
                    ok, det, on_e, off_e, dur_e = score(lo, hi, br, mr, 30)
                    if best is None or ok > best["c30"]:
                        ok60, _, _, _, _ = score(lo, hi, br, mr, 60)
                        best = {
                            "lo": lo, "hi": hi, "br": br, "mr": mr,
                            "c30": ok, "c60": ok60, "det": det,
                            "on": float(np.median(on_e)) if on_e else None,
                            "off": float(np.median(off_e)) if off_e else None,
                            "dur": float(np.median(dur_e)) if dur_e else None,
                        }

    n = len(dates)
    print(flush=True)
    print("BASELINE : correct@30=46/77 (60%) @60=59/77 (77%) onErr=12 wakeErr=12",
          flush=True)
    print(f"IDEA #24 : correct@30={best['c30']}/{n} ({100*best['c30']/n:.0f}%) "
          f"@60={best['c60']}/{n} ({100*best['c60']/n:.0f}%) "
          f"onErr={best['on']:.0f} wakeErr={best['off']:.0f} "
          f"durErr={best['dur']:.0f} "
          f"| clamp=[{best['lo']},{best['hi']}] bridge={best['br']} "
          f"min_run={best['mr']} feats=19", flush=True)
    beat = (best['c30'] > 46) or (best['c30'] == 46 and best['c60'] > 59)
    print(f"BEATS BASELINE: {beat}", flush=True)
    return best, n


if __name__ == "__main__":
    main()
