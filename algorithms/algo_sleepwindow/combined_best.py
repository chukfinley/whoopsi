"""Stack the genuine winners from the 30-idea sweep:
  #5  respiration-stability features   (+8 nights @30 alone)
  #10 HR-percentile context features   (+2 @30, better edge errors)
  #27 circadian-constrained decoder    (+3 @30, orthogonal to features)

Base(19) + resp(4) + hrpct(5) = 28 features, HistGBT, LONO, circadian decoder.
Reports BOTH the swept-best operating point AND a fixed operating point
(thr=0.35 bridge=15 min_run=30) so the gain isn't pure sweep luck.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algo_sleepwindow import lib as L
from algo_sleepwindow.variants.idea_5 import build_features as feats_resp
from algo_sleepwindow.variants.idea_10 import build_features as feats_hrpct
from algo_sleepwindow.variants.idea_27 import circadian_window, _hours_array


def build_features(night):
    Xr, idxs, names_r = feats_resp(night)          # base19 + 4 resp
    Xh, idxs2, names_h = feats_hrpct(night)         # base19 + 5 hrpct
    # both start from base19 in the same idxs order; take base19 from Xr,
    # resp extras (last 4 of Xr), hrpct extras (last 5 of Xh)
    assert np.array_equal(idxs, idxs2)
    resp_extra = Xr[:, len(names_r) - 4:]
    hrpct_extra = Xh[:, len(names_h) - 5:]
    base = Xr[:, :19]
    X = np.hstack([base, resp_extra, hrpct_extra])
    names = names_r[:19] + names_r[-4:] + names_h[-5:]
    return X, idxs, names


def run():
    cache = L.load_cache()
    dates = sorted(cache)
    mats = {}
    for d in dates:
        X, idxs, names = build_features(cache[d])
        y = L.labels_for(cache[d], idxs)
        mats[d] = (X, idxs, y)
    print(f"features = {mats[dates[0]][0].shape[1]}  nights = {len(dates)}")

    oof = {}
    for td in dates:
        Xtr = np.vstack([mats[d][0] for d in dates if d != td])
        ytr = np.concatenate([mats[d][2] for d in dates if d != td])
        clf = L.default_model()
        clf.fit(Xtr, ytr)
        oof[td] = {"idxs": mats[td][1],
                   "prob": clf.predict_proba(mats[td][0])[:, 1]}
    hrs = {d: _hours_array(cache[d]) for d in dates}

    def score(thr, bridge, min_run, tol, decoder="circ"):
        ok = det = 0
        on_e, off_e, dur_e = [], [], []
        for d in dates:
            n = cache[d]
            if decoder == "circ":
                win = circadian_window(n, oof[d]["idxs"], oof[d]["prob"],
                                       thr, bridge, min_run, hrs[d])
            else:
                win = L.extract_window(n, oof[d]["idxs"], oof[d]["prob"],
                                       thr, bridge, min_run)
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

    n = len(dates)

    def report(tag, thr, bridge, min_run, decoder):
        o30, det, on_e, off_e, dur_e = score(thr, bridge, min_run, 30, decoder)
        o60, _, _, _, _ = score(thr, bridge, min_run, 60, decoder)
        print(f"{tag:26} thr={thr} b={bridge} mr={min_run} dec={decoder:4} "
              f"| @30={o30}/{n} ({100*o30/n:.0f}%) @60={o60}/{n} ({100*o60/n:.0f}%) "
              f"| onE={np.median(on_e):.1f} wkE={np.median(off_e):.1f} "
              f"durE={np.median(dur_e):.1f} det={det}")
        return o30, o60

    # fixed operating point (same as baseline sweep winner) — sweep-independent
    print("\n--- FIXED operating point (thr=0.35 b=15 mr=30) ---")
    report("fixed circ", 0.35, 15, 30, "circ")
    report("fixed plain", 0.35, 15, 30, "plain")

    # swept operating point
    print("\n--- SWEPT operating point ---")
    grid = [(t, b, m) for t in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)
            for b in (10, 15, 20, 30, 45) for m in (30, 45, 60, 90)]
    for dec in ("circ", "plain"):
        best = None
        for (t, b, m) in grid:
            o30, _, _, _, _ = score(t, b, m, 30, dec)
            if best is None or o30 > best[0]:
                best = (o30, t, b, m)
        report(f"swept {dec}", best[1], best[2], best[3], dec)


if __name__ == "__main__":
    run()
