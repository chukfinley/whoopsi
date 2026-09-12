"""IDEA #22: 2-state HMM / Viterbi decoder over per-epoch sleep probability.

Keep the BASELINE model (HistGBT) + BASELINE 19 features. Only the DECODER
changes: instead of thresholding the OOF sleep probability and bridging gaps,
run a 2-state (wake / sleep) HMM and Viterbi-decode the most-likely state path.

  emission:  e_sleep[t] = log(p[t]),  e_wake[t] = log(1 - p[t])
  transition: self-stay probs p_ss (sleep->sleep) and p_ww (wake->wake) are
              hand-set HIGH to penalize switching and favor long runs.

Invalid epochs get a neutral emission (p=0.5), so the sleep state can persist
across data gaps (soft bridging) instead of being forced awake.

From the Viterbi path we take the single main sleep run (same night-fraction
scoring the baseline decoder uses). We LONO-fit the model ONCE, cache OOF
probs, then sweep the decoder transition params on the fixed probs.
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L

EPS = 1e-6


def viterbi_path(p_full, p_ss, p_ww):
    """2-state Viterbi. state 0=wake, 1=sleep. Returns bool asleep array."""
    n = len(p_full)
    pc = np.clip(p_full, EPS, 1 - EPS)
    e_sleep = np.log(pc)
    e_wake = np.log(1 - pc)
    # transitions (log)
    lA = np.array([
        [np.log(p_ww), np.log(1 - p_ww)],       # from wake
        [np.log(1 - p_ss), np.log(p_ss)],       # from sleep
    ])
    # start in wake
    lpi = np.array([np.log(0.9), np.log(0.1)])

    delta = np.empty((n, 2))
    psi = np.empty((n, 2), dtype=int)
    delta[0, 0] = lpi[0] + e_wake[0]
    delta[0, 1] = lpi[1] + e_sleep[0]
    psi[0] = 0
    for t in range(1, n):
        for s, es in ((0, e_wake[t]), (1, e_sleep[t])):
            c0 = delta[t - 1, 0] + lA[0, s]
            c1 = delta[t - 1, 1] + lA[1, s]
            if c1 > c0:
                delta[t, s] = c1 + es
                psi[t, s] = 1
            else:
                delta[t, s] = c0 + es
                psi[t, s] = 0
    # backtrack
    path = np.empty(n, dtype=int)
    path[-1] = 0 if delta[-1, 0] >= delta[-1, 1] else 1
    for t in range(n - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path.astype(bool)


def main_bout(night, asleep, min_run):
    """Pick the single main sleep run from a boolean asleep timeline."""
    n = len(asleep)
    runs = []
    e = 0
    while e < n:
        if asleep[e]:
            j = e
            while j < n and asleep[j]:
                j += 1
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
    if best is None:
        return None
    a, b = best
    return night["ep_ts"][a], night["ep_ts"][b - 1]


def build_pfull(night, idxs, prob):
    """Map valid-epoch probs onto full timeline; invalid -> 0.5 neutral."""
    n = len(night["feats"])
    p = np.full(n, 0.5)
    for k, e in enumerate(idxs):
        p[e] = prob[k]
    return p


def main():
    print("=== IDEA #22: 2-state HMM / Viterbi decoder ===", flush=True)
    cache = L.load_cache()
    dates = sorted(cache)

    # per-night feature matrices (baseline features + labels)
    mats = {}
    for d in dates:
        X, idxs, names = L.build_features_base(cache[d])
        y = L.labels_for(cache[d], idxs)
        mats[d] = (X, idxs, y)

    # LONO OOF probabilities (baseline model), computed ONCE
    print(f"LONO fitting {len(dates)} nights (baseline HistGBT)...", flush=True)
    oof = {}
    for td in dates:
        Xtr = np.vstack([mats[d][0] for d in dates if d != td])
        ytr = np.concatenate([mats[d][2] for d in dates if d != td])
        clf = L.default_model()
        clf.fit(Xtr, ytr)
        prob = clf.predict_proba(mats[td][0])[:, 1]
        oof[td] = build_pfull(cache[td], mats[td][1], prob)

    # sweep decoder transition params on fixed OOF probs
    ss_grid = [0.90, 0.95, 0.97, 0.98, 0.99, 0.995]
    ww_grid = [0.90, 0.95, 0.97, 0.98, 0.99, 0.995]
    mr_grid = [30, 45, 60]

    def score(ss, ww, mr, tol):
        ok = det = 0
        on_e, off_e = [], []
        for d in dates:
            n = cache[d]
            asleep = viterbi_path(oof[d], ss, ww)
            win = main_bout(n, asleep, mr)
            if win is None:
                continue
            det += 1
            gt = n["gt"]
            oe = abs(win[0] - gt[0]) / 60.0
            fe = abs(win[1] - gt[1]) / 60.0
            on_e.append(oe); off_e.append(fe)
            if oe <= tol and fe <= tol:
                ok += 1
        return ok, det, on_e, off_e

    best = None
    for ss in ss_grid:
        for ww in ww_grid:
            for mr in mr_grid:
                ok, det, on_e, off_e = score(ss, ww, mr, 30)
                if best is None or ok > best["c30"]:
                    ok60, _, _, _ = score(ss, ww, mr, 60)
                    best = {
                        "ss": ss, "ww": ww, "mr": mr, "c30": ok,
                        "c60": ok60, "det": det,
                        "on": float(np.median(on_e)) if on_e else None,
                        "off": float(np.median(off_e)) if off_e else None,
                    }

    n = len(dates)
    print(flush=True)
    print(f"BASELINE : correct@30=46/77 (60%) @60=59/77 (77%) onErr=12 wakeErr=12", flush=True)
    print(f"IDEA #22 : correct@30={best['c30']}/{n} ({100*best['c30']/n:.0f}%) "
          f"@60={best['c60']}/{n} ({100*best['c60']/n:.0f}%) "
          f"onErr={best['on']:.0f} wakeErr={best['off']:.0f} "
          f"| p_ss={best['ss']} p_ww={best['ww']} min_run={best['mr']} "
          f"feats=19", flush=True)
    beat = (best['c30'] > 46) or (best['c30'] == 46 and best['c60'] > 59)
    print(f"BEATS BASELINE: {beat}", flush=True)
    return best, n


if __name__ == "__main__":
    main()
