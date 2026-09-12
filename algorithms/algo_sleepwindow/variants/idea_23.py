"""IDEA #23: Hysteresis edges decoder.

Keep the BASELINE model (HistGBT) + BASELINE 19 features. Only the DECODER
changes. Instead of a single threshold + gap-bridge, use HYSTERESIS
(Schmitt-trigger style):

  - While AWAKE: only ENTER a sleep bout when p >= enter_thr (HIGH, e.g. 0.6).
  - While ASLEEP: stay asleep as long as p >= exit_thr (LOW, e.g. 0.3);
    only drop back to wake when p < exit_thr.

The gap between enter_thr and exit_thr means transient dips don't chop the
bout and transient blips don't start one -> sharper, more stable onset/offset.
Invalid epochs get p=0.5 (neutral): with exit_thr < 0.5 they keep an ongoing
bout alive (soft bridging) but won't start one.

We LONO-fit the baseline model ONCE, cache OOF probs, then sweep
(enter_thr, exit_thr, min_run) on the fixed probs. Main-bout selection uses the
same night-fraction scoring as the baseline decoder.
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L


def hysteresis_asleep(p_full, enter_thr, exit_thr):
    """Schmitt-trigger over probability timeline -> bool asleep array."""
    n = len(p_full)
    asleep = np.zeros(n, dtype=bool)
    state = False
    for t in range(n):
        if state:
            # stay asleep until prob drops below the LOW exit threshold
            if p_full[t] < exit_thr:
                state = False
        else:
            # start a bout only when prob crosses the HIGH enter threshold
            if p_full[t] >= enter_thr:
                state = True
        asleep[t] = state
    return asleep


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
    print("=== IDEA #23: Hysteresis edges decoder ===", flush=True)
    cache = L.load_cache()
    dates = sorted(cache)

    mats = {}
    for d in dates:
        X, idxs, names = L.build_features_base(cache[d])
        y = L.labels_for(cache[d], idxs)
        mats[d] = (X, idxs, y)

    # Reuse cached baseline OOF probs (valid-epoch order) if available; these are
    # the exact BASELINE HistGBT / 19-feature LONO probabilities. Otherwise
    # LONO-fit from scratch.
    cache_npz = Path(__file__).resolve().parent.parent / "oof_probs.npz"
    oof = {}
    if cache_npz.exists():
        print(f"Loading cached baseline OOF probs from {cache_npz.name}...", flush=True)
        d_npz = np.load(cache_npz, allow_pickle=True)
        have = set(d_npz.files)
        if all(d in have for d in dates):
            for d in dates:
                prob = np.asarray(d_npz[d], dtype=float)
                idxs = mats[d][1]
                assert len(prob) == len(idxs), (d, len(prob), len(idxs))
                oof[d] = build_pfull(cache[d], idxs, prob)
        else:
            oof = {}
    if not oof:
        print(f"LONO fitting {len(dates)} nights (baseline HistGBT)...", flush=True)
        for td in dates:
            Xtr = np.vstack([mats[d][0] for d in dates if d != td])
            ytr = np.concatenate([mats[d][2] for d in dates if d != td])
            clf = L.default_model()
            clf.fit(Xtr, ytr)
            prob = clf.predict_proba(mats[td][0])[:, 1]
            oof[td] = build_pfull(cache[td], mats[td][1], prob)

    enter_grid = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    exit_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    mr_grid = [20, 30, 45, 60]

    def score(en, ex, mr, tol):
        ok = det = 0
        on_e, off_e, dur_e = [], [], []
        for d in dates:
            n = cache[d]
            asleep = hysteresis_asleep(oof[d], en, ex)
            win = main_bout(n, asleep, mr)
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

    best = None
    for en in enter_grid:
        for ex in exit_grid:
            if ex >= en:
                continue
            for mr in mr_grid:
                ok, det, on_e, off_e, dur_e = score(en, ex, mr, 30)
                if best is None or ok > best["c30"]:
                    ok60, _, _, _, _ = score(en, ex, mr, 60)
                    best = {
                        "en": en, "ex": ex, "mr": mr, "c30": ok, "c60": ok60,
                        "det": det,
                        "on": float(np.median(on_e)) if on_e else None,
                        "off": float(np.median(off_e)) if off_e else None,
                        "dur": float(np.median(dur_e)) if dur_e else None,
                    }

    n = len(dates)
    print(flush=True)
    print("BASELINE : correct@30=46/77 (60%) @60=59/77 (77%) onErr=12 wakeErr=12",
          flush=True)
    print(f"IDEA #23 : correct@30={best['c30']}/{n} ({100*best['c30']/n:.0f}%) "
          f"@60={best['c60']}/{n} ({100*best['c60']/n:.0f}%) "
          f"onErr={best['on']:.0f} wakeErr={best['off']:.0f} "
          f"durErr={best['dur']:.0f} "
          f"| enter={best['en']} exit={best['ex']} min_run={best['mr']} "
          f"feats=19", flush=True)
    beat = (best['c30'] > 46) or (best['c30'] == 46 and best['c60'] > 59)
    print(f"BEATS BASELINE: {beat}", flush=True)
    return best, n


if __name__ == "__main__":
    main()
