"""Tune the sleep-window decoder for DURATION, not for both edges.

The shipped operating point was swept on "onset AND wake within +/-30 min". What the
user actually wants is total sleep time. This script:
  1. computes the LONO out-of-fold sleep probabilities once and caches them,
  2. sweeps the decoder for duration error,
  3. tries two fixes for the systematic "window cut short" bias:
       - hysteresis: enter the bout at `thr`, leave it only below `thr_lo`,
       - wider bout bridging (long WASO must not split a night),
  4. reports what a data-coverage gate does (nights where the band simply has no HR
     cannot produce a duration, and should say so instead of guessing).

    python3 algorithms/algo_sleepwindow/duration_v2.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from algo_sleepwindow import lib as L  # noqa: E402
from algo_sleepwindow.combined_best import build_features  # noqa: E402

TZ = L.TZ
CACHE = HERE / "oof_duration.npz"


def oof_probs(cache, dates):
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return {d: {"idxs": z[f"i_{d}"], "prob": z[f"p_{d}"]} for d in dates}
    mats = {}
    for d in dates:
        X, idxs, _ = build_features(cache[d])
        mats[d] = (X, idxs, L.labels_for(cache[d], idxs))
    out = {}
    for td in dates:
        Xtr = np.vstack([mats[d][0] for d in dates if d != td])
        ytr = np.concatenate([mats[d][2] for d in dates if d != td])
        clf = L.default_model()
        clf.fit(Xtr, ytr)
        out[td] = {"idxs": mats[td][1], "prob": clf.predict_proba(mats[td][0])[:, 1]}
    np.savez(CACHE, **{f"i_{d}": out[d]["idxs"] for d in dates},
             **{f"p_{d}": out[d]["prob"] for d in dates})
    return out


def window(night, idxs, prob, thr, thr_lo, bridge, min_run):
    """Longest circadian-weighted bout, with hysteresis on the bout edges."""
    n = len(night["feats"])
    p = np.full(n, -1.0)
    for k, e in enumerate(idxs):
        p[e] = prob[k]
    asleep = p >= thr_lo          # the loose mask defines how far a bout reaches
    core = p >= thr               # a bout must contain enough confident epochs
    runs, e = [], 0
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
        if b - a < min_run or core[a:b].sum() < min_run // 2:
            continue
        hours = [datetime.fromtimestamp(night["ep_ts"][x], TZ).hour for x in range(a, b)]
        night_frac = sum(1 for h in hours if h >= 22 or h < 10) / max(b - a, 1)
        score = (b - a) * (0.5 + night_frac)
        if score > best_score:
            best_score, best = score, (a, b)
    if best is None:
        return None
    a, b = best
    return night["ep_ts"][a], night["ep_ts"][b - 1]


def coverage(night, idxs) -> float:
    """Share of epochs inside the Whoop window that actually carry sensor data."""
    ts = night["ep_ts"]
    g0, g1 = night["gt"]
    inside = [k for k, t in enumerate(ts) if g0 <= t <= g1]
    if not inside:
        return 0.0
    have = set(int(i) for i in idxs)
    return sum(1 for k in inside if k in have) / len(inside)


def evaluate(cache, dates, oof, thr, thr_lo, bridge, min_run, cov_gate=0.0):
    dur, on, off, skipped = [], [], [], 0
    for d in dates:
        n = cache[d]
        if cov_gate and coverage(n, oof[d]["idxs"]) < cov_gate:
            skipped += 1
            continue
        w = window(n, oof[d]["idxs"], oof[d]["prob"], thr, thr_lo, bridge, min_run)
        if w is None:
            skipped += 1
            continue
        gt = n["gt"]
        dur.append(((w[1] - w[0]) - (gt[1] - gt[0])) / 60.0)
        on.append((w[0] - gt[0]) / 60.0)
        off.append((w[1] - gt[1]) / 60.0)
    return np.array(dur), np.array(on), np.array(off), skipped


def line(tag, dur, skipped, total):
    a = np.abs(dur)
    return (f"{tag:34} med {np.median(a):5.1f}  p90 {np.percentile(a, 90):6.1f}  "
            f"bias {dur.mean():+6.1f}  <=20min {100*(a<=20).mean():3.0f}%  "
            f"<=30min {100*(a<=30).mean():3.0f}%  n {len(dur)}/{total}"
            + (f"  skipped {skipped}" if skipped else ""))


def main() -> None:
    cache = L.load_cache()
    dates = sorted(cache)
    oof = oof_probs(cache, dates)
    total = len(dates)
    print(f"nights {total}\n")

    base = evaluate(cache, dates, oof, 0.35, 0.35, 15, 30)
    print(line("shipped (thr .35, b15, mr30)", base[0], base[3], total))

    best = None
    for thr in (0.3, 0.35, 0.4, 0.45, 0.5):
        for lo in (thr, thr - 0.05, thr - 0.1, thr - 0.15):
            if lo <= 0.05:
                continue
            for bridge in (10, 15, 20, 30, 45, 60):
                for mr in (30, 45, 60):
                    dur, on, off, sk = evaluate(cache, dates, oof, thr, lo, bridge, mr)
                    if len(dur) < total * 0.9:
                        continue
                    key = (np.mean(np.abs(dur) <= 20), -np.median(np.abs(dur)))
                    if best is None or key > best[0]:
                        best = (key, (thr, lo, bridge, mr), (dur, on, off, sk))
    (thr, lo, bridge, mr) = best[1]
    dur, on, off, sk = best[2]
    print(line(f"duration-tuned ({thr}/{lo}/b{bridge}/mr{mr})", dur, sk, total))
    print(f"{'':34} onset bias {on.mean():+.1f}  wake bias {off.mean():+.1f}")

    for gate in (0.5, 0.7, 0.8):
        dur2, _, _, sk2 = evaluate(cache, dates, oof, thr, lo, bridge, mr, cov_gate=gate)
        print(line(f"  + coverage gate >={gate:.0%}", dur2, sk2, total))


if __name__ == "__main__":
    main()
