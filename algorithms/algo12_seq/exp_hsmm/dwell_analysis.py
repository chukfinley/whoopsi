"""Empirical dwell-time distribution analysis per sleep stage.

Fits the duration (bout-length) distributions from the per-night label sequences.
This is purely descriptive — it tells us the shape (min, typical, tail) of each
stage's bouts so the HSMM duration model is grounded in data, not guessed.

Run: OMP_NUM_THREADS=4 python3 dwell_analysis.py
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INT_TO_PHASE = {0: "awake", 1: "light", 2: "deep", 3: "rem"}


def load():
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    y, nid, ts = d["y"], d["night_ids"], d["timestamps"]
    return y, nid, ts


def night_order(nid, ts):
    return [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
            for n in sorted(set(nid.tolist()))]


def bouts(seq):
    """Return list of (state, length) runs."""
    out = []
    i = 0
    while i < len(seq):
        j = i
        while j < len(seq) and seq[j] == seq[i]:
            j += 1
        out.append((seq[i], j - i))
        i = j
    return out


def main():
    y, nid, ts = load()
    order = night_order(nid, ts)
    durs = {0: [], 1: [], 2: [], 3: []}
    for idx in order:
        for st, L in bouts(y[idx]):
            durs[int(st)].append(L)

    print(f"nights={len(order)}  total windows={len(y)}  (1 window = 2 min)\n")
    print(f"{'stage':6s} {'n_bouts':>8s} {'min':>4s} {'p10':>4s} {'p25':>4s} "
          f"{'med':>4s} {'p75':>4s} {'p90':>5s} {'max':>4s} {'mean':>6s} {'std':>6s}")
    stats = {}
    for k in range(4):
        a = np.array(durs[k])
        q = np.percentile(a, [10, 25, 50, 75, 90])
        print(f"{INT_TO_PHASE[k]:6s} {len(a):8d} {a.min():4d} {int(q[0]):4d} "
              f"{int(q[1]):4d} {int(q[2]):4d} {int(q[3]):4d} {int(q[4]):5d} "
              f"{a.max():4d} {a.mean():6.2f} {a.std():6.2f}")
        # negative-binomial moment match: mean m, var v -> r, p
        m, v = a.mean(), a.var()
        if v > m:  # over-dispersed -> NB valid
            p = m / v
            r = m * p / (1 - p)
        else:
            p, r = 0.99, m  # near-Poisson fallback
        stats[k] = dict(mean=float(m), var=float(v), nb_r=float(r), nb_p=float(p),
                        median=float(q[2]), p90=float(q[4]),
                        hist=np.bincount(a, minlength=60)[:60].tolist())

    print("\nNB moment-match (r, p) per stage:")
    for k in range(4):
        print(f"  {INT_TO_PHASE[k]:6s} r={stats[k]['nb_r']:.2f} p={stats[k]['nb_p']:.3f} "
              f"mean={stats[k]['mean']:.2f}")

    import json
    json.dump(stats, open(HERE / "dwell_stats.json", "w"), indent=2)
    print(f"\nsaved -> {HERE/'dwell_stats.json'}")


if __name__ == "__main__":
    main()
