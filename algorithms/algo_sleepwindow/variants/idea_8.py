"""Idea #8: Stillness runs.

Per epoch, compute the length of the current low-movement run (consecutive
epochs whose mov_std is below the per-night median of mov_std) forward and
backward, plus the longest still stretch in a local neighbourhood. Long
stillness = asleep. Append these to the base feature set.

Run: python3 algo_sleepwindow/variants/idea_8.py   (from algorithms/)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from algo_sleepwindow import lib as L


def _still_features(night):
    """Return dict of per-epoch stillness arrays over ALL epochs (len N)."""
    n = len(night["feats"])
    mov = L.epoch_series(night, "mov_std")  # nan where invalid

    valid = ~np.isnan(mov)
    if valid.sum() < 5:
        # degenerate: everything "still"
        med = np.nan
    else:
        med = np.nanmedian(mov[valid])

    # still flag: mov_std below per-night median. Invalid epochs are NOT still
    # (break the run) so we don't hallucinate stillness through data gaps.
    if np.isnan(med):
        still = np.zeros(n, dtype=bool)
    else:
        still = valid & (mov <= med)

    # backward run length: consecutive still epochs ending at (and incl.) e
    back = np.zeros(n, dtype=float)
    run = 0
    for e in range(n):
        run = run + 1 if still[e] else 0
        back[e] = run
    # forward run length: consecutive still epochs starting at (and incl.) e
    fwd = np.zeros(n, dtype=float)
    run = 0
    for e in range(n - 1, -1, -1):
        run = run + 1 if still[e] else 0
        fwd[e] = run
    # total run length through e (0 if not still)
    total = np.where(still, back + fwd - 1, 0.0)

    # longest still stretch within +/- W epochs (local neighbourhood)
    W = 15  # +/- 30 min
    local_max = np.zeros(n, dtype=float)
    for e in range(n):
        lo = max(0, e - W)
        hi = min(n, e + W + 1)
        local_max[e] = total[lo:hi].max() if hi > lo else 0.0

    # fraction of local window that is still
    frac_still = np.zeros(n, dtype=float)
    for e in range(n):
        lo = max(0, e - W)
        hi = min(n, e + W + 1)
        seg = still[lo:hi]
        frac_still[e] = seg.mean() if seg.size else 0.0

    return {
        "st_back": back,
        "st_fwd": fwd,
        "st_total": total,
        "st_localmax": local_max,
        "st_frac": frac_still,
    }


EXTRA = ["st_back", "st_fwd", "st_total", "st_localmax", "st_frac"]


def build_features(night):
    Xb, idxs, names = L.build_features_base(night)
    sf = _still_features(night)
    extra = np.column_stack([sf[k][idxs] for k in EXTRA])
    X = np.hstack([Xb, extra])
    return X, idxs, names + EXTRA


if __name__ == "__main__":
    print("=== Baseline (base 19 feats) ===")
    base = L.evaluate(label="base")
    print("=== Idea 8: + stillness runs ===")
    res = L.evaluate(build_features=build_features, label="idea8_stillruns")
    print()
    print(f"Baseline : correct@30={base['correct']}/{base['n']} "
          f"@60={base['correct60']}/{base['n']} "
          f"onErr={base['median_onset_err']:.0f} wakeErr={base['median_wake_err']:.0f}")
    print(f"Idea 8   : correct@30={res['correct']}/{res['n']} "
          f"@60={res['correct60']}/{res['n']} "
          f"onErr={res['median_onset_err']:.0f} wakeErr={res['median_wake_err']:.0f} "
          f"feats={res['n_features']}")
