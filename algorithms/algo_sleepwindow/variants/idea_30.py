"""IDEA #30: Direct night-level regression of onset/offset minutes.

Skip per-epoch classification entirely. For each night build ONE feature
vector of night-level aggregates (HR min/median/percentiles, time-of-HR-minimum,
movement profile percentiles, first/last low-activity epoch, longest quiet
run start/end, circadian stats). Then LONO-regress two targets directly:
  - onset_min  = (gt_start - w0) / 60
  - offset_min = (gt_end   - w0) / 60
with two GradientBoostingRegressors. Convert predictions back to epoch secs,
score correct@30 / correct@60 (both edges within tol).

The analysis window always starts at local noon, so minutes-from-w0 is
circadian-aligned (typical onset ~600-720 min = 22:00-24:00), giving the
regressor a strong learnable prior.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from algo_sleepwindow import lib as L


def _fill(a):
    """Replace nan with the finite median (or 0 if all nan)."""
    a = np.asarray(a, dtype=float)
    m = np.isfinite(a)
    if not m.any():
        return np.zeros_like(a)
    med = np.median(a[m])
    a = a.copy()
    a[~m] = med
    return a


def _longest_true_run(mask):
    """Return (start_idx, end_idx_exclusive, length) of longest True run."""
    best = (0, 0, 0)
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i > best[2]:
                best = (i, j, j - i)
            i = j
        else:
            i += 1
    return best


def night_features(night):
    ep = np.asarray(night["ep_ts"], dtype=float)
    w0 = night["w"][0]
    mins = (ep - w0) / 60.0  # minutes from window start, per epoch

    hr = _fill(L.epoch_series(night, "hr_mean"))
    hrz = _fill(L.epoch_series(night, "hr_z"))
    mov = _fill(L.epoch_series(night, "mov_mean"))
    movr = _fill(L.epoch_series(night, "mov_roll"))
    gy = _fill(L.epoch_series(night, "gy_mean"))
    rms = _fill(L.epoch_series(night, "rmssd"))
    tmp = _fill(L.epoch_series(night, "tmp"))
    spo = _fill(L.epoch_series(night, "spo"))

    valid = np.array([f is not None for f in night["feats"]])

    feats = []

    # --- global HR aggregates ---
    feats += [np.min(hr), np.median(hr), np.percentile(hr, 10),
              np.percentile(hr, 25), np.mean(hr), np.std(hr),
              np.percentile(hr, 75), np.max(hr)]

    # time (min from w0) of the global HR minimum
    feats.append(mins[int(np.argmin(hr))])
    # time of HR-z minimum
    feats.append(mins[int(np.argmin(hrz))])

    # --- movement profile ---
    feats += [np.percentile(mov, 10), np.percentile(mov, 50),
              np.percentile(mov, 90), np.mean(mov), np.std(mov),
              np.percentile(movr, 25), np.percentile(movr, 75)]

    # --- gyro / rmssd / temp / spo aggregates ---
    feats += [np.mean(gy), np.std(gy), np.percentile(gy, 25)]
    feats += [np.median(rms), np.percentile(rms, 75)]
    feats += [np.mean(tmp), np.max(tmp)]
    feats += [np.median(spo), np.percentile(spo, 10)]

    # --- quiet-run markers (the strongest onset/offset signals) ---
    hr_med = np.median(hr)
    mov_p40 = np.percentile(mov, 40)

    # low-HR run (sustained below median)
    low_hr = hr < hr_med
    a, b, ln = _longest_true_run(low_hr)
    feats += [mins[a], mins[max(b - 1, a)], ln * 2.0]  # start, end(min), len(min)

    # low-movement run
    low_mov = mov < mov_p40
    a, b, ln = _longest_true_run(low_mov)
    feats += [mins[a], mins[max(b - 1, a)], ln * 2.0]

    # combined quiet run (low HR AND low movement)
    quiet = low_hr & (mov < np.median(mov))
    a, b, ln = _longest_true_run(quiet)
    feats += [mins[a], mins[max(b - 1, a)], ln * 2.0]

    # first / last epoch that is "quiet" at all
    if quiet.any():
        qi = np.where(quiet)[0]
        feats += [mins[qi[0]], mins[qi[-1]]]
    else:
        feats += [mins[0], mins[-1]]

    # first / last epoch below HR median (any)
    if low_hr.any():
        li = np.where(low_hr)[0]
        feats += [mins[li[0]], mins[li[-1]]]
    else:
        feats += [mins[0], mins[-1]]

    # --- circadian / coverage ---
    feats += [mins[0], mins[-1], float(valid.sum()), float(len(ep))]

    return np.array(feats, dtype=float)


def build_dataset(cache, dates):
    X = np.vstack([night_features(cache[d]) for d in dates])
    w0 = np.array([cache[d]["w"][0] for d in dates])
    onset = np.array([(cache[d]["gt"][0] - cache[d]["w"][0]) / 60.0 for d in dates])
    offset = np.array([(cache[d]["gt"][1] - cache[d]["w"][0]) / 60.0 for d in dates])
    return X, onset, offset, w0


def reg():
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.03, max_depth=3,
        subsample=0.8, random_state=0)


def main():
    cache = L.load_cache()
    dates = sorted(cache)
    X, onset, offset, w0 = build_dataset(cache, dates)
    n = len(dates)

    pred_on = np.zeros(n)
    pred_off = np.zeros(n)
    for i in range(n):
        tr = [k for k in range(n) if k != i]
        Xtr = X[tr]
        r_on = reg(); r_on.fit(Xtr, onset[tr])
        r_off = reg(); r_off.fit(Xtr, offset[tr])
        pred_on[i] = r_on.predict(X[i:i + 1])[0]
        pred_off[i] = r_off.predict(X[i:i + 1])[0]

    # convert to epoch secs
    pon_ts = w0 + pred_on * 60.0
    poff_ts = w0 + pred_off * 60.0

    on_err = np.abs(pred_on - onset)          # minutes
    off_err = np.abs(pred_off - offset)
    ok30 = int(np.sum((on_err <= 30) & (off_err <= 30)))
    ok60 = int(np.sum((on_err <= 60) & (off_err <= 60)))

    med_on = float(np.median(on_err))
    med_off = float(np.median(off_err))

    print(f"[idea30_regress] correct@30={ok30}/{n} ({100*ok30/n:.0f}%) "
          f"| @60={ok60}/{n} ({100*ok60/n:.0f}%) "
          f"| onErr={med_on:.0f} wakeErr={med_off:.0f} | feats={X.shape[1]}")
    print()
    print("RESULT idea30_regress:")
    print(f"  correct@30 = {ok30}/{n}")
    print(f"  correct@60 = {ok60}/{n}")
    print(f"  median onset err = {med_on:.1f} min")
    print(f"  median wake err  = {med_off:.1f} min")
    print(f"  n_features = {X.shape[1]}")
    return ok30, ok60, n, med_on, med_off


if __name__ == "__main__":
    main()
