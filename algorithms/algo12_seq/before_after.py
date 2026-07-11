"""Final before/after per-night table: OLD Dart heuristic (replicated) vs NEW
on-device ML model (HONEST held-out OOF from train_ondevice.run_cv) vs Whoop GT.

The OLD numbers come from replicating sleep_staging.dart (dart_diag helpers).
The NEW numbers are the leave-one-night-out OOF saved by train_ondevice
(ondevice_oof.npy) — genuinely held out, NOT in-sample.
"""
import sys
from pathlib import Path
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from algo5_ml.features import _parse_deep_dive_sleep_bounds, PHASE_TO_INT
from data.db_loader import load_from_db
import train_ondevice as T
import dart_diag as DD


def dist(a):
    tot = len(a)
    return {k: round(100 * np.mean(a == k), 1) for k in range(4)}


def f(d):
    return f"{d[0]:3.0f}/{d[1]:3.0f}/{d[2]:3.0f}/{d[3]:3.0f}"


def main():
    oof = np.load(HERE / "ondevice_oof.npy")
    y = T.y; nid = T.nid; ts = T.ts
    dates = [str(s) for s in T.dates]
    df = load_from_db()

    # choose 12 spread nights present in the OOF set
    uids = sorted(set(nid.tolist()))
    step = max(1, len(uids) // 12)
    pick = uids[::step][:12]

    print(f"{'date':11}| {'OLD heuristic A/L/D/R':22}| {'NEW ML A/L/D/R':16}| "
          f"{'GT A/L/D/R':16}| OLDacc NEWacc")
    print("-" * 96)
    old_accs, new_accs = [], []
    pooled_old, pooled_new, pooled_gt = [], [], []
    for ni in pick:
        ds = dates[ni]
        m = nid == ni
        gt = y[m]
        new = oof[m]
        new_acc = float((new == gt).mean()) * 100

        # OLD heuristic on the same night's raw records
        sg, s, e = _parse_deep_dive_sleep_bounds(ds)
        sl = df[(df["timestamp"] >= s) & (df["timestamp"] <= e)]
        wins = DD.dart_extract_windows(sl)
        res = DD.dart_stage_night(wins)
        old_acc = float("nan")
        old_d = {0: 0, 1: 0, 2: 0, 3: 0}
        if res:
            starts_ms, dstages = res
            gtw = DD.gt_per_window(sg, np.array(starts_ms))
            mm = gtw >= 0
            dstages = np.array(dstages)
            if mm.sum():
                old_acc = float((dstages[mm] == gtw[mm]).mean()) * 100
                old_d = dist(dstages[mm])
                pooled_old.append(dstages[mm])
        print(f"{ds:11}| {f(old_d):22}| {f(dist(new)):16}| {f(dist(gt)):16}| "
              f"{old_acc:6.1f} {new_acc:6.1f}")
        old_accs.append(old_acc); new_accs.append(new_acc)
        pooled_new.append(new); pooled_gt.append(gt)

    print("-" * 96)
    print(f"MEAN  OLD {np.nanmean(old_accs):.1f}%   NEW {np.mean(new_accs):.1f}%   "
          f"(n={len(new_accs)} nights)")
    po = np.concatenate(pooled_old); pn = np.concatenate(pooled_new)
    pg = np.concatenate(pooled_gt)
    print("POOLED OLD dist:", dist(po))
    print("POOLED NEW dist:", dist(pn))
    print("POOLED GT  dist:", dist(pg))

    # full-dataset honest recalls (all 78 nights OOF)
    print("\n=== FULL 78-night LONO OOF (honest held-out) ===")
    acc = float((oof == y).mean()) * 100
    print(f"overall {acc:.1f}%   all-light baseline "
          f"{float((y == 1).mean()) * 100:.1f}%")
    for s2, nm in [(0, "Awake"), (1, "Light"), (2, "Deep"), (3, "REM")]:
        mm = y == s2
        print(f"  {nm:6} recall {float((oof[mm] == s2).mean()) * 100:5.1f}%"
              f"  (GT {float(mm.mean()) * 100:.0f}%)")


if __name__ == "__main__":
    main()
