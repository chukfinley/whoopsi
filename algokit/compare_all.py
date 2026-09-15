"""Run every registered algorithm over the dataset and print one table."""
import sys
from algokit import algos  # noqa: F401
from algokit.core import evaluate, io, registry
from algokit.core.types import Profile, STAGES

prof = Profile(age=30)
truth = io.load_ground_truth()
days = [d for d in io.available_days(min_records=20000) if d in truth]
print(f"{len(days)} days  {days[0]} .. {days[-1]}\n")

rows = []
for name in registry.names():
    a = registry.get(name)
    res = evaluate.run(a, days, prof, truth)
    sa = res.stage_agreement()
    sw = res.sleep_wake_agreement()
    n, mae, bias = res.tst_agreement()
    daily = {g.metric: g for g in res.daily_agreement()}
    rows.append((name, len(res.hypnograms), sa, sw, n, mae, bias, daily))

print(f"{'algorithm':<13} {'nights':>6} {'4-stage':>8} {'kappa':>7} {'slp/wake':>9} "
      f"{'TST MAE':>8} {'TST bias':>9}")
print("-" * 68)
for name, nh, sa, sw, n, mae, bias, _ in rows:
    print(f"{name:<13} {nh:>6} "
          f"{(f'{sa.accuracy*100:.1f}%' if sa else '-'):>8} "
          f"{(f'{sa.kappa:.3f}' if sa else '-'):>7} "
          f"{(f'{sw.accuracy*100:.1f}%' if sw else '-'):>9} "
          f"{(f'{mae:.0f}m' if n else '-'):>8} "
          f"{(f'{bias:+.0f}m' if n else '-'):>9}")

print("\nper-stage recall")
print(f"{'algorithm':<13} " + " ".join(f"{s:>8}" for s in STAGES))
print("-" * 55)
for name, nh, sa, sw, *_ in rows:
    if not sa: continue
    print(f"{name:<13} " + " ".join(f"{sa.recall[s]*100:7.1f}%" for s in STAGES))

print("\ndaily scores (MAE / r)")
metrics = ["recovery", "strain", "sleep_score", "hrv_ms", "rhr_bpm"]
print(f"{'algorithm':<13} " + " ".join(f"{m:>16}" for m in metrics))
print("-" * 95)
for name, _, _, _, _, _, _, daily in rows:
    if not daily: continue
    cells = []
    for m in metrics:
        g = daily.get(m)
        cells.append(f"{g.mae:7.2f}/{g.r:+.2f}" if g else "".rjust(13))
    print(f"{name:<13} " + " ".join(f"{c:>16}" for c in cells))
