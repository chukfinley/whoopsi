"""Aggregate all exp_seq result JSONs and compare to the v2 cascade champion."""
import json, glob
from pathlib import Path
HERE = Path(__file__).resolve().parent
V2 = dict(name="v2 cascade (nested-CV champion)", acc=0.755, min_recall=0.730,
          awake=0.730, light=0.732, deep=0.840, rem=0.730)

def fmt(d):
    return (f"A{d['awake']*100:5.1f} L{d['light']*100:5.1f} D{d['deep']*100:5.1f} "
            f"R{d['rem']*100:5.1f} | overall {d['acc']*100:5.2f} | min {d['min_recall']*100:5.1f}")

rows = [("v2 cascade champion", V2)]
for f in sorted(glob.glob(str(HERE / "*_result.json"))):
    r = json.load(open(f))
    for k, v in r.items():
        rows.append((f"{Path(f).stem}:{k}", v))

print(f"{'model':42s} {'per-class recall / overall / min-recall':50s}")
print("-" * 100)
for name, d in rows:
    da = (d['acc']-V2['acc'])*100
    dm = (d['min_recall']-V2['min_recall'])*100
    print(f"{name:42s} {fmt(d)}   Δacc{da:+5.1f} Δmin{dm:+5.1f}")
