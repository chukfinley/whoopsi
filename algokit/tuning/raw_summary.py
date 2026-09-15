"""Aggregate raw_results.json over seeds and print the comparison table.

Every configuration was scored under one or more classifier seeds. The spread
across seeds on this dataset is about 0.002 kappa, which is the same size as
several of the single-family effects, so a mean over seeds is the only fair way
to read them.
"""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

rows = json.loads((Path(__file__).resolve().parent / "raw_results.json").read_text())
by = defaultdict(list)
for r in rows:
    if r.get("mode", "full") == "full":
        by[r["spec"].split("^")[0]].append(r)

ref = by["ref"]
rk, ra, rm = mean(x["kappa"] for x in ref), mean(x["acc"] for x in ref), mean(x["min_recall"] for x in ref)

print(f"{'config':<34}{'n':>2} {'kappa':>7} {'+-':>6} {'dkappa':>8} "
      f"{'acc%':>7} {'dacc':>7} {'minrec%':>8} {'feats':>6}")
print("-" * 92)
for spec, rs in sorted(by.items(), key=lambda kv: -mean(x["kappa"] for x in kv[1])):
    k = [x["kappa"] for x in rs]
    print(f"{spec:<34}{len(rs):>2} {mean(k):>7.4f} {pstdev(k):>6.4f} "
          f"{mean(k)-rk:>+8.4f} {mean(x['acc'] for x in rs)*100:>7.2f} "
          f"{(mean(x['acc'] for x in rs)-ra)*100:>+7.2f} "
          f"{mean(x['min_recall'] for x in rs)*100:>8.1f} {rs[0]['n_features']:>6}")

print("\nper-stage recall of the best configuration (seed 0):")
best = max(by.items(), key=lambda kv: mean(x["kappa"] for x in kv[1]))
for lab in ("awake", "light", "deep", "rem"):
    b = mean(x["recall"][lab] for x in best[1])
    r0 = mean(x["recall"][lab] for x in ref)
    print(f"  {lab:<6} {b*100:5.1f}%   reference {r0*100:5.1f}%   {(b-r0)*100:+5.1f}pp")
