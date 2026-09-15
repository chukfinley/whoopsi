"""Shape search, batch 3: refine around whatever batch 1+2 pointed at.

Reads the leaderboard so the offsets tested here follow the evidence instead
of a fixed guess. Run it only after batches 1 and 2 have finished.
"""
import json, sys
from pathlib import Path
from shape_lib import run

H = "The context window's shape is under-explored; dense +-8 may be both too narrow for cycle-scale info and too wide at a transition."

rows = json.loads(Path("ctx_leaderboard.json").read_text())
shp = [r for r in rows if r["experiment"].startswith("shape:")]
shp.sort(key=lambda r: -r["result"]["kappa"])
print("kappa ranking so far:")
for r in shp:
    print(f"  {r['experiment']:<28} acc={r['result']['acc']*100:6.2f} "
          f"kappa={r['result']['kappa']:.4f} min={r['result']['min_recall']*100:5.1f} "
          f"n={r['config']['n_offsets']}")
