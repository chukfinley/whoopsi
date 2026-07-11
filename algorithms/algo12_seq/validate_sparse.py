"""End-to-end sparse-coverage validation driver (NO device).

Exports a few real Whoop nights (3 dense + 1 clustered-sparse, the sparse one
synthesised from the densest night by keeping only ~40 s bursts every few min)
to a TEMP dir OUTSIDE the repo (/tmp — never committed, contains personal sensor
data), then runs the REAL Dart engine over them via `dart_runner.dart` (which
imports app/lib/engine/ml_features.dart) and prints coverage + A/L/D/R + 4-stage
accuracy vs Whoop ground truth.

This proves the on-device fix:
  - dense nights keep full coverage + ~86% in-sample 4-stage acc (no regression),
  - the sparse/clustered night goes from ~25% coverage (=> heuristic fallback,
    all-Light) to 100% coverage with realistic Deep+REM.

Usage: python3 algo12_seq/validate_sparse.py
(requires `dart` on PATH and app/assets/sleep_model.json present)
"""
import sys, json, subprocess, tempfile
from pathlib import Path
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from algo5_ml.features import _parse_deep_dive_sleep_bounds, PHASE_TO_INT
from data.db_loader import load_from_db


def export_night(df, ds, s, e, sg, outdir, sparsify=False, seed=0):
    sl = df[(df["timestamp"] >= s) & (df["timestamp"] <= e)].sort_values("timestamp")
    tss = sl["timestamp"].values
    keep = np.ones(len(sl), bool)
    if sparsify:
        rng = np.random.default_rng(seed)
        keep[:] = False
        t0, tN = int(tss[0]), int(tss[-1])
        burst = set()
        cur = t0
        while cur < tN:
            b = int(rng.integers(30, 50))
            for x in range(cur, cur + b):
                burst.add(x)
            cur += b + int(rng.integers(180, 360))
        for i, t in enumerate(tss):
            if int(t) in burst:
                keep[i] = True
    sl2 = sl[keep]
    recs = []
    for _, row in sl2.iterrows():
        rr1 = row["rr1_ms"]
        recs.append({
            "t": int(row["timestamp"]) * 1000,
            "hr": int(row["hr"]) if row["hr"] > 0 else 0,
            "rr1": int(rr1) if (rr1 == rr1 and rr1 > 0) else 0,
            "ax": float(row["acc_x"]), "ay": float(row["acc_y"]),
            "az": float(row["acc_z"]), "gy": float(row["gyro"]),
        })
    s0, e0 = int(s), int(e)
    gt = [sg.get(x, -1) for x in range(s0, e0)]
    gt = [PHASE_TO_INT[p] if isinstance(p, str) else -1 for p in gt]
    obj = {"date": ds, "startMs": s0 * 1000, "endMs": e0 * 1000, "recs": recs,
           "spanMin": (e - s) / 60.0, "gtStartSec": s0, "gtPerSec": gt}
    tag = "sparse" if sparsify else "dense"
    p = outdir / f"{ds}_{tag}.json"
    json.dump(obj, open(p, "w"))
    return p, len(recs), (e - s) / 60.0


def main():
    df = load_from_db()
    dates = sorted(set(str(d) for d in df["date"].unique()
                       if hasattr(d, "year") and d.year >= 2025))
    nights = []
    for ds in dates:
        sg, s, e = _parse_deep_dive_sleep_bounds(ds)
        if sg is None or len(sg) < 600:
            continue
        sl = df[(df["timestamp"] >= s) & (df["timestamp"] <= e)]
        if len(sl) < 300:
            continue
        nights.append((ds, s, e, sg, len(sl)))
    nights.sort(key=lambda r: r[4] / max((r[2] - r[1]) / 60.0, 1))
    dense = nights[len(nights) // 2 - 1:len(nights) // 2 + 2]
    densest = nights[-1]

    tmp = Path(tempfile.mkdtemp(prefix="dart_nights_"))
    paths = []
    for ds, s, e, sg, n in dense:
        p, nr, span = export_night(df, ds, s, e, sg, tmp)
        print(f"export dense  {ds}: {nr} recs, {nr/span:.1f} rec/min")
        paths.append(p)
    p, nr, span = export_night(df, densest[0], densest[1], densest[2],
                               densest[3], tmp, sparsify=True, seed=3)
    print(f"export sparse {densest[0]}: {nr} recs, {nr/span:.1f} rec/min "
          f"(clustered from densest night)\n")
    paths.append(p)

    cmd = ["dart", str(HERE / "dart_runner.dart")] + [str(x) for x in paths]
    print("running REAL Dart engine (ml_features.dart) on exported nights:\n")
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print("DART STDERR:\n", r.stderr)
    # cleanup personal data
    for x in paths:
        x.unlink(missing_ok=True)
    tmp.rmdir()


if __name__ == "__main__":
    main()
