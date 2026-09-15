"""One evaluation per invocation, so a slow machine cannot lose a whole scan.

The box is shared with other jobs. Sixteen cores under a load of fifty means an
unbounded thread pool spends its time in the scheduler, so the thread count is
capped here; six threads finish sooner than sixteen do under that contention.

    python3 -u raw_run.py <spec> [screen]

spec is one of
    ref                     the +-8 posterior stacker, nothing added
    all                     + all 125 raw features at the current window
    fam:<a>,<b>,...         + the named feature families
    ctx:<set>:<offsets>     + a named raw set at a named offset pattern

A second argument of "screen" scores with 3 folds, smaller trees and 64 bins
instead of 5 folds, 31-leaf trees and 255 bins. That is roughly a seventh of the
work, which is what makes a fifteen-way family scan possible on a machine this
busy. Screened numbers rank candidates against each other; they are NOT
comparable to the reference, so anything promising is re-run at full settings
before it is believed.
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, os.environ.get("RAW_THREADS", "12"))

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import ctx_lib as C  # noqa: E402
import raw_lib as R  # noqa: E402

OFF = range(-8, 9)
OUT = Path(__file__).resolve().parent / "raw_results.json"

# A deliberately small core: one representative per physiological channel,
# preferring the per-night normalised variant where one exists.
CORE = ["hr_z", "hr_std", "rmssd", "lf_hf", "mv_mean", "gyro_std",
        "spo2_mean", "temp_vs_night", "breath_irreg", "atonia_score"]

WIDE = CORE + ["hr_mean", "sdnn", "rr_cv", "mv_active_frac", "ppg_amp_cv",
               "hr_stability", "deep_likelihood", "hr_dev_from_roll10",
               "signal_quality", "stress_mean"]

SETS = {"core": CORE, "wide": WIDE}

OFFSETS = {
    "cur": [0],
    "pm4": [-4, 0, 4],
    "pm8": [-8, -4, 0, 4, 8],
    "pm16": [-16, -8, -3, 0, 3, 8, 16],
}


def build_extra(spec):
    if spec == "ref":
        return None, {"extra": "none"}
    Xr, _ = R.raw()
    if spec == "all":
        return Xr, {"extra": "all 125 raw, current window"}
    if spec.startswith("fam:"):
        fams = spec[4:].split(",")
        cols, nm = R.family_cols(*fams)
        return Xr[:, cols], {"extra": "families " + "+".join(fams),
                             "families": fams, "names": nm}
    if spec.startswith("ctx:"):
        _, which, okey = spec.split(":")
        cols = R.idx(SETS[which])
        e = R.with_context(cols, OFFSETS[okey], C.data().order)
        return e, {"extra": f"{which} raw at offsets {okey}",
                   "raw_set": which, "raw_offsets": OFFSETS[okey],
                   "names": SETS[which]}
    raise SystemExit(f"unknown spec {spec}")


def main():
    spec = sys.argv[1]
    screen = len(sys.argv) > 2 and sys.argv[2] == "screen"
    kw = {"n_splits": 3,
          "model_kwargs": {"max_leaf_nodes": 15, "max_bins": 64}} if screen else {}
    extra, cfg = build_extra(spec)
    cfg["mode"] = "screen" if screen else "full"
    t = time.time()
    r = C.evaluate(C.build(OFF, extra=extra), **kw)
    secs = time.time() - t
    C.show(("[screen] " if screen else "") + spec, r)
    print(f"{'':36} {secs:.0f}s", flush=True)
    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    rows.append({"spec": spec, "mode": cfg["mode"], "config": cfg,
                 "secs": secs, **r})
    OUT.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
