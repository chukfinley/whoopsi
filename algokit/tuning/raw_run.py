"""One evaluation per invocation, so a slow machine cannot lose a whole scan.

The box is shared with other jobs, which is why the thread settings below are
not the defaults. Measured on this machine at a load of about fifty, 30 real
boosting iterations took 3.4s wall on 2 threads and 7.3s on 12: past a couple of
threads the extra ones only queue for cores. The bigger cost is the barrier.
OpenMP busy-waits by default, so idle threads bill spin as CPU time, and a run
that should take three minutes took over thirty. PASSIVE turns that off.

    python3 -u raw_run.py <spec> [screen]

spec is one of
    ref                     the +-8 posterior stacker, nothing added
    all                     + all 125 raw features at the current window
    fam:<a>,<b>,...         + the named feature families
    ctx:<a>,<b>:<offsets>   + those families at a named offset pattern

Any spec may carry a "^<n>" suffix, which reseeds the classifier. Re-running one
configuration under several seeds is the only way to tell a real gain from the
spread of the method itself, and on 78 nights that spread is not small.

A second argument of "screen" scores with 3 folds, smaller trees and 64 bins
instead of 5 folds, 31-leaf trees and 255 bins. That is roughly a seventh of the
work, which is what makes a fifteen-way family scan possible on a machine this
busy. Screened numbers rank candidates against each other; they are NOT
comparable to the reference, so anything promising is re-run at full settings
before it is believed.
"""
import os
import sys

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, os.environ.get("RAW_THREADS", "2"))

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import ctx_lib as C  # noqa: E402
import raw_lib as R  # noqa: E402

OFF = range(-8, 9)
OUT = Path(__file__).resolve().parent / "raw_results.json"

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
        fams = which.split(",")
        cols, nm = R.family_cols(*fams)
        e = R.with_context(cols, OFFSETS[okey], C.data().order)
        return e, {"extra": f"families {'+'.join(fams)} at offsets {okey}",
                   "families": fams, "raw_offsets": OFFSETS[okey], "names": nm}
    raise SystemExit(f"unknown spec {spec}")


def main():
    raw_spec = sys.argv[1]
    spec, _, seed = raw_spec.partition("^")
    screen = len(sys.argv) > 2 and sys.argv[2] == "screen"
    kw = {"n_splits": 3,
          "model_kwargs": {"max_leaf_nodes": 15, "max_bins": 64}} if screen else {}
    if seed:
        kw.setdefault("model_kwargs", {})["random_state"] = int(seed)
    extra, cfg = build_extra(spec)
    cfg["mode"] = "screen" if screen else "full"
    cfg["random_state"] = int(seed) if seed else 0
    t = time.time()
    r = C.evaluate(C.build(OFF, extra=extra), **kw)
    secs = time.time() - t
    C.show(("[screen] " if screen else "") + raw_spec, r)
    print(f"{'':36} {secs:.0f}s", flush=True)
    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    rows.append({"spec": raw_spec, "mode": cfg["mode"], "config": cfg,
                 "secs": secs, **r})
    OUT.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
