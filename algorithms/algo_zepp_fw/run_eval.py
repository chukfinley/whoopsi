"""LONO evaluation of the faithfully-ported Zepp firmware sleep stager.

Two phases, both printed:
  1. FAITHFUL BASELINE — the most literal reading of the decomp (default
     structuring C: 3 sleep-stage rows + awake gate, RMSSD as HRV, AS gate on).
     This number is reported BEFORE any ambiguity-resolution search.
  2. STRUCTURING RESOLUTION — the documented gap (feature->coefficient ordering of
     the 26 FIXED int16 weights). We try a small, principled set of candidate
     structurings x {RMSSD, SDNN} HRV input x {AS gate on/off}, log every one, and
     report the best. Weights are NEVER changed.

Run:
    cd algorithms && python3 -m algo_zepp_fw.run_eval
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent))

from algo_zepp_fw.eval_fw import load_nights, run_lono, STAGE_NAMES, STAGES  # noqa: E402
from algo_zepp_fw import firmware_algo as fw                                  # noqa: E402

ALGO12 = dict(overall=76.9, awake=73.9, light=73.5, deep=85.8, rem=77.0)


def _summary_line(tag, res):
    r = res["recall"]
    return (f"{tag:<34} acc={res['overall']*100:5.2f}%  kappa={res['kappa']:.3f}  "
            f"Aw={r[0]*100:4.1f} Li={r[1]*100:4.1f} De={r[2]*100:4.1f} Re={r[3]*100:4.1f}")


def main():
    nights = load_nights(60)
    print(f"Loaded {len(nights)} nights at 60 s epochs "
          f"({sum(len(n) for n in nights)} epochs).\n")

    # ----- PHASE 1: FAITHFUL BASELINE (reported first, no search) --------------
    print("#" * 70)
    print("# PHASE 1 — FAITHFUL FIRMWARE BASELINE (most literal decomp reading)")
    print("#   structuring=C_3x8_sleeprows, HRV=rr_rmssd, AS gate ON")
    print("#" * 70)
    baseline_fn = fw.stage_fn_for(structuring="C_3x8_sleeprows",
                                  hrv_col="rr_rmssd", use_as_gate=True)
    baseline = run_lono(nights, baseline_fn, verbose=True)
    print(_summary_line("FAITHFUL BASELINE", baseline))

    # ----- PHASE 2: STRUCTURING RESOLUTION (the documented gap) ---------------
    print("\n" + "#" * 70)
    print("# PHASE 2 — RESOLVE feature->coefficient STRUCTURING (weights FIXED)")
    print("#   Candidate set (principled, NOT a brute-force permutation grid):")
    print("#   4 structurings x {rmssd,sdnn} HRV x {AS gate on/off} = 16 runs.")
    print("#" * 70)

    configs = []
    for struct in fw.STRUCTURINGS:
        for hrv_col in ("rr_rmssd", "rr_sdnn"):
            for gate in (True, False):
                configs.append((struct, hrv_col, gate))

    results = []
    for struct, hrv_col, gate in configs:
        fn = fw.stage_fn_for(structuring=struct, hrv_col=hrv_col, use_as_gate=gate)
        res = run_lono(nights, fn, verbose=False)
        tag = f"{struct:<18} hrv={hrv_col[3:]:<5} gate={'on ' if gate else 'off'}"
        results.append((tag, struct, hrv_col, gate, res))
        print("  " + _summary_line(tag, res))

    results.sort(key=lambda r: r[4]["overall"], reverse=True)
    best_tag, b_struct, b_hrv, b_gate, best = results[0]

    print("\n" + "=" * 70)
    print("BEST STRUCTURING (full LONO report):")
    print(f"  structuring={b_struct}  HRV={b_hrv}  AS_gate={'on' if b_gate else 'off'}")
    print("=" * 70)
    best_fn = fw.stage_fn_for(structuring=b_struct, hrv_col=b_hrv, use_as_gate=b_gate)
    run_lono(nights, best_fn, verbose=True)

    # ----- VERDICT vs algo12 ---------------------------------------------------
    print("\n" + "#" * 70)
    print("# VERDICT vs algo12 champion (76.9% overall)")
    print("#" * 70)
    br = best["recall"]
    print(f"  algo12 champion : acc=76.9%  Aw=73.9 Li=73.5 De=85.8 Re=77.0")
    print(f"  faithful base   : acc={baseline['overall']*100:.2f}%  "
          f"(structuring C, no search)")
    print(f"  best firmware   : acc={best['overall']*100:.2f}%  "
          f"Aw={br[0]*100:.1f} Li={br[1]*100:.1f} De={br[2]*100:.1f} Re={br[3]*100:.1f}")
    delta = best["overall"] * 100 - ALGO12["overall"]
    print(f"  delta vs algo12 : {delta:+.2f} pp  "
          f"({'BEATS/matches' if delta >= -1.0 else 'UNDERPERFORMS'} algo12)")
    print(f"  structurings tried: {len(fw.STRUCTURINGS)} "
          f"(x2 HRV x2 gate = {len(configs)} runs). Winner: {b_struct}/{b_hrv}/"
          f"gate={'on' if b_gate else 'off'}")


if __name__ == "__main__":
    main()
