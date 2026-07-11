"""One-shot repro for the algo12_seq DATA+MODEL avenue.

Reproduces every number in the final report:
  1. build dataset_full.npz from scratch        -> python3 build_full.py
  2. baseline data compare (old vs new)         -> python3 run_data_compare.py
  3. model + weight sweep on the new dataset     -> python3 run_sweep.py --group {hist,lgbm,weights,ensemble}
This script just runs steps 2 and 3 end to end (step 1 is slow; run it once).

All eval uses eval_harness.py = the project recipe (per-fold fit w/ sample
weights -> context_blend alpha=0.2 -> Viterbi -> post-proc; 5-fold GroupKFold
by night, group=night_id). Identical fold scheme for every config.

Note: this 4-class+Viterbi recipe is the bakeoff baseline, NOT the gate cascade
that the production model uses. The cascade (Awake gate -> REM gate ->
light/deep Viterbi) is what achieves the README's 71% Awake; pure argmax over a
4-class model caps Awake ~20-23% no matter the hyperparameters or class weights.
"""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sh(cmd):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=HERE.parent.parent, check=True)


if __name__ == "__main__":
    env_py = [sys.executable]
    if not (HERE / "dataset_full.npz").exists():
        sh(env_py + [str(HERE / "build_full.py")])
    sh(env_py + [str(HERE / "run_data_compare.py")])
    for g in ["hist", "lgbm", "weights", "ensemble"]:
        sh(env_py + [str(HERE / "run_sweep.py"), "--group", g])
