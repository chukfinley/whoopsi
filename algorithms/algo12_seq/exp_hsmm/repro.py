"""Reproduce the best HSMM / viterbi4 config on cached OOF (oof_v2.npz).

Loads best_hsmm.json, fits params on full OOF, decodes per night, prints per-class
recall + overall + min. Full-OOF tuned => mildly optimistic; honest number from
nested_cv.py.

Run: OMP_NUM_THREADS=4 python3 repro.py
"""
import json
from pathlib import Path
import numpy as np
import run as R
import hsmm as H

HERE = Path(__file__).resolve().parent


def main():
    y, nid, ts, frac, p4, pa, pr = R.load()
    P = R.make_P(y, nid, ts, frac, p4, pa, pr)
    cfg = json.load(open(HERE / "best_hsmm.json"))
    decoder = cfg.pop("_decoder", "hsmm")
    dur_mode = cfg.pop("_dur_mode", "nb")
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    full = dict(R.DEFAULT); full.update(cfg)
    R.report(P, full, decoder, dur_mode, f"BEST {decoder}/{dur_mode} (best_hsmm.json)")


if __name__ == "__main__":
    main()
