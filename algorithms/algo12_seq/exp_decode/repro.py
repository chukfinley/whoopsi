"""Reproduce the best decode config on cached OOF (oof_v2.npz).

Loads exp_decode/best_decode.json, runs the generalized cascade decode, and
prints per-class recall + overall + min, alongside the anchor (cascade default).

Everything is OOF (oof_v2.npz gates are GroupKFold-by-night out-of-fold). The
thresholds in best_decode.json were tuned on this same OOF, so the operating
point is mildly optimistic; see nested_cv.py for the honest estimate.

Run:  OMP_NUM_THREADS=4 python3 repro.py
"""
import json
from pathlib import Path
import numpy as np
import search as s

HERE = Path(__file__).resolve().parent


def build_Pbase():
    y, nid, ts, frac, p4, pa, pr = s.load("oof_v2.npz")
    night_order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                   for n in sorted(set(nid))]
    return dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr,
                pos_prior=s.build_pos_prior(y, frac), li_ld=s.log_init_ld(y),
                night_order=night_order)


def main():
    Pbase = build_Pbase()
    s.report(Pbase, dict(s.DEFAULT), "ANCHOR (cascade default)")
    cfg = json.load(open(HERE / "best_decode.json"))
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    full = dict(s.DEFAULT); full.update(cfg)
    s.report(Pbase, full, "BEST (best_decode.json)")


if __name__ == "__main__":
    main()
