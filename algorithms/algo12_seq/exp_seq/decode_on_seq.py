"""Combine sequence-model emissions with the existing v2 cascade gates.

Takes a per-window 4-class posterior from a seq/context model (proba.npz) and
runs the production v2 cascade decode (exp_decode/search.decode) but with the
LIGHT/DEEP posterior replaced by the seq model's (renormalised) light/deep
probs. Awake & REM are still hard-assigned by the OOF gates (pa/pr) — the gates
are the proven Awake/REM separators; the seq model contributes long-range
light/deep structure.

This is the honest "seq emissions + gates" hybrid. Uses the frozen v2 decode
config (models/decode_v2.json). No retraining.
"""
import sys, json, argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))                              # exp_seq/common.py (priority)
sys.path.insert(0, str(ROOT / "exp_decode"))               # search.py
sys.path.append(str(ROOT.parent))                          # algorithms/ (low priority)
import common as C
import search as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("proba", help="path to *_proba.npz with proba,y,nid,ts")
    args = ap.parse_args()

    z = np.load(args.proba)
    seq_p4, y, nid, ts = z["proba"], z["y"], z["nid"], z["ts"]
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    X = np.nan_to_num(d["X"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    fn = list(d["feature_names"])
    frac = X[:, fn.index("fraction_of_night")]
    oof = np.load(ROOT / "oof_v2.npz")
    pa, pr = oof["pa"], oof["pr"]

    cfg = json.load(open(ROOT / "models" / "decode_v2.json"))

    night_order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                   for n in sorted(set(nid.tolist()))]
    Pbase = dict(y=y, nid=nid, ts=ts, frac=frac, p4=seq_p4, pa=pa, pr=pr,
                 pos_prior=S.build_pos_prior(y, frac), li_ld=S.log_init_ld(y),
                 night_order=night_order)
    P = S.prep(Pbase, cfg["ld_self"])
    yp = S.decode(P, cfg)
    C.report(f"seq-p4 + v2 cascade gates  [{Path(args.proba).name}]", y, yp)


if __name__ == "__main__":
    main()
