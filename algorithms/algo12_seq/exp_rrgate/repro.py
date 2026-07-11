"""Repro: load the winning RR-gate OOF + winning decode config, print per-class
recall vs the v2 baseline. Run AFTER retrain_gates.py + search_rr.py.

Usage:
  python3 exp_rrgate/repro.py [variant]   # default = best variant from search_results.json
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
SEQ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SEQ / "exp_decode"))
import search as S  # noqa: E402

HERE = Path(__file__).resolve().parent


def make_P(cache_path):
    d = np.load(SEQ / "dataset_aug.npz", allow_pickle=True)
    X = np.nan_to_num(d["X"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    y, nid, ts = d["y"], d["night_ids"], d["timestamps"]
    fn = list(d["feature_names"])
    frac = X[:, fn.index("fraction_of_night")]
    z = np.load(cache_path)
    no = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
          for n in sorted(set(nid))]
    return dict(y=y, nid=nid, ts=ts, frac=frac, p4=z["p4"], pa=z["pa"], pr=z["pr"],
                pos_prior=S.build_pos_prior(y, frac), li_ld=S.log_init_ld(y),
                night_order=no)


def main():
    res = json.load(open(HERE / "search_results.json"))
    v2 = res["v2_baseline"]
    # choose best variant by min_recall then overall
    variants = [k for k in res if k not in ("v2_baseline",)]
    best_v = max(variants, key=lambda k: (res[k]["best"]["min_recall"],
                                          res[k]["best"]["overall"]))
    if len(sys.argv) > 1:
        best_v = sys.argv[1]
    cfg = res[best_v]["best_cfg"]
    P = make_P(HERE / f"oof_{best_v}.npz")
    (obj, mn, acc, r), _ = S.evaluate(P, cfg)
    print(f"V2 baseline : A{v2['awake']} L{v2['light']} D{v2['deep']} "
          f"R{v2['rem']} acc={v2['overall']} min={v2['min_recall']}")
    print(f"{best_v:11s}: A{r[0]*100:.1f} L{r[1]*100:.1f} D{r[2]*100:.1f} "
          f"R{r[3]*100:.1f} acc={acc*100:.2f} min={mn*100:.1f}")
    print("winning decode cfg:", json.dumps(cfg))


if __name__ == "__main__":
    main()
