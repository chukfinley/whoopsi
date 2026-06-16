"""Build production decode_v2 artifacts + verify they reproduce the decode-search
winner on the cached OOF (no leakage beyond OOF threshold tuning, same as search)."""
import sys, json, shutil
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from decode_v2 import trans_ld, log_init_ld, build_pos_prior, decode_night

INT = {0: "awake", 1: "light", 2: "deep", 3: "rem"}


def recalls(yt, yp):
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    return np.array([cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0 for i in range(4)])


def main():
    d = np.load(HERE / "dataset_aug.npz", allow_pickle=True)
    y, nid = d["y"], d["night_ids"]
    fn = list(d["feature_names"])
    frac = np.nan_to_num(d["X"][:, fn.index("fraction_of_night")], nan=0.0)

    cfg = json.load(open(HERE / "exp_decode" / "best_decode.json"))
    cfg.pop("_meta", None)

    lt_ld = trans_ld(y, nid, cfg["ld_self"])
    li_ld = log_init_ld(y)
    pos_prior = build_pos_prior(y, frac)

    (HERE / "models").mkdir(exist_ok=True)
    np.savez(HERE / "models" / "decode_v2.npz", lt_ld=lt_ld, li_ld=li_ld, pos_prior=pos_prior)
    json.dump(cfg, open(HERE / "models" / "decode_v2.json", "w"), indent=2)
    print("saved models/decode_v2.{npz,json}")

    # verify on OOF
    z = np.load(HERE / "oof_v2.npz")
    p4, pa, pr = z["p4"], z["pa"], z["pr"]
    pred = np.zeros(len(y), int)
    for n in sorted(set(nid)):
        idx = np.where(nid == n)[0]
        pred[idx] = decode_night(p4[idx], pa[idx], pr[idx], frac[idx], cfg, lt_ld, li_ld, pos_prior)
    r = recalls(y, pred)
    acc = (y == pred).mean()
    print("OOF reproduce:  " + "  ".join(f"{INT[i]} {r[i]*100:.1f}%" for i in range(4)) +
          f"  | overall {acc*100:.2f}%  min {r.min()*100:.1f}%")
    print("expected (search): awake 74.1  light 73.5  deep 82.8  rem 73.4 | overall 75.49  min 73.4")


if __name__ == "__main__":
    main()
