"""Univariate AUC screen for NEW features. Aligns newfeat.npz to dataset_aug.npz
by (night_id, timestamp), reports AUC for awake-vs-light and rem-vs-light."""
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_aligned():
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    y, nid, ts = d["y"], d["night_ids"], d["timestamps"]
    nf = np.load(HERE / "newfeat.npz", allow_pickle=True)
    Xn, names, nid2, ts2 = nf["Xnew"], list(nf["names"]), nf["night_ids"], nf["timestamps"]
    # build alignment key
    key1 = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(nid, ts))}
    assert len(key1) == len(nid), "dup keys in dataset_aug"
    rows = np.full(len(nid), -1, int)
    for j, (a, b) in enumerate(zip(nid2, ts2)):
        k = (int(a), int(b))
        if k in key1:
            rows[key1[k]] = j
    matched = (rows >= 0).sum()
    print(f"aligned {matched}/{len(nid)} rows (newfeat has {len(nid2)})")
    Xal = np.full((len(nid), Xn.shape[1]), np.nan)
    ok = rows >= 0
    Xal[ok] = Xn[rows[ok]]
    return y, nid, ts, Xal, names, ok


def auc_pair(x, y, pos, neg, valid):
    m = ((y == pos) | (y == neg)) & valid & np.isfinite(x)
    if m.sum() < 50:
        return np.nan
    lab = (y[m] == pos).astype(int)
    xv = x[m]
    if np.std(xv) < 1e-9 or len(set(lab)) < 2:
        return np.nan
    a = roc_auc_score(lab, xv)
    return max(a, 1 - a)  # direction-agnostic


def main():
    y, nid, ts, X, names, ok = load_aligned()
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    valid = ok
    print(f"\n{'feature':22s} {'AW-vs-LI':>9s} {'REM-vs-LI':>10s}  family")
    fam = lambda n: ("SP" if n.startswith("sp_") else "CX" if n.startswith("cx_")
                     else "GY" if n.startswith("gy_") else "PPG" if n.startswith("ppg")
                     else "TR" if n.startswith("tr_") else "PR" if n.startswith("pr_") else "?")
    res = []
    for j, n in enumerate(names):
        x = X[:, j]
        a_aw = auc_pair(x, y, 0, 1, valid)
        a_rem = auc_pair(x, y, 3, 1, valid)
        res.append((n, a_aw, a_rem, fam(n)))
    # print sorted by max of the two
    for n, a_aw, a_rem, fm in sorted(res, key=lambda r: -max(r[1] or 0, r[2] or 0)):
        print(f"{n:22s} {a_aw:9.3f} {a_rem:10.3f}  {fm}")

    print("\n--- TOP awake-vs-light ---")
    for n, a_aw, a_rem, fm in sorted(res, key=lambda r: -(r[1] or 0))[:10]:
        print(f"  {n:22s} {a_aw:.3f}  ({fm})")
    print("--- TOP rem-vs-light ---")
    for n, a_aw, a_rem, fm in sorted(res, key=lambda r: -(r[2] or 0))[:10]:
        print(f"  {n:22s} {a_rem:.3f}  ({fm})")

    # PPG coverage
    if "ppg_avail" in names:
        pa = X[:, names.index("ppg_avail")]
        print(f"\nPPG coverage: {pa[valid].mean()*100:.1f}% of valid windows usable "
              f"({int(pa[valid].sum())}/{int(valid.sum())})")
    np.save(HERE / "auc_res.npy", np.array(res, dtype=object))


if __name__ == "__main__":
    main()
