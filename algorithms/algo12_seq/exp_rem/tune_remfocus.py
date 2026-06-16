"""REM-focused re-tune: with the smoothed specialist gate, find the config that
MAXIMIZES rem recall subject to no other class dropping below the v2 floor.

v2 floors (OOF, oof_v2.npz): awake 74.1, light 73.5, deep 82.8, rem 73.4, acc 75.49.
We require awake>=73.0, light>=73.0, deep>=80.0 (small slack) and maximize rem,
tie-break by overall acc. Sweep tau_r / rem_bridge_L / rem_floor on both raw and
smoothed specialist gate, and (for comparison) on the v2 gate itself.
"""
import sys, json, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "exp_decode"))
sys.path.insert(0, str(HERE))
import search as S
from decode_rem import build_P, v2_cfg


def recalls(P, cfg):
    (obj, mn, acc, r), yp = S.evaluate(P, cfg)
    return r, acc, yp


def sweep(P, base, label, floors=(0.730, 0.730, 0.800)):
    best = None
    for tau_r in np.arange(0.30, 0.55, 0.01):
        for rb in [0, 1, 2, 3]:
            for rf in [2, 3, 4]:
                cfg = dict(base); cfg["tau_r"] = float(tau_r)
                cfg["rem_bridge_L"] = rb; cfg["rem_floor"] = rf
                r, acc, yp = recalls(P, cfg)
                if r[0] >= floors[0] and r[1] >= floors[1] and r[2] >= floors[2]:
                    key = (r[3], acc)  # maximize rem, then acc
                    if best is None or key > best[0]:
                        best = (key, dict(cfg), r, acc)
    if best is None:
        print(f"{label}: NO config meets floors {floors}")
        return None
    (_, cfg, r, acc) = best
    mn = r.min()
    print(f"{label}: REM={r[3]*100:.1f} acc={acc*100:.2f} min={mn*100:.1f} "
          f"A{r[0]*100:.1f} L{r[1]*100:.1f} D{r[2]*100:.1f} "
          f"[tau_r={cfg['tau_r']:.2f} rb={cfg['rem_bridge_L']} rf={cfg['rem_floor']}]")
    return cfg, r, acc


def confusion(P, cfg):
    _, _, yp = recalls(P, cfg)
    from sklearn.metrics import confusion_matrix
    return confusion_matrix(P["y"], yp, labels=[0, 1, 2, 3])


def main():
    base = v2_cfg()
    print("=== floors: awake>=73.0 light>=73.0 deep>=80.0, maximize REM ===\n")

    # v2 gate (own pr) as the reference under the SAME objective
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    X, y, nid, ts, fn = d["X"], d["y"], d["night_ids"], d["timestamps"], list(d["feature_names"])
    X = np.nan_to_num(X.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    frac = X[:, fn.index("fraction_of_night")]
    v2 = np.load(ROOT / "oof_v2.npz")
    no = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])] for n in sorted(set(nid.tolist()))]
    Pv2 = dict(y=y, nid=nid, ts=ts, frac=frac, p4=v2["p4"], pa=v2["pa"], pr=v2["pr"],
               pos_prior=S.build_pos_prior(y, frac), li_ld=S.log_init_ld(y), night_order=no)

    rv2 = sweep(Pv2, base, "v2-gate     ")
    Praw = build_P("pr_spec")
    rraw = sweep(Praw, base, "spec-raw    ")
    Psm = build_P("pr_spec_sm")
    rsm = sweep(Psm, base, "spec-smooth ")

    # full confusion + save for the smoothed winner
    if rsm:
        cfg, r, acc = rsm
        cm = confusion(Psm, cfg)
        print("\n=== BEST (spec-smooth, REM-focused) full 4x4 confusion ===")
        print("rows=true [aw,li,de,rem], cols=pred")
        for i in range(4):
            print("  ", "  ".join(f"{cm[i, j]:5d}" for j in range(4)))
        out = dict(cfg); out["_rem_gate"] = "pr_spec_sm"
        out["_recall"] = dict(awake=float(r[0]), light=float(r[1]),
                              deep=float(r[2]), rem=float(r[3]))
        out["_acc"] = float(acc); out["_min"] = float(r.min())
        json.dump(out, open(HERE / "best_remfocus.json", "w"), indent=2)
        # also dump predictions for repro
        _, _, yp = recalls(Psm, cfg)
        np.savez_compressed(HERE / "oof_remfocus_pred.npz", y=y, nid=nid, pred=yp)
        print(f"\nsaved best_remfocus.json + oof_remfocus_pred.npz")


if __name__ == "__main__":
    main()
