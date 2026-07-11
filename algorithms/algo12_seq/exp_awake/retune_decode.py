"""Plug the specialist P(awake) into the cascade and re-tune honestly.

Loads oof_awake.npz (p4, pa_v2, pa_sp, pr). For a given pa source, runs the
EXACT decode_v2 cascade and does the SAME coordinate search the v2 decode-search
used, but only over the awake-relevant knobs (tau_a, bridge_L, joint/adaptive,
gains/floors held at decode_v2.json defaults unless searched). Reports honest
per-class recall + full confusion for:
  - v2 cascade with pa_v2 at the FROZEN decode_v2.json cfg (sanity == champion)
  - v2 cascade with pa_sp at the SAME frozen cfg (drop-in swap)
  - v2 cascade with pa_sp at RE-TUNED cfg (search)

Tuning protocol: OOF threshold tuning, identical to exp_decode/search.py (mildly
optimistic ~0.4pp, same caveat the champion carries). Objective = min_recall +
0.5*acc once min>=0.70.
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SEQ = HERE.parent
sys.path.insert(0, str(SEQ))
from decode_v2 import (trans_ld, log_init_ld, build_pos_prior,  # noqa: E402
                       decode_night)
from sklearn.metrics import confusion_matrix

INT = {0: "awake", 1: "light", 2: "deep", 3: "rem"}


def recalls(yt, yp):
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    r = np.array([cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0 for i in range(4)])
    return r, cm


def decode_all(p4, pa, pr, frac, y, nid, cfg, lt_ld, li_ld, pos_prior):
    pred = np.zeros(len(y), int)
    for n in sorted(set(nid.tolist())):
        idx = np.where(nid == n)[0]
        pred[idx] = decode_night(p4[idx], pa[idx], pr[idx], frac[idx],
                                 cfg, lt_ld, li_ld, pos_prior)
    return pred


def objective(y, yp):
    r, _ = recalls(y, yp)
    acc = (y == yp).mean()
    mn = r.min()
    feas = mn >= 0.70
    return mn + (0.5 * acc if feas else 0.0), mn, acc, r


def report(tag, y, yp):
    o, mn, acc, r = objective(y, yp)
    _, cm = recalls(y, yp)
    print(f"\n=== {tag}  acc={acc*100:.2f}%  MIN={mn*100:.1f}% ===")
    print("  " + "  ".join(f"{INT[i]} {r[i]*100:.1f}%" for i in range(4)))
    print("  confusion (rows=true A/L/D/R):")
    for i in range(4):
        print("   ", "  ".join(f"{cm[i, j]:5d}" for j in range(4)))
    return o, mn, acc, r, cm


# search grids over awake-relevant knobs (others fixed at base cfg)
CONT = {
    "tau_a": np.round(np.arange(0.28, 0.62 + 1e-9, 0.01), 3),
    "za": np.round(np.arange(0.2, 1.8 + 1e-9, 0.1), 3),
    "tau_r": np.round(np.arange(0.30, 0.56 + 1e-9, 0.02), 3),
    "gain_l": np.round(np.arange(0.9, 1.3 + 1e-9, 0.05), 3),
    "gain_d": np.round(np.arange(0.8, 1.1 + 1e-9, 0.05), 3),
}
DISC = {
    "bridge_L": [0, 1, 2, 3, 4],
    "rem_bridge_L": [0, 1, 2, 3],
    "adaptive_a": [False, True],
    "joint": [False, True],
    "deep_floor": [2, 3, 4, 5],
    "rem_floor": [2, 3, 4],
}


def coord(P, cfg, rounds=6):
    y, nid, frac = P["y"], P["nid"], P["frac"]
    p4, pa, pr = P["p4"], P["pa"], P["pr"]
    li_ld, pos_prior = P["li_ld"], P["pos_prior"]

    def ev(c):
        lt = trans_ld(y, nid, c["ld_self"])
        yp = decode_all(p4, pa, pr, frac, y, nid, c, lt, li_ld, pos_prior)
        return objective(y, yp)[0]

    best = ev(cfg)
    for rd in range(rounds):
        improved = False
        for k, vals in {**CONT, **DISC}.items():
            for v in vals:
                c2 = dict(cfg)
                c2[k] = float(v) if k in CONT else v
                o = ev(c2)
                if o > best + 1e-9:
                    best, cfg, improved = o, c2, True
        if not improved:
            break
    return cfg


def main():
    z = np.load(HERE / "oof_awake.npz")
    p4, pa_v2, pa_sp, pr = z["p4"], z["pa_v2"], z["pa_sp"], z["pr"]
    y, nid, frac = z["y"], z["nid"], z["frac"]

    cfg0 = json.load(open(SEQ / "models" / "decode_v2.json"))
    lt_ld = trans_ld(y, nid, cfg0["ld_self"])
    li_ld = log_init_ld(y)
    pos_prior = build_pos_prior(y, frac)

    # 1. champion sanity (pa_v2 @ frozen cfg)
    yp = decode_all(p4, pa_v2, pr, frac, y, nid, cfg0, lt_ld, li_ld, pos_prior)
    o_v2, mn_v2, acc_v2, r_v2, cm_v2 = report("V2 CHAMPION (pa_v2 @ frozen cfg)", y, yp)

    # 2. drop-in swap (pa_sp @ frozen cfg)
    yp = decode_all(p4, pa_sp, pr, frac, y, nid, cfg0, lt_ld, li_ld, pos_prior)
    report("SPECIALIST drop-in (pa_sp @ frozen cfg)", y, yp)

    # 3. re-tune with pa_sp
    P = dict(p4=p4, pa=pa_sp, pr=pr, y=y, nid=nid, frac=frac,
             li_ld=li_ld, pos_prior=pos_prior)
    cfg1 = coord(P, dict(cfg0), rounds=8)
    lt1 = trans_ld(y, nid, cfg1["ld_self"])
    yp_sp = decode_all(p4, pa_sp, pr, frac, y, nid, cfg1, lt1, li_ld, pos_prior)
    o_sp, mn_sp, acc_sp, r_sp, cm_sp = report("SPECIALIST re-tuned (pa_sp @ best cfg)", y, yp_sp)

    print("\n=== DELTA specialist-retuned vs v2 (pp) ===")
    print("  " + "  ".join(f"{INT[i]} {(r_sp[i]-r_v2[i])*100:+.1f}" for i in range(4)) +
          f"   overall {(acc_sp-acc_v2)*100:+.2f}  min {(mn_sp-mn_v2)*100:+.1f}")

    out = dict(
        v2=dict(acc=float(acc_v2), min=float(mn_v2),
                recall={INT[i]: float(r_v2[i]) for i in range(4)}),
        specialist=dict(acc=float(acc_sp), min=float(mn_sp),
                        recall={INT[i]: float(r_sp[i]) for i in range(4)},
                        cfg=cfg1),
        confusion_v2=cm_v2.tolist(),
        confusion_sp=cm_sp.tolist(),
    )
    json.dump(out, open(HERE / "decode_results.json", "w"), indent=2)
    print("\nsaved decode_results.json")


if __name__ == "__main__":
    main()
