"""Build production decode_v3 (HSMM/viterbi4 winner) + verify on OOF.

v3 = gate_prob emissions (gates get authority) + aw/rem boosts + 4-state Viterbi
over the full empirical transition matrix. Replaces the v2 cascade decode.
Also tests whether per-night EWMA-smoothing of the rem-gate prob (the exp_rem
win) stacks on top. Picks the better and writes models/decode_v3.{json,npz}.
"""
import sys, json
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decode_v3 as H

INT = {0: "awake", 1: "light", 2: "deep", 3: "rem"}


def recalls(yt, yp):
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    return np.array([cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0 for i in range(4)])


def night_order(nid, ts):
    return [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
            for n in sorted(set(nid.tolist()))]


def ewma_sym(p, alpha):
    """symmetric per-night EWMA smoothing (forward+backward averaged)."""
    f = np.empty_like(p); b = np.empty_like(p)
    f[0] = p[0]
    for i in range(1, len(p)):
        f[i] = alpha * p[i] + (1 - alpha) * f[i - 1]
    b[-1] = p[-1]
    for i in range(len(p) - 2, -1, -1):
        b[i] = alpha * p[i] + (1 - alpha) * b[i + 1]
    return 0.5 * (f + b)


def decode_all(order, p4, pa, pr, frac, cfg, fp):
    pred = np.zeros(len(p4), int)
    for idx in order:
        log_em = H.build_emissions(p4[idx], pa[idx], pr[idx], cfg["gate_w"], cfg["temp"],
                                   cfg["adaptive_gate"], mode=cfg["em_mode"],
                                   aw_boost=cfg["aw_boost"], rem_boost=cfg["rem_boost"])
        log_em = H.apply_pos_prior(log_em, frac[idx], fp["pos_prior"], cfg["prior_alpha"])
        pred[idx] = H.viterbi4(log_em, fp["log_trans_full"], fp["log_init"])
    return pred


def report(tag, y, pred):
    r = recalls(y, pred); acc = (y == pred).mean()
    print(f"{tag}:  " + "  ".join(f"{INT[i]} {r[i]*100:.1f}" for i in range(4)) +
          f"  | overall {acc*100:.2f}  min {r.min()*100:.1f}")
    return acc, r.min()


def main():
    d = np.load(HERE / "dataset_aug.npz", allow_pickle=True)
    y, nid, ts = d["y"], d["night_ids"], d["timestamps"]
    fn = list(d["feature_names"])
    frac = np.nan_to_num(d["X"][:, fn.index("fraction_of_night")])
    z = np.load(HERE / "oof_v2.npz")
    p4, pa, pr = z["p4"], z["pa"], z["pr"]
    order = night_order(nid, ts)

    cfg = json.load(open(HERE / "exp_hsmm" / "best_viterbi4.json"))
    for k in ("_decoder", "_dur_mode", "_meta"):
        cfg.pop(k, None)

    # fit params on FULL labels (production prior; same as finalize's transitions)
    counts = H.fit_transition(y, order)
    fp = dict(log_trans_full=H.trans_full(counts), log_init=H.fit_init(y, order),
              pos_prior=H.fit_pos_prior(y, frac))

    # A) raw pr (the HSMM winner)
    pred_raw = decode_all(order, p4, pa, pr, frac, cfg, fp)
    accA, minA = report("v3 raw-pr      ", y, pred_raw)

    # B) + per-night EWMA-smoothed rem gate (exp_rem win), stacked into emissions
    pr_sm = np.empty_like(pr)
    for idx in order:
        pr_sm[idx] = ewma_sym(pr[idx], 0.5)
    pred_sm = decode_all(order, p4, pa, pr_sm, frac, cfg, fp)
    accB, minB = report("v3 +rem-smooth ", y, pred_sm)

    use_smooth = (minB, accB) >= (minA, accA)
    print(f"\n-> choosing {'rem-smooth' if use_smooth else 'raw-pr'} variant")

    cfg["rem_smooth_alpha"] = 0.5 if use_smooth else 0.0
    (HERE / "models").mkdir(exist_ok=True)
    np.savez(HERE / "models" / "decode_v3.npz", **fp)
    json.dump(cfg, open(HERE / "models" / "decode_v3.json", "w"), indent=2)
    print("saved models/decode_v3.{npz,json}  cfg=", cfg)
    print("\nv2 anchor (nested): overall 75.46  min 73.0  (REM 73.0)")


if __name__ == "__main__":
    main()
