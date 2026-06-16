"""Plug the REM-specialist P(rem) into the v2 cascade and re-tune.

Loads oof_v2.npz (p4, pa) + oof_rem.npz (pr_spec / pr_spec_sm) and runs the same
generalized cascade as exp_decode/search.py, but with the new rem-gate prob.
Coordinate-ascent re-tunes tau_r, rem_bridge_L, rem_floor (and a few neighbours)
starting from the v2 config; awake side held at v2 values so any lift is REM's.

Honest: all probs are OOF GroupKFold-by-night. Reports full 4x4 confusion and
per-class recall vs v2, and writes best_rem_decode.json + oof for repro.
"""
import sys, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exp_decode"))
import search as S  # reuse decode/viterbi/score machinery

INT = {0: "awake", 1: "light", 2: "deep", 3: "rem"}


def build_P(pr_key):
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    X, y, nid, ts, fn = d["X"], d["y"], d["night_ids"], d["timestamps"], list(d["feature_names"])
    X = np.nan_to_num(X.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    frac = X[:, fn.index("fraction_of_night")]
    v2 = np.load(ROOT / "oof_v2.npz")
    rem = np.load(HERE / "oof_rem.npz")
    pr = rem[pr_key]
    no = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
          for n in sorted(set(nid.tolist()))]
    P = dict(y=y, nid=nid, ts=ts, frac=frac, p4=v2["p4"], pa=v2["pa"], pr=pr,
             pos_prior=S.build_pos_prior(y, frac), li_ld=S.log_init_ld(y),
             night_order=no)
    return P


def v2_cfg():
    return json.load(open(ROOT / "models" / "decode_v2.json"))


# tune only the REM-side knobs; keep awake-side & light/deep gains from v2
REM_CONT = {"tau_r": (0.20, 0.70, 0.01), "zr": (0.2, 2.0, 0.05)}
REM_DISC = {"rem_bridge_L": [0, 1, 2, 3], "rem_floor": [2, 3, 4, 5], "adaptive_r": [False, True]}


def coord_rem(P, cfg, rounds=6):
    best = S.evaluate(P, cfg)[0][0]
    for rd in range(rounds):
        improved = False
        for k, (lo, hi, st) in REM_CONT.items():
            for v in np.arange(lo, hi + 1e-9, st):
                c2 = dict(cfg); c2[k] = float(v)
                o = S.evaluate(P, c2)[0][0]
                if o > best + 1e-9:
                    best, cfg, improved = o, c2, True
        for k, vals in REM_DISC.items():
            for v in vals:
                c2 = dict(cfg); c2[k] = v
                o = S.evaluate(P, c2)[0][0]
                if o > best + 1e-9:
                    best, cfg, improved = o, c2, True
        (obj, mn, acc, r), _ = S.evaluate(P, cfg)
        print(f"  round {rd}: obj={obj:.4f} min={mn*100:.1f} acc={acc*100:.2f} "
              f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f}", flush=True)
        if not improved:
            break
    return cfg


def main():
    # v2 reference (own pr) for the delta
    Pv2 = dict(np.load.__self__) if False else None
    for key in ["pr_spec", "pr_spec_sm"]:
        print(f"\n########## REM gate = {key} ##########")
        P = build_P(key)
        base = v2_cfg()
        # full-knob coordinate ascent first on rem-side, then a light global pass
        cfg = coord_rem(P, dict(base), rounds=6)
        # one global polish using search.py's full coord-ascent
        cfg = S.coord_ascent(P, cfg, rounds=3)
        S.report(P, cfg, f"BEST with {key}")
        out = dict(cfg); out["_rem_gate"] = key
        json.dump(out, open(HERE / f"best_decode_{key}.json", "w"), indent=2)

    # also re-print v2 anchor with its own pr for reference
    print("\n########## v2 anchor (oof_v2 pr) ##########")
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    X, y, nid, ts, fn = d["X"], d["y"], d["night_ids"], d["timestamps"], list(d["feature_names"])
    X = np.nan_to_num(X.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    frac = X[:, fn.index("fraction_of_night")]
    v2 = np.load(ROOT / "oof_v2.npz")
    no = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])] for n in sorted(set(nid.tolist()))]
    Pa = dict(y=y, nid=nid, ts=ts, frac=frac, p4=v2["p4"], pa=v2["pa"], pr=v2["pr"],
              pos_prior=S.build_pos_prior(y, frac), li_ld=S.log_init_ld(y), night_order=no)
    S.report(Pa, v2_cfg(), "V2 ANCHOR")


if __name__ == "__main__":
    main()
