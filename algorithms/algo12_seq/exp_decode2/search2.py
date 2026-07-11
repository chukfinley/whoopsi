"""Deeper decode search: large random + coordinate ascent over the rich knob
set in decode2.py. Co-tunes calibration / quantile gates / bridges / thresholds
together (the knobs interact with the threshold scale, so they MUST be tuned
jointly, not bolted onto the old champion).

Usage:
  OMP_NUM_THREADS=4 python3 search2.py [--evals 12000] [--seed 1] [--out best2.json]
"""
import sys, json, argparse, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exp_decode"))
import decode2 as d
import search as s

INT_TO_PHASE = d.INT_TO_PHASE


# ───── search space ─────
def sample(rng):
    cfg = dict(d.DEFAULT)
    cal = rng.choice(["none", "platt", "isotonic"], p=[0.34, 0.33, 0.33])
    cfg["cal_mode"] = str(cal)
    # gate modes
    qa = rng.choice(["global", "quantile", "z"], p=[0.45, 0.40, 0.15])
    qr = rng.choice(["global", "quantile", "z"], p=[0.45, 0.40, 0.15])
    cfg["qa_mode"] = str(qa); cfg["qr_mode"] = str(qr)
    # thresholds depend on cal/mode scale; sample wide
    cfg["tau_a"] = float(rng.uniform(0.15, 0.70))
    cfg["tau_r"] = float(rng.uniform(0.15, 0.65))
    cfg["za"] = float(rng.uniform(0.2, 1.8))
    cfg["zr"] = float(rng.uniform(0.2, 1.8))
    cfg["target_a"] = float(rng.uniform(0.04, 0.16))
    cfg["target_r"] = float(rng.uniform(0.14, 0.30))
    cfg["q_blend"] = float(rng.uniform(0.2, 1.0))
    cfg["joint"] = bool(rng.random() < 0.2)
    cfg["joint2d"] = bool(rng.random() < 0.12)
    # light/deep
    cfg["prior_alpha"] = float(rng.uniform(0.0, 1.0))
    cfg["blend_alpha"] = float(rng.uniform(0.0, 0.4))
    cfg["blend_look"] = int(rng.integers(1, 6))
    cfg["ld_self"] = float(rng.uniform(1.0, 2.0))
    cfg["ld_temp"] = float(rng.uniform(0.7, 1.6))
    cfg["three_state"] = bool(rng.random() < 0.2)
    cfg["deep_floor"] = int(rng.integers(2, 7))
    cfg["rem_floor"] = int(rng.integers(2, 6))
    cfg["gain_l"] = float(rng.uniform(0.8, 1.3))
    cfg["gain_d"] = float(rng.uniform(0.85, 1.5))
    # bridges
    cfg["bridge_L"] = int(rng.integers(0, 4))
    cfg["rem_bridge_L"] = int(rng.integers(0, 3))
    cfg["mbridge_L"] = int(rng.integers(0, 4))
    cfg["mbridge_cut"] = float(rng.uniform(0.05, 0.5))
    return cfg


# Lean coord-ascent grid: coarse steps, the few high-leverage knobs only.
# (Thresholds dominate; calibration/gate-mode are already chosen by the random
# phase. Keeping the grid small keeps refine ~1-2 min per seed.)
CONT = {
    "tau_a": (0.15, 0.70, 0.02), "tau_r": (0.15, 0.65, 0.02),
    "za": (0.3, 1.7, 0.1), "zr": (0.3, 1.7, 0.1),
    "target_a": (0.04, 0.16, 0.01), "target_r": (0.14, 0.30, 0.01),
    "q_blend": (0.3, 1.0, 0.1),
    "gain_l": (0.85, 1.25, 0.05), "gain_d": (0.9, 1.4, 0.05),
    "prior_alpha": (0.0, 0.8, 0.2),
    "mbridge_cut": (0.1, 0.5, 0.1),
}
DISC = {
    "bridge_L": [0, 1, 2, 3], "rem_bridge_L": [0, 1, 2],
    "mbridge_L": [0, 1, 2, 3],
    "deep_floor": [2, 3, 4, 5], "rem_floor": [2, 3, 4],
}


def _active_cont(cfg):
    """Only sweep threshold knobs that matter for the chosen gate modes."""
    keys = ["gain_l", "gain_d", "prior_alpha", "mbridge_cut"]
    keys += {"global": ["tau_a"], "quantile": ["target_a", "q_blend"],
             "z": ["za"]}[cfg["qa_mode"]]
    keys += {"global": ["tau_r"], "quantile": ["target_r", "q_blend"],
             "z": ["zr"]}[cfg["qr_mode"]]
    return [k for k in dict.fromkeys(keys)]


def coord_ascent(P, cfg, rounds=4, fit_P=None):
    best = d.evaluate(P, cfg, fit_P=fit_P)[0][0]
    for rd in range(rounds):
        improved = False
        for k in _active_cont(cfg):
            lo, hi, st = CONT[k]
            for v in np.arange(lo, hi + 1e-9, st):
                c2 = dict(cfg); c2[k] = float(v)
                o = d.evaluate(P, c2, fit_P=fit_P)[0][0]
                if o > best + 1e-9:
                    best = o; cfg = c2; improved = True
        for k, vals in DISC.items():
            for v in vals:
                c2 = dict(cfg); c2[k] = v
                o = d.evaluate(P, c2, fit_P=fit_P)[0][0]
                if o > best + 1e-9:
                    best = o; cfg = c2; improved = True
        if not improved:
            break
    return cfg


def random_search(P, n, seed, fit_P=None, topk=6, verbose=True):
    rng = np.random.default_rng(seed)
    results = []
    best = None
    for it in range(n):
        cfg = sample(rng)
        try:
            (obj, mn, acc, r), _ = d.evaluate(P, cfg, fit_P=fit_P)
        except Exception:
            continue
        results.append((obj, cfg))
        if best is None or obj > best[0]:
            best = (obj, mn, acc, r, cfg)
            if verbose:
                print(f"[{it}] obj={obj:.4f} acc={acc*100:.2f} min={mn*100:.1f} "
                      f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f} "
                      f"cal={cfg['cal_mode']} qa={cfg['qa_mode']} qr={cfg['qr_mode']}",
                      flush=True)
    results.sort(key=lambda x: -x[0])
    return best, [c for _, c in results[:topk]]


def report(P, cfg, label):
    (obj, mn, acc, r), yp = d.evaluate(P, cfg)
    _, cm = s.recalls(P["y"], yp)
    print(f"\n=== {label}  acc={acc*100:.2f}%  MIN={mn*100:.1f}% ===")
    print("  " + "  ".join(f"{INT_TO_PHASE[i]} {r[i]*100:.1f}%" for i in range(4)))
    return obj, mn, acc, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="best2.json")
    args = ap.parse_args()

    y, nid, ts, frac, p4, pa, pr = s.load("oof_v2.npz")
    P = d.make_P(y, nid, ts, frac, p4, pa, pr)
    print(f"nights={len(set(nid))} windows={len(y)}", flush=True)

    t0 = time.time()
    best, top = random_search(P, args.evals, args.seed)
    print(f"\nrandom done in {time.time()-t0:.0f}s, refining top {len(top)} "
          "by coord-ascent", flush=True)
    refined = []
    for i, c in enumerate(top):
        cc = coord_ascent(P, c, rounds=6)
        o = d.evaluate(P, cc)[0][0]
        refined.append((o, cc))
        print(f"  refined[{i}] obj={o:.4f}", flush=True)
    # also coord-ascent from old champion as a seed
    champ = json.load(open(HERE.parent / "exp_decode" / "best_decode.json"))
    champ = {k: v for k, v in champ.items() if not k.startswith("_")}
    cseed = dict(d.DEFAULT)
    for k in champ:
        if k in cseed:
            cseed[k] = champ[k]
    cc = coord_ascent(P, cseed, rounds=6)
    refined.append((d.evaluate(P, cc)[0][0], cc))
    print(f"  refined[champ-seed] obj={refined[-1][0]:.4f}", flush=True)

    refined.sort(key=lambda x: -x[0])
    final = refined[0][1]
    obj, mn, acc, r = report(P, final, "BEST (OOF-tuned)")
    out = dict(final)
    out["_meta"] = dict(min_recall=float(mn), overall_acc=float(acc),
                        recall={INT_TO_PHASE[i]: float(r[i]) for i in range(4)},
                        note="OOF-tuned (mildly optimistic); see nested result")
    json.dump(out, open(HERE / args.out, "w"), indent=2)
    print(f"\nsaved -> {HERE/args.out}")


if __name__ == "__main__":
    main()
